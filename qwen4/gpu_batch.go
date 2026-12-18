package qwen4

import (
	"fmt"
	"math"

	"aqlm-inference/cuda"
)

// Batched GPU ops: each runs one step of the model for up to MaxBatch consecutive tokens with a
// single host round trip, and the dense matrices are read once for all of them (matvec_q8_bN).
// Token t's vectors sit at t*stride in shared buffers. All the work is queued on the default
// stream, so a later token sees the state the earlier ones left (the linear-attention recurrence,
// the expert cache).

// MaxBatch is the most tokens a batched op takes.
const MaxBatch = cuda.MaxMatVecBatch

type gpuBatch struct {
	fnB    [MaxBatch + 1]*cuda.Function // matvec_q8_bN for N = 2..MaxBatch
	xh, yh *cuda.HostBuffer
	x, y   *cuda.Buffer
	stage  [MaxBatch]*cuda.HostBuffer
	lo     *cuda.Buffer // hc mixer, [B][lowRank+HC]
	gate   *cuda.Buffer // [B][HC*NEmbd]
	mix    *cuda.Buffer // [B][NEmbd]
	qkvz   *cuda.Buffer // linear attention, [B][convCh+valDim]
	ba     *cuda.Buffer // [B][2*nV]
	co     *cuda.Buffer // [convCh], one token at a time
	o      *cuda.Buffer // [B][valDim]
	xq     *cuda.Buffer // the inputs quantized for the integer expert kernels, [B][Q8xBytes(NEmbd)]
	gq     *cuda.Buffer // the activations quantized, [B][8][Q8xBytes(nff)]
	gbuf   *cuda.Buffer // experts, [B][8*nff]
	ubuf   *cuda.Buffer
	dbuf   *cuda.Buffer // [B][9*NEmbd]: the routed experts' outputs, then the shared expert's
	shg    *cuda.Buffer // [B][nsh]
	shu    *cuda.Buffer
}

// batch returns the batch scratch, allocating it on first use. Call it before Dev.Run, which holds
// the device lock that allocation takes.
func (g *GPUBackend) batch() *gpuBatch {
	if g.bat != nil {
		return g.bat
	}
	c := g.model.Config
	maxCols, maxRows := 0, 0
	for x := range g.mats {
		maxCols = max(maxCols, x.Cols)
		maxRows = max(maxRows, x.Rows)
	}
	valDim := c.SSMState * c.SSMDtRank
	convCh := 2*c.SSMState*c.SSMGroups + valDim
	maxRows = max(maxRows, 9*c.NEmbd, c.HC*c.NEmbd+c.HC, 2*c.NHead*c.HeadDim+2*c.NHeadKV*c.HeadDim)
	nsh := max(c.NFFShexp, 1)
	B := MaxBatch
	var err error
	dev := func(n int) *cuda.Buffer {
		if err != nil {
			return nil
		}
		var b *cuda.Buffer
		b, err = g.alloc(4 * n)
		return b
	}
	host := func(n int) *cuda.HostBuffer {
		if err != nil {
			return nil
		}
		var b *cuda.HostBuffer
		b, err = g.Dev.AllocHost(4 * n)
		return b
	}
	bt := &gpuBatch{
		xh: host(B * maxCols), yh: host(B * maxRows), x: dev(B * maxCols), y: dev(B * maxRows),
		lo: dev(B * (c.HCLowRank + c.HC)), gate: dev(B * c.HC * c.NEmbd), mix: dev(B * c.NEmbd),
		qkvz: dev(B * (convCh + valDim)), ba: dev(B * 2 * c.SSMDtRank), co: dev(convCh), o: dev(B * valDim),
		gbuf: dev(B * 8 * c.NFFExp), ubuf: dev(B * 8 * c.NFFExp), dbuf: dev(B * 9 * c.NEmbd),
		shg: dev(B * nsh), shu: dev(B * nsh),
		xq: dev((B*cuda.Q8xBytes(c.NEmbd) + 3) / 4), gq: dev((B*8*cuda.Q8xBytes(c.NFFExp) + 3) / 4),
	}
	if g.stage != nil {
		for j := range bt.stage {
			bt.stage[j] = host(g.stage.Size / 4)
		}
	}
	if err == nil {
		var mod *cuda.Module
		if mod, err = g.Dev.LoadPTX(cuda.MatVecQ8BatchPTX); err == nil {
			for nb := 2; nb <= MaxBatch && err == nil; nb++ {
				bt.fnB[nb], err = mod.Function(cuda.MatVecQ8BatchName(nb))
			}
		}
	}
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU batch scratch: %v", err))
	}
	g.bat = bt
	return bt
}

// mvB queues y_t = mt·x_t for nb tokens: token t reads xp + 4*t*xstr and writes yp + 4*t*ystr.
func (g *GPUBackend) mvB(mt *Mat, nb int, xp uintptr, xstr int, yp uintptr, ystr int) error {
	gm := g.mats[mt]
	grid, blk := [3]uint32{uint32((mt.Rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}
	if gm.f32 != nil || nb == 1 {
		for t := 0; t < nb; t++ {
			xt, yt := xp+uintptr(4*t*xstr), yp+uintptr(4*t*ystr)
			var err error
			if gm.f32 != nil {
				err = g.fnF32.LaunchLocked(grid, blk, 0, gm.f32.Ptr, xt, yt, mt.Rows, mt.Cols)
			} else {
				err = g.fn.LaunchLocked(grid, blk, 0, gm.q.Ptr, gm.s.Ptr, xt, yt, mt.Rows, mt.Cols)
			}
			if err != nil {
				return err
			}
		}
		return nil
	}
	return g.bat.fnB[nb].LaunchLocked(grid, blk, 0, gm.q.Ptr, gm.s.Ptr, xp, yp, mt.Rows, mt.Cols, uint32(xstr), uint32(ystr))
}

// uploadX packs xs (cols values each) into the batch input buffer and queues its upload.
func (bt *gpuBatch) uploadX(xs [][]float32, cols int) error {
	xh := bt.xh.F32()
	for t, x := range xs {
		copy(xh[t*cols:(t+1)*cols], x[:cols])
	}
	return cuda.CopyHtoDLocked(bt.x, 0, bt.xh, 0, 4*len(xs)*cols)
}

// MatVecsBatch computes outs[t][i] = mats[i]·xs[t] for every token t (all mats with the same
// number of columns), with one round trip. It returns false, doing nothing, if a matrix is not on
// the device.
func (g *GPUBackend) MatVecsBatch(mats []*Mat, xs [][]float32, outs [][][]float32) bool {
	for _, mt := range mats {
		if g.mats[mt] == nil || mt.Cols != mats[0].Cols {
			return false
		}
	}
	nb := len(xs)
	cols := mats[0].Cols
	g.mu.Lock()
	defer g.mu.Unlock()
	bt := g.batch()
	total := 0
	for _, mt := range mats {
		total += mt.Rows
	}
	err := g.Dev.Run(func() error {
		err := bt.uploadX(xs, cols)
		off := 0 // mat i's outputs: [nb][rows_i] from nb*off
		for _, mt := range mats {
			if err == nil {
				err = g.mvB(mt, nb, bt.x.Ptr, cols, bt.y.Ptr+uintptr(4*nb*off), mt.Rows)
			}
			off += mt.Rows
		}
		if err == nil {
			err = cuda.CopyDtoHLocked(bt.yh, 0, bt.y, 0, 4*nb*total)
		}
		if err == nil {
			err = cuda.SyncLocked()
		}
		return err
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU batched matvec %s: %v", mats[0].Name, err))
	}
	y := bt.yh.F32()
	off := 0
	for i, mt := range mats {
		for t := 0; t < nb; t++ {
			base := nb*off + t*mt.Rows
			copy(outs[t][i][:mt.Rows], y[base:base+mt.Rows])
		}
		off += mt.Rows
	}
	return true
}

// HCMixBatch is HCMix for several tokens with one round trip.
func (g *GPUBackend) HCMixBatch(xns [][]float32, down, up *Mat, lowRank int, inv float32, mixed, inj [][]float32) bool {
	h := g.hc
	gd, gu := g.mats[down], g.mats[up]
	if h == nil || gd == nil || gu == nil || gd.q == nil || gu.q == nil {
		return false
	}
	nb := len(xns)
	n := len(mixed[0])
	hc := up.Rows / n
	L := down.Rows // lo stride
	nInj := L - lowRank
	blk := [3]uint32{256, 1, 1}
	g.mu.Lock()
	defer g.mu.Unlock()
	bt := g.batch()
	err := g.Dev.Run(func() error {
		err := bt.uploadX(xns, down.Cols)
		if err == nil {
			err = g.mvB(down, nb, bt.x.Ptr, down.Cols, bt.lo.Ptr, L)
		}
		for t := 0; t < nb && err == nil; t++ {
			err = h.act.LaunchLocked([3]uint32{uint32((L + 255) / 256), 1, 1}, blk, 0, bt.lo.Ptr+uintptr(4*t*L), uint32(L), uint32(lowRank), inv)
		}
		if err == nil {
			err = g.mvB(up, nb, bt.lo.Ptr, L, bt.gate.Ptr, up.Rows)
		}
		for t := 0; t < nb && err == nil; t++ {
			err = h.gmean.LaunchLocked([3]uint32{uint32((n + 255) / 256), 1, 1}, blk, 0,
				bt.x.Ptr+uintptr(4*t*down.Cols), bt.gate.Ptr+uintptr(4*t*up.Rows), bt.mix.Ptr+uintptr(4*t*n), uint32(n), uint32(hc))
		}
		if err == nil {
			err = cuda.CopyDtoHLocked(bt.yh, 0, bt.mix, 0, 4*nb*n)
		}
		for t := 0; t < nb && err == nil && nInj > 0; t++ {
			err = cuda.CopyDtoHLocked(bt.yh, 4*(nb*n+t*nInj), bt.lo, 4*(t*L+lowRank), 4*nInj)
		}
		if err == nil {
			err = cuda.SyncLocked()
		}
		return err
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU batched hc mix %s: %v", down.Name, err))
	}
	y := bt.yh.F32()
	for t := 0; t < nb; t++ {
		copy(mixed[t], y[t*n:(t+1)*n])
		if inj != nil {
			copy(inj[t], y[nb*n+t*nInj:nb*n+(t+1)*nInj])
		}
	}
	return true
}

// LinearAttnBatch runs a linear-attention layer for consecutive tokens with one round trip. If
// snap, the state after token t (for all but the last) is also copied into snapshot slot t, for
// Keep (see snapSSM).
func (g *GPUBackend) LinearAttnBatch(s *State, il int, lw *layerWeights, xs, outs [][]float32, snap bool) bool {
	if g.ssm == nil || g.model == nil || g.ssm.w[lw] == nil {
		return false
	}
	sw := g.ssm.w[lw]
	nb := len(xs)
	g.mu.Lock()
	defer g.mu.Unlock()
	bt := g.batch()
	m := g.model
	ds, err := g.ssmState(m, s)
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU ssm state: %v", err))
	}
	if snap {
		for len(ds.snapSt) < nb-1 {
			ds.snapSt = append(ds.snapSt, make([]*cuda.Buffer, len(ds.st)))
			ds.snapHist = append(ds.snapHist, make([]*cuda.Buffer, len(ds.hist)))
		}
		for t := 0; t < nb-1; t++ {
			for _, p := range [2]struct{ live, snap **cuda.Buffer }{{&ds.st[il], &ds.snapSt[t][il]}, {&ds.hist[il], &ds.snapHist[t][il]}} {
				if *p.snap == nil {
					if *p.snap, err = g.alloc((*p.live).Size); err != nil {
						panic(fmt.Sprintf("qwen4: GPU ssm snapshot: %v", err))
					}
				}
			}
		}
	}
	c := m.Config
	S, nK, nV := c.SSMState, c.SSMGroups, c.SSMDtRank
	valDim := S * nV
	convCh := 2*S*nK + valDim
	QZ := lw.wqkvz.Rows
	BA := lw.wBetaAlph.Rows
	blk := [3]uint32{256, 1, 1}
	ss := g.ssm
	cols := lw.wqkvz.Cols
	err = g.Dev.Run(func() error {
		err := bt.uploadX(xs, cols)
		if err == nil {
			err = g.mvB(lw.wqkvz, nb, bt.x.Ptr, cols, bt.qkvz.Ptr, QZ)
		}
		if err == nil {
			err = g.mvB(lw.wBetaAlph, nb, bt.x.Ptr, cols, bt.ba.Ptr, BA)
		}
		for t := 0; t < nb && err == nil; t++ {
			qkvz := bt.qkvz.Ptr + uintptr(4*t*QZ)
			err = ss.conv.LaunchLocked([3]uint32{uint32((convCh + 255) / 256), 1, 1}, blk, 0,
				qkvz, ds.hist[il].Ptr, sw.conv.Ptr, bt.co.Ptr, uint32(convCh))
			if err == nil {
				err = ss.delta.LaunchLocked([3]uint32{uint32(nV), 1, 1}, [3]uint32{512, 1, 1}, 0,
					bt.co.Ptr, qkvz+uintptr(4*convCh), bt.ba.Ptr+uintptr(4*t*BA), ds.st[il].Ptr,
					sw.dt.Ptr, sw.a.Ptr, sw.norm.Ptr, bt.o.Ptr+uintptr(4*t*valDim),
					uint32(nK), uint32(nV), c.Eps, float32(1/math.Sqrt(float64(S))))
			}
			if err == nil && snap && t < nb-1 {
				err = cuda.CopyDtoDLocked(ds.snapSt[t][il], 0, ds.st[il], 0, ds.st[il].Size)
				if err == nil {
					err = cuda.CopyDtoDLocked(ds.snapHist[t][il], 0, ds.hist[il], 0, ds.hist[il].Size)
				}
			}
		}
		if err == nil {
			err = g.mvB(lw.ssmOut, nb, bt.o.Ptr, valDim, bt.y.Ptr, lw.ssmOut.Rows)
		}
		if err == nil {
			err = cuda.CopyDtoHLocked(bt.yh, 0, bt.y, 0, 4*nb*lw.ssmOut.Rows)
		}
		if err == nil {
			err = cuda.SyncLocked()
		}
		return err
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU batched linear attention layer %d: %v", il, err))
	}
	y := bt.yh.F32()
	r := lw.ssmOut.Rows
	for t := 0; t < nb; t++ {
		copy(outs[t][:r], y[t*r:(t+1)*r])
	}
	return true
}

// MoEBatch is MoE for several tokens with one round trip; every routed expert runs on the GPU
// (the misses are copied into the cache first). ys[t] gets token t's expert outputs in the order
// of sels[t], then its unweighted shared expert. It returns false if it cannot run this layer.
func (g *GPUBackend) MoEBatch(lw *layerWeights, sels [][]int, xs, ys [][]float32) bool {
	ge := g.iq[lw]
	if ge == nil || !UploadMisses {
		return false
	}
	for _, sel := range sels {
		if len(sel) > 8 {
			return false
		}
	}
	g.mu.Lock()
	g.waitPrefetch(ge, sels...)
	g.mu.Unlock()
	nb := len(sels)
	nff, n := lw.gateExps.Rows, lw.downExps.Rows
	nsh := lw.gateShexp.Rows
	cols := lw.gateExps.Cols
	D := 9 * n // dbuf stride
	blk := [3]uint32{256, 1, 1}
	type plan struct {
		order, slots [8]int
		nh, nGPU     int
	}
	plans := make([]plan, nb)
	// keep[e]: uses of expert e by the tokens not yet planned, so that a miss of an earlier token
	// does not evict an expert a later one is about to hit
	var keep []int16
	if nb > 1 {
		keep = make([]int16, len(ge.slotOf))
		for _, sel := range sels {
			for _, e := range sel {
				keep[e]++
			}
		}
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	bt := g.batch()
	err := g.Dev.Run(func() error {
		err := bt.uploadX(xs, cols)
		q8x := useQ8(ge, lw)
		vbf := cuda.Q8xBytes(nff)
		if q8x && err == nil {
			err = g.quantLocked(bt.x.Ptr, bt.xq.Ptr, cols, nb, cols)
		}
		silu := func(a, b uintptr, cnt int) {
			if err == nil {
				err = g.siluFn.LaunchLocked([3]uint32{uint32((cnt + 255) / 256), 1, 1}, blk, 0, a, b, uint32(cnt))
			}
		}
		// the shared expert of all tokens
		if err == nil {
			err = g.mvB(lw.gateShexp, nb, bt.x.Ptr, cols, bt.shg.Ptr, nsh)
		}
		if err == nil {
			err = g.mvB(lw.upShexp, nb, bt.x.Ptr, cols, bt.shu.Ptr, nsh)
		}
		silu(bt.shg.Ptr, bt.shu.Ptr, nb*nsh)
		if err == nil {
			err = g.mvB(lw.downShexp, nb, bt.shg.Ptr, nsh, bt.dbuf.Ptr+uintptr(4*8*n), D)
		}
		for t, sel := range sels {
			if err != nil {
				break
			}
			p := &plans[t]
			ge.stats.use(sel)
			if keep != nil {
				for _, e := range sel {
					keep[e]--
				}
			}
			var miss [8]bool
			for i, e := range sel {
				if sl := ge.slotOf[e]; sl >= 0 {
					p.order[p.nh], p.slots[p.nh] = i, int(sl)
					p.nh++
				} else {
					miss[i] = true
				}
			}
			p.nGPU = p.nh
			for i, e := range sel {
				if !miss[i] {
					continue
				}
				sl := ge.stats.victimKeep(ge.expOf, keep)
				if sl < 0 {
					return fmt.Errorf("no cache slot free for expert %d", e)
				}
				if old := ge.expOf[sl]; old >= 0 {
					ge.slotOf[old] = -1
				}
				ge.slotOf[e] = int16(sl)
				ge.expOf[sl] = int16(e)
				p.order[p.nGPU], p.slots[p.nGPU] = i, sl
				p.nGPU++
			}
			g.Hits += p.nh
			g.Misses += len(sel) - p.nh
			g.Swaps += p.nGPU - p.nh

			xp := bt.x.Ptr + uintptr(4*t*cols)
			gb := bt.gbuf.Ptr + uintptr(4*t*8*nff)
			ub := bt.ubuf.Ptr + uintptr(4*t*8*nff)
			db := bt.dbuf.Ptr + uintptr(4*t*D)
			pack := func(k0, cnt int) (ids0, ids1 uint32) {
				for q := 0; q < cnt; q++ {
					if q < 4 {
						ids0 |= uint32(p.slots[k0+q]) << (8 * q)
					} else {
						ids1 |= uint32(p.slots[k0+q]) << (8 * (q - 4))
					}
				}
				return
			}
			iq := func(ty cuda.IQType, w *cuda.Buffer, estr uint64, xp, yp uintptr, rows, cols, xstr, cnt int, ids0, ids1 uint32) {
				if err == nil {
					err = g.iqLocked(q8x, ty, w, estr, xp, yp, rows, cols, xstr, cnt, ids0, ids1)
				}
			}
			xqp := bt.xq.Ptr + uintptr(t*cuda.Q8xBytes(cols))
			gqt := bt.gq.Ptr + uintptr(t*8*vbf)
			experts := func(k0, cnt int) {
				if cnt == 0 {
					return
				}
				ids0, ids1 := pack(k0, cnt)
				gp := gb + uintptr(4*k0*nff)
				up := ub + uintptr(4*k0*nff)
				if q8x {
					iq(ge.gt, ge.gate, ge.gs, xqp, gp, nff, cols, 0, cnt, ids0, ids1)
					iq(ge.ut, ge.up, ge.us, xqp, up, nff, cols, 0, cnt, ids0, ids1)
					silu(gp, up, cnt*nff)
					gq := gqt + uintptr(k0*vbf)
					if err == nil {
						err = g.quantLocked(gp, gq, nff, cnt, nff)
					}
					iq(ge.dt, ge.down, ge.ds, gq, db+uintptr(4*k0*n), n, nff, vbf, cnt, ids0, ids1)
					return
				}
				iq(ge.gt, ge.gate, ge.gs, xp, gp, nff, cols, 0, cnt, ids0, ids1)
				iq(ge.ut, ge.up, ge.us, xp, up, nff, cols, 0, cnt, ids0, ids1)
				silu(gp, up, cnt*nff)
				iq(ge.dt, ge.down, ge.ds, gp, db+uintptr(4*k0*n), n, nff, nff, cnt, ids0, ids1)
			}
			experts(0, p.nh)
			if p.nGPU > p.nh {
				stage := bt.stage[t].Bytes()
				off := 0
				upl := func(buf *cuda.Buffer, x *Experts, str uint64, e, sl int) {
					src := x.Data[e*x.perExpt : (e+1)*x.perExpt]
					copy(stage[off:], src)
					if err == nil {
						err = cuda.CopyHtoDLocked(buf, sl*int(str), bt.stage[t], off, len(src))
					}
					off += len(src)
				}
				for k := p.nh; k < p.nGPU; k++ {
					e, sl := sel[p.order[k]], p.slots[k]
					upl(ge.gate, lw.gateExps, ge.gs, e, sl)
					upl(ge.up, lw.upExps, ge.us, e, sl)
					upl(ge.down, lw.downExps, ge.ds, e, sl)
				}
				experts(p.nh, p.nGPU-p.nh)
			}
		}
		if err == nil {
			err = cuda.CopyDtoHLocked(bt.yh, 0, bt.dbuf, 0, 4*nb*D)
		}
		if err == nil {
			err = cuda.SyncLocked()
		}
		return err
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU batched MoE %s: %v", lw.gateExps.Name, err))
	}
	host := bt.yh.F32()
	for t, sel := range sels {
		p := &plans[t]
		h := host[t*D : (t+1)*D]
		for k := 0; k < p.nGPU; k++ {
			i := p.order[k]
			copy(ys[t][i*n:(i+1)*n], h[k*n:(k+1)*n])
		}
		copy(ys[t][len(sel)*n:(len(sel)+1)*n], h[8*n:9*n])
	}
	return true
}
