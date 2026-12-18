package qwen4

import (
	"fmt"
	"runtime"
	"sort"
	"sync"

	"aqlm-inference/cuda"
	"aqlm-inference/quant"
)

// GPUBackend runs matrix-vector products for the weights it holds on an NVIDIA GPU and falls
// back to the CPU for the rest (the routed experts stay on the CPU). Weights are re-quantized
// to int8 with one float scale per 32 weights when they are uploaded.
type GPUBackend struct {
	Dev   *cuda.Device
	fn    *cuda.Function
	fnF32 *cuda.Function
	fnAct *cuda.Function                                      // matvec_q8_act: int8 matvec + hc_act in one kernel
	fnK   [cuda.NumKQ][cuda.MaxMatVecBatch + 1]*cuda.Function // matvec_<kind>_bN: native k-quants
	mu    sync.Mutex
	mats  map[*Mat]*gpuMat
	xbuf  *cuda.Buffer
	ybuf  *cuda.Buffer
	xh    *cuda.HostBuffer // pinned staging for inputs
	yh    *cuda.HostBuffer // pinned staging for outputs
	cpu   CPUBackend
	Bytes int64 // device bytes used by weights
	model *Model
	ssm   *gpuSSM  // linear-attention layers run whole on the device
	hc    *gpuHC   // hyper-connection mixers
	att   *gpuAttn // full-attention softmax over the device copy of the cache

	// routed experts kept in their GGUF format, per layer
	iq           map[*layerWeights]*gpuExperts
	iqFn         [5]*cuda.Function // by cuda.IQType
	iqFnQ        [4]*cuda.Function // the integer kernels (inputs quantized by quantFn)
	iqFnQH       [4]*cuda.Function // the same with half a warp per row, for rows of at most 512
	quantFn      *cuda.Function
	xq, gq       *cuda.Buffer // quantized expert inputs: x, and the 8 slots' activations
	iqTab        [5]*cuda.Buffer
	sgn          *cuda.Buffer
	siluFn       *cuda.Function
	gbuf         *cuda.Buffer // [slots][nff] gate outputs, then activations
	ubuf         *cuda.Buffer // [slots][nff] up outputs
	dbuf         *cuda.Buffer // [slots+1][NEmbd] down outputs and the shared expert
	shg          *cuda.Buffer
	shu          *cuda.Buffer
	stage        *cuda.HostBuffer // pinned staging for the experts copied into the caches
	ExpertLayers int              // layers with an expert cache on the GPU
	ExpertSlots  int              // cache slots per layer (of NExpert experts)
	Swaps        int              // experts copied into the caches so far
	Hits, Misses int              // routed-expert lookups found in the GPU caches / not found (uploaded, or run on the CPU)
	Shrinks      int              // times makeRoom shrank the expert caches

	bat   *gpuBatch // scratch of the batched ops (gpu_batch.go)
	chain *gpuChain // the chained decode (gpu_chain.go), nil when some block is not on the GPU
}

// ExpertsQ8 runs the i-quant experts with integer (dp4a) kernels on inputs quantized to int8 with
// one scale per 32, as llama.cpp does; false keeps the float kernels.
var ExpertsQ8 = true

// useQ8 reports whether lw's experts (cached in ge) run with the integer kernels. Those load the
// quantized inputs 16 bytes at a time, so both input widths must be multiples of 128 (Q8xBytes(n)
// a multiple of 16).
func useQ8(ge *gpuExperts, lw *layerWeights) bool {
	return ExpertsQ8 && ge.gt <= cuda.IQ3XXS && ge.ut <= cuda.IQ3XXS && ge.dt <= cuda.IQ3XXS &&
		lw.gateExps.Cols%128 == 0 && lw.downExps.Cols%128 == 0
}

// quantLocked queues quant_q8x: nvec vectors of n floats at xp (xstr floats apart) to out.
func (g *GPUBackend) quantLocked(xp, out uintptr, n, nvec, xstr int) error {
	nw := nvec * n / 32
	return g.quantFn.LaunchLocked([3]uint32{uint32((nw + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}, 0,
		xp, out, uint32(n), uint32(nvec), uint32(xstr))
}

// iqLocked queues one i-quant kernel over cnt slots (q8: the integer kernel, xp quantized).
func (g *GPUBackend) iqLocked(q8 bool, t cuda.IQType, w *cuda.Buffer, estr uint64, xp, yp uintptr, rows, cols, xstr, cnt int, ids0, ids1 uint32) error {
	fn, rpb := g.iqFn[t], 8 // rows per block
	if q8 && cols <= 512 {
		fn, rpb = g.iqFnQH[t], 16
	} else if q8 {
		fn = g.iqFnQ[t]
	}
	return fn.LaunchLocked([3]uint32{uint32((rows + rpb - 1) / rpb), uint32(cnt), 1}, [3]uint32{256, 1, 1}, 0,
		w.Ptr, xp, yp, g.iqTab[t].Ptr, g.sgn.Ptr, uint32(rows), uint32(cols), estr, uint32(xstr), ids0, ids1)
}

// MaxExpertSlots caps the expert cache slots per layer (0: as many as fit).
var MaxExpertSlots int

type gpuExperts struct {
	stage          *cuda.HostBuffer // staging for the misses when bigger than GPUBackend.stage holds
	trunk          bool             // a trunk layer's cache, which makeRoom may shrink
	gate, up, down *cuda.Buffer     // cache slots, each holding one expert's GGUF bytes
	gt, ut, dt     cuda.IQType
	gs, us, ds     uint64  // bytes per expert
	slotOf         []int16 // expert -> slot, or -1
	expOf          []int16 // slot -> expert, or -1
	stats          *expStats
}

func iqType(t quant.Type) (cuda.IQType, bool) {
	switch t {
	case quant.IQ2_XXS:
		return cuda.IQ2XXS, true
	case quant.IQ2_XS:
		return cuda.IQ2XS, true
	case quant.IQ2_S:
		return cuda.IQ2S, true
	case quant.IQ3_XXS:
		return cuda.IQ3XXS, true
	}
	return 0, false
}

// moePlan is where one token's selected experts run: order[k] is the position in sel of the k-th
// expert computed on the GPU (the hits, then the misses brought into the cache), slots[k] its cache
// slot; miss lists the experts left to the CPU.
type moePlan struct {
	order, slots [8]int
	nh, nGPU     int
	miss         []int
	shared       bool // the shared expert is already queued (queueSharedLocked)
}

// planMoE looks sel up in lw's cache and, with UploadMisses, assigns slots to the misses (the
// caller holds g.mu). onDev[i] reports whether sel[i] runs on the GPU.
func (g *GPUBackend) planMoE(ge *gpuExperts, sel []int, onDev []bool) moePlan {
	var p moePlan
	ge.stats.use(sel)
	for i, e := range sel {
		if sl := ge.slotOf[e]; sl >= 0 {
			p.order[p.nh], p.slots[p.nh] = i, int(sl)
			p.nh++
			onDev[i] = true
		} else {
			onDev[i] = false
		}
	}
	p.nGPU = p.nh
	if UploadMisses {
		for i, e := range sel {
			if onDev[i] {
				continue
			}
			sl := ge.stats.victim(ge.expOf)
			if sl < 0 {
				p.miss = append(p.miss, e)
				continue
			}
			if old := ge.expOf[sl]; old >= 0 {
				ge.slotOf[old] = -1
			}
			ge.slotOf[e] = int16(sl)
			ge.expOf[sl] = int16(e)
			p.order[p.nGPU], p.slots[p.nGPU] = i, sl
			p.nGPU++
			onDev[i] = true
		}
	} else {
		for i, e := range sel {
			if !onDev[i] {
				p.miss = append(p.miss, e)
			}
		}
	}
	g.Hits += p.nh
	g.Misses += len(sel) - p.nh
	g.Swaps += p.nGPU - p.nh
	return p
}

// queueMoELocked queues, inside Dev.Run, the GPU part of plan p on the input at xp (on the device):
// the hits and the shared expert first, then the misses' uploads (staged by the CPU meanwhile) and
// the misses. Expert k's output lands at dbuf row k, the shared expert's at row 8.
// queueSharedLocked queues the shared expert on the input at xp (on the device): its output lands
// in dbuf row 8.
func (g *GPUBackend) queueSharedLocked(lw *layerWeights, xp uintptr) error {
	shG, shU, shD := g.mats[lw.gateShexp], g.mats[lw.upShexp], g.mats[lw.downShexp]
	n, nsh := lw.downExps.Rows, lw.gateShexp.Rows
	err := g.mvLocked(shG, lw.gateShexp, xp, g.shg.Ptr)
	if err == nil {
		err = g.mvLocked(shU, lw.upShexp, xp, g.shu.Ptr)
	}
	if err == nil {
		err = g.siluFn.LaunchLocked([3]uint32{uint32((nsh + 255) / 256), 1, 1}, [3]uint32{256, 1, 1}, 0, g.shg.Ptr, g.shu.Ptr, uint32(nsh))
	}
	if err == nil {
		err = g.mvLocked(shD, lw.downShexp, g.shg.Ptr, g.dbuf.Ptr+uintptr(8*n*4))
	}
	return err
}

func (g *GPUBackend) queueMoELocked(lw *layerWeights, ge *gpuExperts, sel []int, p *moePlan, xp uintptr) error {
	nff, n := lw.gateExps.Rows, lw.downExps.Rows
	blk := [3]uint32{256, 1, 1}
	cols := lw.gateExps.Cols
	var err error
	pack := func(k0, cnt int) (ids0, ids1 uint32) {
		for j := 0; j < cnt; j++ {
			if j < 4 {
				ids0 |= uint32(p.slots[k0+j]) << (8 * j)
			} else {
				ids1 |= uint32(p.slots[k0+j]) << (8 * (j - 4))
			}
		}
		return
	}
	q8x := useQ8(ge, lw)
	vbf := cuda.Q8xBytes(nff)
	iq := func(t cuda.IQType, w *cuda.Buffer, estr uint64, xp, yp uintptr, rows, cols, xstr, cnt int, ids0, ids1 uint32) {
		if err == nil {
			err = g.iqLocked(q8x, t, w, estr, xp, yp, rows, cols, xstr, cnt, ids0, ids1)
		}
	}
	silu := func(a, b uintptr, cnt int) {
		if err == nil {
			err = g.siluFn.LaunchLocked([3]uint32{uint32((cnt + 255) / 256), 1, 1}, blk, 0, a, b, uint32(cnt))
		}
	}
	// experts k0..k0+cnt-1 of order: outputs at row k of gbuf/ubuf/dbuf
	experts := func(k0, cnt int) {
		if cnt == 0 {
			return
		}
		ids0, ids1 := pack(k0, cnt)
		gp := g.gbuf.Ptr + uintptr(4*k0*nff)
		up := g.ubuf.Ptr + uintptr(4*k0*nff)
		if q8x {
			iq(ge.gt, ge.gate, ge.gs, g.xq.Ptr, gp, nff, cols, 0, cnt, ids0, ids1)
			iq(ge.ut, ge.up, ge.us, g.xq.Ptr, up, nff, cols, 0, cnt, ids0, ids1)
			silu(gp, up, cnt*nff)
			gq := g.gq.Ptr + uintptr(k0*vbf)
			if err == nil {
				err = g.quantLocked(gp, gq, nff, cnt, nff)
			}
			iq(ge.dt, ge.down, ge.ds, gq, g.dbuf.Ptr+uintptr(4*k0*n), n, nff, vbf, cnt, ids0, ids1)
			return
		}
		iq(ge.gt, ge.gate, ge.gs, xp, gp, nff, cols, 0, cnt, ids0, ids1)
		iq(ge.ut, ge.up, ge.us, xp, up, nff, cols, 0, cnt, ids0, ids1)
		silu(gp, up, cnt*nff)
		// down reads expert k's activations at gbuf[k*nff]: the kernel's input stride
		iq(ge.dt, ge.down, ge.ds, gp, g.dbuf.Ptr+uintptr(4*k0*n), n, nff, nff, cnt, ids0, ids1)
	}
	if q8x {
		err = g.quantLocked(xp, g.xq.Ptr, cols, 1, cols)
	}
	// the hits and the shared expert run while the CPU stages the misses
	experts(0, p.nh)
	if !p.shared && err == nil {
		err = g.queueSharedLocked(lw, xp)
	}
	if p.nGPU > p.nh {
		stg := g.stage
		if ge.stage != nil {
			stg = ge.stage
		}
		stage := stg.Bytes()
		off := 0
		up := func(buf *cuda.Buffer, x *Experts, str uint64, e, sl int) {
			src := x.Data[e*x.perExpt : (e+1)*x.perExpt]
			copy(stage[off:], src)
			if err == nil {
				err = cuda.CopyHtoDLocked(buf, sl*int(str), stg, off, len(src))
			}
			off += len(src)
		}
		for k := p.nh; k < p.nGPU; k++ {
			e, sl := sel[p.order[k]], p.slots[k]
			up(ge.gate, lw.gateExps, ge.gs, e, sl)
			up(ge.up, lw.upExps, ge.us, e, sl)
			up(ge.down, lw.downExps, ge.ds, e, sl)
		}
		experts(p.nh, p.nGPU-p.nh)
	}
	return err
}

// MoE implements moeBackend. Each layer keeps a cache of experts on the GPU; with UploadMisses the
// experts that miss are copied into slots picked by the cache policy and everything runs on the GPU,
// otherwise the CPU runs the misses.
func (g *GPUBackend) MoE(lw *layerWeights, sel []int, x, ys []float32, onDev []bool, cpu func(miss []int)) bool {
	ge := g.iq[lw]
	if ge == nil || len(sel) > 8 {
		return false
	}
	n := lw.downExps.Rows
	cols := lw.gateExps.Cols
	// the cache bookkeeping below is shared state: hold the lock for all of it
	g.mu.Lock()
	defer g.mu.Unlock()
	p := g.planMoE(ge, sel, onDev)
	copy(g.xh.F32(), x[:cols])
	g.Dev.Label = "moe"
	rerr := g.Dev.Run(func() error {
		err := cuda.CopyHtoDLocked(g.xbuf, 0, g.xh, 0, 4*cols)
		if err == nil {
			err = g.queueMoELocked(lw, ge, sel, &p, g.xbuf.Ptr)
		}
		if err == nil {
			err = cuda.CopyDtoHLocked(g.yh, 0, g.dbuf, 0, 4*9*n)
		}
		return err
	})
	cpu(p.miss)
	if rerr == nil {
		g.Dev.Label = "moe-sync"
		rerr = g.Dev.Run(cuda.SyncLocked)
	}
	if rerr != nil {
		panic(fmt.Sprintf("qwen4: GPU MoE %s: %v", lw.gateExps.Name, rerr))
	}
	host := g.yh.F32()
	for k := 0; k < p.nGPU; k++ {
		i := p.order[k]
		copy(ys[i*n:(i+1)*n], host[k*n:(k+1)*n])
	}
	copy(ys[len(sel)*n:(len(sel)+1)*n], host[8*n:9*n])
	return true
}

// enableExperts sets up the expert caches: every layer whose experts are i-quants gets the same
// number of cache slots, as many as fit while free device memory stays above reserveMiB.
func (g *GPUBackend) enableExperts(m *Model, reserveMiB int) error {
	dev := g.Dev
	mod, err := dev.LoadPTX(cuda.IQKernelsPTX)
	if err != nil {
		return err
	}
	for t := cuda.IQ2XXS; t <= cuda.Q80; t++ {
		if g.iqFn[t], err = mod.Function(cuda.IQKernelName(t)); err != nil {
			return err
		}
	}
	if g.siluFn, err = mod.Function("silu_mul"); err != nil {
		return err
	}
	for t := cuda.IQ2XXS; t <= cuda.IQ3XXS; t++ {
		if g.iqFnQ[t], err = mod.Function(cuda.IQKernelNameQ8(t)); err != nil {
			return err
		}
		if g.iqFnQH[t], err = mod.Function(cuda.IQKernelNameQ8H(t)); err != nil {
			return err
		}
	}
	if g.quantFn, err = mod.Function("quant_q8x"); err != nil {
		return err
	}
	for i, qt := range []quant.Type{quant.IQ2_XXS, quant.IQ2_XS, quant.IQ2_S, quant.IQ3_XXS} {
		tab := quant.GridTable(qt)
		if g.iqTab[i], err = dev.Alloc(len(tab)); err != nil {
			return err
		}
		if err = cuda.Upload(dev, g.iqTab[i], 0, tab); err != nil {
			return err
		}
	}
	g.iqTab[cuda.Q80] = g.iqTab[0] // unused by mv_q8_0
	if g.sgn, err = dev.Alloc(128); err != nil {
		return err
	}
	if err = cuda.Upload(dev, g.sgn, 0, quant.KSigns()); err != nil {
		return err
	}
	c := m.Config
	alloc := func(n int) *cuda.Buffer {
		if err != nil {
			return nil
		}
		var b *cuda.Buffer
		b, err = dev.Alloc(n)
		return b
	}
	g.gbuf = alloc(4 * 8 * c.NFFExp)
	g.ubuf = alloc(4 * 8 * c.NFFExp)
	g.dbuf = alloc(4 * 9 * c.NEmbd)
	g.shg = alloc(4 * c.NFFShexp)
	g.shu = alloc(4 * c.NFFShexp)
	g.xq = alloc(cuda.Q8xBytes(c.NEmbd))
	g.gq = alloc(8 * cuda.Q8xBytes(c.NFFExp))
	if err != nil {
		return err
	}

	var layers []*layerWeights
	perSlot := 0
	for i := range m.w.layers {
		lw := &m.w.layers[i]
		_, ok1 := iqType(lw.gateExps.Type)
		_, ok2 := iqType(lw.upExps.Type)
		_, ok3 := iqType(lw.downExps.Type)
		if !ok1 || !ok2 || !ok3 || g.mats[lw.gateShexp] == nil || g.mats[lw.upShexp] == nil || g.mats[lw.downShexp] == nil {
			continue
		}
		layers = append(layers, lw)
		perSlot += lw.gateExps.perExpt + lw.upExps.perExpt + lw.downExps.perExpt
	}
	if len(layers) == 0 {
		return nil
	}
	free, _, err := dev.MemInfo()
	if err != nil {
		return err
	}
	avail := int64(free) - int64(reserveMiB)<<20
	slots := int(min(int64(c.NExpert), avail/int64(perSlot)))
	if MaxExpertSlots > 0 {
		slots = min(slots, MaxExpertSlots)
	}
	if slots < c.NExpertUsed {
		return nil
	}
	maxPer := 0
	for _, lw := range layers {
		maxPer = max(maxPer, lw.gateExps.perExpt+lw.upExps.perExpt+lw.downExps.perExpt)
	}
	if g.stage, err = dev.AllocHost(8 * maxPer); err != nil {
		return err
	}
	g.iq = map[*layerWeights]*gpuExperts{}
	for _, lw := range layers {
		gt, _ := iqType(lw.gateExps.Type)
		ut, _ := iqType(lw.upExps.Type)
		dt, _ := iqType(lw.downExps.Type)
		ge := &gpuExperts{gt: gt, ut: ut, dt: dt,
			gs: uint64(lw.gateExps.perExpt), us: uint64(lw.upExps.perExpt), ds: uint64(lw.downExps.perExpt),
			slotOf: make([]int16, c.NExpert), expOf: make([]int16, slots), stats: newExpStats(c.NExpert), trunk: true}
		for i := range ge.slotOf {
			ge.slotOf[i] = -1
		}
		for i := range ge.expOf {
			ge.expOf[i] = -1
		}
		ge.gate = alloc(slots * lw.gateExps.perExpt)
		ge.up = alloc(slots * lw.upExps.perExpt)
		ge.down = alloc(slots * lw.downExps.perExpt)
		if err != nil {
			return err
		}
		g.iq[lw] = ge
		g.Bytes += int64(slots) * int64(lw.gateExps.perExpt+lw.upExps.perExpt+lw.downExps.perExpt)
	}
	g.ExpertSlots = slots
	g.ExpertLayers = len(layers)
	return nil
}

// makeRoom frees at least need bytes of device memory (plus some slack, so it rarely runs twice)
// by shrinking the trunk's expert caches. The caches start empty again and refill on demand, so
// only some speed is lost. It reports whether it freed anything.
func (g *GPUBackend) makeRoom(need int64) bool {
	var per int64
	var layers []*gpuExperts
	for _, ge := range g.iq {
		if ge.trunk {
			layers = append(layers, ge)
			per += int64(ge.gs + ge.us + ge.ds)
		}
	}
	if per == 0 || g.model == nil {
		return false
	}
	drop := int((need + 256<<20 + per - 1) / per)
	slots := g.ExpertSlots - drop
	if slots < g.model.Config.NExpertUsed {
		return false
	}
	for _, ge := range layers {
		g.Dev.Free(ge.gate)
		g.Dev.Free(ge.up)
		g.Dev.Free(ge.down)
	}
	for _, ge := range layers {
		var err error
		if ge.gate, err = g.Dev.Alloc(slots * int(ge.gs)); err == nil {
			if ge.up, err = g.Dev.Alloc(slots * int(ge.us)); err == nil {
				ge.down, err = g.Dev.Alloc(slots * int(ge.ds))
			}
		}
		if err != nil {
			panic(fmt.Sprintf("qwen4: shrinking the expert caches: %v", err))
		}
		for i := range ge.slotOf {
			ge.slotOf[i] = -1
		}
		ge.expOf = ge.expOf[:slots]
		for i := range ge.expOf {
			ge.expOf[i] = -1
		}
	}
	g.Bytes -= int64(drop) * per
	g.ExpertSlots = slots
	g.Shrinks++
	return true
}

type gpuMat struct {
	q, s *cuda.Buffer // int8 weights and per-32 scales, or
	k    *cuda.Buffer // the GGUF k-quant blocks (kt: cuda.KQ4, KQ5 or KQ6), or
	kt   int
	f32  *cuda.Buffer // float32 weights (the routers, kept exact)
}

// quantized reports whether gm is a quantized dense matrix (int8 or native k-quant).
func (gm *gpuMat) quantized() bool { return gm != nil && (gm.q != nil || gm.k != nil) }

// NativeKQuant keeps the Q4_K, Q5_K and Q6_K matrices in their GGUF format on the GPU instead of
// re-quantizing them to int8 (9 bits per weight): decode reads 4.5, 5.5 or 6.6 bits per weight.
// Matrices of fewer than 1024 columns stay int8 (with a single 256-weight block per row the native
// kernels leave most of each warp idle).
var NativeKQuant = true

// nativeKind is x's native kernel kind, or -1.
func nativeKind(x *Mat) int {
	if !NativeKQuant || x.Cols < 1024 || x.Cols%256 != 0 {
		return -1
	}
	switch x.Type {
	case quant.Q4_K:
		return cuda.KQ4
	case quant.Q5_K:
		return cuda.KQ5
	case quant.Q6_K:
		return cuda.KQ6
	}
	return -1
}

// mvLocked queues y = m·x for one token inside Dev.Run, whatever the matrix's device format.
func (g *GPUBackend) mvLocked(gm *gpuMat, m *Mat, xp, yp uintptr) error {
	grid, blk := [3]uint32{uint32((m.Rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}
	switch {
	case gm.f32 != nil:
		return g.fnF32.LaunchLocked(grid, blk, 0, gm.f32.Ptr, xp, yp, m.Rows, m.Cols)
	case gm.k != nil:
		return g.fnK[gm.kt][1].LaunchLocked(grid, blk, 0, gm.k.Ptr, xp, yp, m.Rows, m.Cols, uint32(0), uint32(0))
	}
	return g.fn.LaunchLocked(grid, blk, 0, gm.q.Ptr, gm.s.Ptr, xp, yp, m.Rows, m.Cols)
}

// MatVec implements Backend.
func (g *GPUBackend) MatVec(m *Mat, x, out []float32) {
	gm := g.mats[m]
	if gm == nil {
		g.cpu.MatVec(m, x, out)
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	xh, yh := g.xh.F32(), g.yh.F32()
	copy(xh, x[:m.Cols])
	g.Dev.Label = matVecLabel(m)
	err := g.Dev.Run(func() error {
		if err := cuda.CopyHtoDLocked(g.xbuf, 0, g.xh, 0, 4*m.Cols); err != nil {
			return err
		}
		if err := g.mvLocked(gm, m, g.xbuf.Ptr, g.ybuf.Ptr); err != nil {
			return err
		}
		if err := cuda.CopyDtoHLocked(g.yh, 0, g.ybuf, 0, 4*m.Rows); err != nil {
			return err
		}
		return cuda.SyncLocked()
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU matvec %s: %v", m.Name, err))
	}
	copy(out[:m.Rows], yh)
}

// denseMats lists the matrices every token uses, except the routed experts.
func (w *weights) denseMats() []*Mat {
	var ms []*Mat
	add := func(m ...*Mat) {
		for _, x := range m {
			if x != nil {
				ms = append(ms, x)
			}
		}
	}
	add(w.output, w.hcHeadDown, w.hcHeadUp)
	for i := range w.layers {
		l := &w.layers[i]
		add(l.hcAttnDownInject, l.hcAttnUp, l.hcFFNDownInject, l.hcFFNUp,
			l.wq, l.wk, l.wv, l.wo, l.wqkvz, l.wBetaAlph, l.ssmOut,
			l.pleKey, l.pleValue, l.gateShexp, l.upShexp, l.downShexp)
	}
	return ms
}

// EnableGPU uploads the dense weights to GPU 0, up to budgetMiB MiB, and switches the model to
// the GPU backend. Matrices that do not fit keep running on the CPU.
func EnableGPU(m *Model, budgetMiB int) (*GPUBackend, error) {
	dev, err := cuda.Open(0)
	if err != nil {
		return nil, err
	}
	mod, err := dev.LoadPTX(cuda.MatVecQ8PTX)
	if err != nil {
		return nil, err
	}
	fn, err := mod.Function("matvec_q8")
	if err != nil {
		return nil, err
	}
	g := &GPUBackend{Dev: dev, fn: fn, mats: map[*Mat]*gpuMat{}}
	if g.fnAct, err = mod.Function("matvec_q8_act"); err != nil {
		return nil, err
	}
	modK, err := dev.LoadPTX(cuda.KQuantPTX)
	if err != nil {
		return nil, err
	}
	for kind := 0; kind < cuda.NumKQ; kind++ {
		for nb := 1; nb <= cuda.MaxMatVecBatch; nb++ {
			if g.fnK[kind][nb], err = modK.Function(cuda.MatVecKName(kind, nb)); err != nil {
				return nil, err
			}
		}
	}

	mats := m.w.denseMats()
	maxCols, maxRows := 0, 0
	for _, x := range mats {
		maxCols = max(maxCols, x.Cols)
		maxRows = max(maxRows, x.Rows)
	}
	if g.xbuf, err = dev.Alloc(maxCols * 4); err != nil {
		return nil, err
	}
	if g.ybuf, err = dev.Alloc(maxRows * 4); err != nil {
		return nil, err
	}
	if g.xh, err = dev.AllocHost(maxCols * 4); err != nil {
		return nil, err
	}
	if g.yh, err = dev.AllocHost(max(maxRows, 9*m.Config.NEmbd) * 4); err != nil {
		return nil, err
	}

	// the CPU is slowest on the 5- and 6-bit k-quants, so those go first if memory runs short
	cost := func(t quant.Type) int {
		switch t {
		case quant.Q5_K, quant.Q6_K:
			return 0
		case quant.Q4_K:
			return 1
		case quant.BF16, quant.F16, quant.F32:
			return 2
		}
		return 3
	}
	sort.SliceStable(mats, func(i, j int) bool { return cost(mats[i].Type) < cost(mats[j].Type) })

	budget := int64(budgetMiB) << 20
	for _, x := range mats {
		if x.Cols%cuda.Q8Block != 0 {
			continue
		}
		need := int64(x.Rows*x.Cols) + int64(x.Rows*x.Cols/cuda.Q8Block*4)
		kind := nativeKind(x)
		if kind >= 0 {
			need = int64(len(x.Data))
		}
		if g.Bytes+need > budget {
			continue
		}
		var gm *gpuMat
		if kind >= 0 {
			gm, err = uploadRaw(dev, x, kind)
		} else {
			gm, err = uploadQ8(dev, x)
		}
		if err != nil {
			return nil, fmt.Errorf("upload %s: %w", x.Name, err)
		}
		g.mats[x] = gm
		g.Bytes += need
	}
	// the routers stay float32 (expert selection must match the reference exactly)
	modF, err := dev.LoadPTX(cuda.MatVecF32PTX)
	if err != nil {
		return nil, err
	}
	if g.fnF32, err = modF.Function("matvec_f32"); err != nil {
		return nil, err
	}
	for i := range m.w.layers {
		r := m.w.layers[i].gateInp
		if r == nil || r.Type != quant.F32 || r.Cols%4 != 0 {
			continue
		}
		b, err := dev.Alloc(len(r.Data))
		if err != nil {
			return nil, err
		}
		if err := cuda.Upload(dev, b, 0, r.Data); err != nil {
			return nil, err
		}
		g.mats[r] = &gpuMat{f32: b}
		g.Bytes += int64(len(r.Data))
	}

	g.model = m
	if err := g.enableHC(m); err != nil {
		return nil, fmt.Errorf("hc mixer: %w", err)
	}
	if err := g.enableSSM(m); err != nil {
		return nil, fmt.Errorf("linear attention: %w", err)
	}
	if err := g.enableAttn(m); err != nil {
		return nil, err
	}
	if err := g.enableExperts(m, 400); err != nil {
		return nil, fmt.Errorf("experts: %w", err)
	}
	if err := g.enableChain(m); err != nil {
		return nil, fmt.Errorf("chained decode: %w", err)
	}
	m.Backend = g
	return g, nil
}

// Coverage reports how many of the dense matrices are on the GPU.
func (g *GPUBackend) Coverage(m *Model) (onGPU, total int) {
	for _, x := range m.w.denseMats() {
		total++
		if g.mats[x] != nil {
			onGPU++
		}
	}
	return
}

// uploadRaw copies x's GGUF blocks to the device for kind's kernel (Q6_K repacked, same size).
func uploadRaw(dev *cuda.Device, x *Mat, kind int) (*gpuMat, error) {
	data := x.Data
	if kind == cuda.KQ6 {
		data = cuda.RepackQ6K(data, x.Rows, x.Cols)
	}
	b, err := dev.Alloc(len(data))
	if err != nil {
		return nil, err
	}
	if err := cuda.Upload(dev, b, 0, data); err != nil {
		dev.Free(b)
		return nil, err
	}
	return &gpuMat{k: b, kt: kind}, nil
}

// uploadQ8 dequantizes x on the CPU (in parallel, a slab of rows at a time), re-quantizes it to
// int8 + per-32 scales and copies it to the device.
func uploadQ8(dev *cuda.Device, x *Mat) (*gpuMat, error) {
	nb := x.Cols / cuda.Q8Block
	qb, err := dev.Alloc(x.Rows * x.Cols)
	if err != nil {
		return nil, err
	}
	sb, err := dev.Alloc(x.Rows * nb * 4)
	if err != nil {
		dev.Free(qb)
		return nil, err
	}
	slab := max(1, (16<<20)/x.Cols) // about 16M weights per slab
	q := make([]int8, slab*x.Cols)
	s := make([]float32, slab*nb)
	workers := runtime.GOMAXPROCS(0)
	for r0 := 0; r0 < x.Rows; r0 += slab {
		r1 := min(x.Rows, r0+slab)
		var wg sync.WaitGroup
		for wk := 0; wk < workers; wk++ {
			wg.Add(1)
			go func(wk int) {
				defer wg.Done()
				row := make([]float32, x.Cols)
				for r := r0 + wk; r < r1; r += workers {
					quant.DequantRow(x.Type, x.Row(r), row)
					i := r - r0
					cuda.QuantizeQ8(row, q[i*x.Cols:(i+1)*x.Cols], s[i*nb:(i+1)*nb])
				}
			}(wk)
		}
		wg.Wait()
		n := r1 - r0
		if err := cuda.Upload(dev, qb, r0*x.Cols, q[:n*x.Cols]); err != nil {
			return nil, err
		}
		if err := cuda.Upload(dev, sb, r0*nb*4, s[:n*nb]); err != nil {
			return nil, err
		}
	}
	return &gpuMat{q: qb, s: sb}, nil
}

// matVecLabel names m's kind for the device profile.
func matVecLabel(m *Mat) string {
	if m.Type == quant.F32 {
		return "mv-f32"
	}
	if m.Rows > 100000 {
		return "mv-head"
	}
	return "mv"
}
