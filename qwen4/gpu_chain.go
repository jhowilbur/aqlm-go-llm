package qwen4

import (
	"fmt"
	"time"

	"aqlm-inference/cuda"
	"aqlm-inference/quant"
)

// ChainDecode lets Forward keep the residual streams on the GPU between layers (see
// forwardChain): a linear-attention layer then costs one host round trip (reading the router
// logits) instead of about seven. False runs every block through its own round trip.
var ChainDecode = true

// OverlapShared queues the shared expert right after the router readback, so it runs while the
// host picks the routed experts.
var OverlapShared = true

// chainBackend is implemented by backends that can run whole layers with the residual streams
// on their device. All calls but chainRouter, chainGetRes and chainHead only queue work.
type chainBackend interface {
	canChain(s *State) bool
	// chainSetRes copies the host residual streams to the device, chainGetRes back.
	chainSetRes(res []float32)
	chainGetRes(res []float32)
	// chainAttnLinear runs linear-attention layer il's attention half on the device streams.
	chainAttnLinear(s *State, il int, lw *layerWeights)
	// chainAttnQKV mixes full-attention layer lw's input on the device and returns its q, k and v
	// projections; chainAttnOut projects the attention output o and adds it to the streams.
	chainAttnQKV(lw *layerWeights, q, k, v []float32)
	chainAttnOut(lw *layerWeights, o []float32)
	// chainRouter mixes the FFN input on the device and returns it (x) and the router logits.
	chainRouter(lw *layerWeights, router, x []float32)
	// chainMoE runs the FFN with experts sel (weights wts, shared-expert gate sg) and adds it to
	// the device streams.
	chainMoE(lw *layerWeights, sel []int, wts []float32, sg float32)
	// chainHead runs the output mixer and head: logits, and the final streams in res.
	chainHead(w *weights, logits, res []float32)
}

type gpuChain struct {
	norm, comb, ffn *cuda.Function
	res, xn, rlog   *cuda.Buffer
	resH, rlogH     *cuda.HostBuffer
	mixH            *cuda.HostBuffer
	ev              *cuda.Event               // after the router readback
	vecs            map[*float32]*cuda.Buffer // device copies of the norm weights
}

// enableChain sets up the chained decode when every block of every layer runs on the device
// (full-attention layers excepted: they go through the host).
func (g *GPUBackend) enableChain(m *Model) error {
	c := m.Config
	w := m.w
	if g.hc == nil || g.ssm == nil || len(g.iq) != c.NLayer || !g.mats[w.output].quantized() ||
		!g.canHC(w.hcHeadDown, w.hcHeadUp) {
		return nil
	}
	for il := range w.layers {
		lw := &w.layers[il]
		if !g.canHC(lw.hcAttnDownInject, lw.hcAttnUp) || !g.canHC(lw.hcFFNDownInject, lw.hcFFNUp) ||
			g.mats[lw.gateInp] == nil || g.mats[lw.gateInp].f32 == nil || g.iq[lw] == nil ||
			(c.Recurrent[il] && g.ssm.w[lw] == nil) ||
			(!c.Recurrent[il] && (!g.q8(lw.wq) || !g.q8(lw.wk) || !g.q8(lw.wv) || !g.q8(lw.wo))) {
			return nil
		}
	}
	mod, err := g.Dev.LoadPTX(cuda.ChainPTX)
	if err != nil {
		return err
	}
	ch := &gpuChain{vecs: map[*float32]*cuda.Buffer{}}
	if ch.ev, err = g.Dev.NewEvent(); err != nil {
		return err
	}
	if ch.norm, err = mod.Function("hc_norm"); err != nil {
		return err
	}
	if ch.comb, err = mod.Function("hc_combine"); err != nil {
		return err
	}
	if ch.ffn, err = mod.Function("ffn_combine"); err != nil {
		return err
	}
	hcDim := c.HC * c.NEmbd
	alloc := func(n int) *cuda.Buffer {
		if err != nil {
			return nil
		}
		var b *cuda.Buffer
		b, err = g.Dev.Alloc(n)
		return b
	}
	ch.res = alloc(4 * hcDim)
	ch.xn = alloc(4 * hcDim)
	ch.rlog = alloc(4 * c.NExpert)
	up := func(v []float32) {
		if err != nil || ch.vecs[&v[0]] != nil {
			return
		}
		b := alloc(4 * len(v))
		if err == nil {
			err = cuda.Upload(g.Dev, b, 0, v)
			ch.vecs[&v[0]] = b
			g.Bytes += int64(4 * len(v))
		}
	}
	up(w.hcHeadNorm)
	for il := range w.layers {
		lw := &w.layers[il]
		up(lw.hcAttnNorm)
		up(lw.hcFFNNorm)
	}
	if err != nil {
		return err
	}
	if ch.resH, err = g.Dev.AllocHost(4 * hcDim); err != nil {
		return err
	}
	if ch.rlogH, err = g.Dev.AllocHost(4 * c.NExpert); err != nil {
		return err
	}
	if ch.mixH, err = g.Dev.AllocHost(4 * c.NEmbd); err != nil {
		return err
	}
	g.chain = ch
	return nil
}

// q8 reports whether m is on the device in int8.
func (g *GPUBackend) q8(m *Mat) bool { return g.mats[m].quantized() }

func (g *GPUBackend) canChain(s *State) bool {
	return ChainDecode && g.chain != nil && UploadMisses && g.ExpertSlots >= 2*g.model.Config.NExpertUsed
}

func (g *GPUBackend) chainSetRes(res []float32) {
	ch := g.chain
	g.mu.Lock()
	defer g.mu.Unlock()
	copy(ch.resH.F32(), res)
	g.Dev.Label = "chain-io"
	if err := g.Dev.Run(func() error { return cuda.CopyHtoDLocked(ch.res, 0, ch.resH, 0, 4*len(res)) }); err != nil {
		panic(fmt.Sprintf("qwen4: GPU chain upload: %v", err))
	}
}

func (g *GPUBackend) chainGetRes(res []float32) {
	ch := g.chain
	g.mu.Lock()
	defer g.mu.Unlock()
	g.Dev.Label = "chain-io"
	err := g.Dev.Run(func() error {
		if err := cuda.CopyDtoHLocked(ch.resH, 0, ch.res, 0, 4*len(res)); err != nil {
			return err
		}
		return cuda.SyncLocked()
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU chain download: %v", err))
	}
	copy(res, ch.resH.F32())
}

// normLocked queues the grouped RMS norm of the device streams with weights wn into chain.xn.
func (g *GPUBackend) normLocked(wn []float32) error {
	ch, c := g.chain, g.model.Config
	return ch.norm.LaunchLocked([3]uint32{uint32(c.HC), 1, 1}, [3]uint32{256, 1, 1}, 0,
		ch.res.Ptr, ch.vecs[&wn[0]].Ptr, ch.xn.Ptr, uint32(c.NEmbd), c.Eps)
}

// injPtr is where queueHCLocked leaves the injection logits.
func (g *GPUBackend) injPtr() uintptr { return g.hc.lo.Ptr + uintptr(4*g.model.Config.HCLowRank) }

func (g *GPUBackend) chainAttnLinear(s *State, il int, lw *layerWeights) {
	ch, c := g.chain, g.model.Config
	n := c.NEmbd
	g.mu.Lock()
	defer g.mu.Unlock()
	ds, err := g.ssmState(g.model, s)
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU ssm state: %v", err))
	}
	g.Dev.Label = "chain-attn"
	err = g.Dev.Run(func() error {
		err := g.normLocked(lw.hcAttnNorm)
		if err == nil {
			err = g.queueHCLocked(ch.xn.Ptr, lw.hcAttnDownInject, lw.hcAttnUp, c.HCLowRank, 1/float32(c.HC), n)
		}
		if err == nil {
			err = g.queueSSMLocked(ds, il, lw, g.hc.mix.Ptr, g.ybuf.Ptr)
		}
		if err == nil {
			err = ch.comb.LaunchLocked([3]uint32{uint32((c.HC*n + 255) / 256), 1, 1}, [3]uint32{256, 1, 1}, 0,
				ch.res.Ptr, g.ybuf.Ptr, g.injPtr(), uint32(n), uint32(c.HC))
		}
		return err
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU chain layer %d: %v", il, err))
	}
}

func (g *GPUBackend) chainAttnQKV(lw *layerWeights, q, k, v []float32) {
	ch, c := g.chain, g.model.Config
	g.mu.Lock()
	defer g.mu.Unlock()
	mats := [3]*Mat{lw.wq, lw.wk, lw.wv}
	g.Dev.Label = "chain-attn"
	err := g.Dev.Run(func() error {
		err := g.normLocked(lw.hcAttnNorm)
		if err == nil {
			err = g.queueHCLocked(ch.xn.Ptr, lw.hcAttnDownInject, lw.hcAttnUp, c.HCLowRank, 1/float32(c.HC), c.NEmbd)
		}
		off := 0
		for _, mt := range mats {
			gm := g.mats[mt]
			if err == nil {
				err = g.mvLocked(gm, mt, g.hc.mix.Ptr, g.ybuf.Ptr+uintptr(4*off))
			}
			off += mt.Rows
		}
		if err == nil {
			err = cuda.CopyDtoHLocked(g.yh, 0, g.ybuf, 0, 4*off)
		}
		if err == nil {
			err = cuda.SyncLocked()
		}
		return err
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU chain qkv %s: %v", lw.wq.Name, err))
	}
	y := g.yh.F32()
	copy(q[:lw.wq.Rows], y)
	copy(k[:lw.wk.Rows], y[lw.wq.Rows:])
	copy(v[:lw.wv.Rows], y[lw.wq.Rows+lw.wk.Rows:])
}

func (g *GPUBackend) chainAttnOut(lw *layerWeights, o []float32) {
	ch, c := g.chain, g.model.Config
	n := c.NEmbd
	g.mu.Lock()
	defer g.mu.Unlock()
	wo := lw.wo
	gm := g.mats[wo]
	copy(g.xh.F32(), o[:wo.Cols])
	g.Dev.Label = "chain-attn"
	err := g.Dev.Run(func() error {
		err := cuda.CopyHtoDLocked(g.xbuf, 0, g.xh, 0, 4*wo.Cols)
		if err == nil {
			err = g.mvLocked(gm, wo, g.xbuf.Ptr, g.ybuf.Ptr)
		}
		if err == nil {
			err = ch.comb.LaunchLocked([3]uint32{uint32((c.HC*n + 255) / 256), 1, 1}, [3]uint32{256, 1, 1}, 0,
				ch.res.Ptr, g.ybuf.Ptr, g.injPtr(), uint32(n), uint32(c.HC))
		}
		return err
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU chain %s: %v", wo.Name, err))
	}
}

func (g *GPUBackend) chainRouter(lw *layerWeights, router, x []float32) {
	ch, c := g.chain, g.model.Config
	g.mu.Lock()
	defer g.mu.Unlock()
	r := lw.gateInp
	g.Dev.Label = "chain-ffn"
	err := g.Dev.Run(func() error {
		err := g.normLocked(lw.hcFFNNorm)
		if err == nil {
			err = g.queueHCLocked(ch.xn.Ptr, lw.hcFFNDownInject, lw.hcFFNUp, c.HCLowRank, 1/float32(c.HC), c.NEmbd)
		}
		if err == nil {
			err = g.fnF32.LaunchLocked([3]uint32{uint32((r.Rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}, 0,
				g.mats[r].f32.Ptr, g.hc.mix.Ptr, ch.rlog.Ptr, r.Rows, r.Cols)
		}
		if err == nil {
			err = cuda.CopyDtoHLocked(ch.rlogH, 0, ch.rlog, 0, 4*r.Rows)
		}
		if err == nil {
			err = cuda.CopyDtoHLocked(ch.mixH, 0, g.hc.mix, 0, 4*c.NEmbd)
		}
		if !OverlapShared {
			if err == nil {
				err = cuda.SyncLocked()
			}
			return err
		}
		// the shared expert needs no routing: it runs while the host picks the experts
		if err == nil {
			err = ch.ev.RecordLocked()
		}
		if err == nil {
			err = g.queueSharedLocked(lw, g.hc.mix.Ptr)
		}
		if err == nil {
			err = ch.ev.WaitLocked()
		}
		return err
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU chain router %s: %v", r.Name, err))
	}
	copy(router[:r.Rows], ch.rlogH.F32())
	copy(x[:c.NEmbd], ch.mixH.F32())
}

func (g *GPUBackend) chainMoE(lw *layerWeights, sel []int, wts []float32, sg float32) {
	ch, c := g.chain, g.model.Config
	n := c.NEmbd
	ge := g.iq[lw]
	g.mu.Lock()
	defer g.mu.Unlock()
	var onDev [8]bool
	p := g.planMoE(ge, sel, onDev[:len(sel)])
	p.shared = OverlapShared // then queued by chainRouter
	if len(p.miss) > 0 {
		// canChain keeps at least twice the experts per token in every cache, so a victim exists
		panic(fmt.Sprintf("qwen4: GPU chain: %d experts of %s found no cache slot", len(p.miss), lw.gateExps.Name))
	}
	// the host adds the experts in sel's order: pass each one's dbuf row with its weight
	var rowOf [8]uint32
	for k := 0; k < p.nGPU; k++ {
		rowOf[p.order[k]] = uint32(k)
	}
	var rows uint32
	for i := range sel {
		rows |= rowOf[i] << (4 * i)
	}
	args := []any{ch.res.Ptr, g.dbuf.Ptr, g.injPtr(), uint32(n), uint32(c.HC), rows, sg}
	for i := 0; i < 8; i++ {
		var wi float32
		if i < len(sel) {
			wi = wts[i]
		}
		args = append(args, wi)
	}
	g.Dev.Label = "chain-ffn"
	err := g.Dev.Run(func() error {
		err := g.queueMoELocked(lw, ge, sel, &p, g.hc.mix.Ptr)
		if err == nil {
			err = ch.ffn.LaunchLocked([3]uint32{uint32((n + 255) / 256), 1, 1}, [3]uint32{256, 1, 1}, 0, args...)
		}
		return err
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU chain MoE %s: %v", lw.gateExps.Name, err))
	}
}

func (g *GPUBackend) chainHead(w *weights, logits, res []float32) {
	ch, c := g.chain, g.model.Config
	g.mu.Lock()
	defer g.mu.Unlock()
	o := w.output
	gm := g.mats[o]
	g.Dev.Label = "chain-head"
	err := g.Dev.Run(func() error {
		err := g.normLocked(w.hcHeadNorm)
		if err == nil {
			err = g.queueHCLocked(ch.xn.Ptr, w.hcHeadDown, w.hcHeadUp, c.HCLowRank, 1/float32(c.HC), c.NEmbd)
		}
		if err == nil {
			err = g.mvLocked(gm, o, g.hc.mix.Ptr, g.ybuf.Ptr)
		}
		if err == nil {
			err = cuda.CopyDtoHLocked(g.yh, 0, g.ybuf, 0, 4*o.Rows)
		}
		if err == nil {
			err = cuda.CopyDtoHLocked(ch.resH, 0, ch.res, 0, 4*len(res))
		}
		if err == nil {
			err = cuda.SyncLocked()
		}
		return err
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU chain head: %v", err))
	}
	copy(logits[:o.Rows], g.yh.F32())
	copy(res, ch.resH.F32())
}

// chainTrace, when set (tests only), sees the residual streams after each layer of forwardChain
// (downloaded for it, so it slows the pass down).
var chainTrace func(il int, res []float32)

// forwardChain is Forward with the residual streams kept on the device (see ChainDecode).
// Full-attention layers and the PLE layer still run their attention half through the host.
func (m *Model) forwardChain(s *State, token int, cb chainBackend) []float32 {
	c := m.Config
	w := m.w
	sc := s.scratch
	n := c.NEmbd

	s.tokens = append(s.tokens, token)
	quant.DequantRow(w.tokEmbd.Type, w.tokEmbd.Row(token), sc.embRow)
	for h := 0; h < c.HC; h++ {
		copy(sc.res[h*n:(h+1)*n], sc.embRow)
	}
	if c.PLELayer >= 0 {
		sc.pleWG.Add(1)
		go func() {
			defer sc.pleWG.Done()
			m.pleGather(s)
		}()
	}
	cb.chainSetRes(sc.res)

	tm := Timing
	var last time.Time
	if tm != nil {
		last = time.Now()
		tm.Tokens++
	}
	for il := 0; il < c.NLayer; il++ {
		lw := &w.layers[il]
		if il == c.PLELayer {
			cb.chainGetRes(sc.res)
			m.ple(s, lw)
			cb.chainSetRes(sc.res)
		}
		if !c.Recurrent[il] {
			cb.chainAttnQKV(lw, sc.q, sc.k, sc.v)
			cb.chainAttnOut(lw, m.fullAttnCore(s, il, lw))
			if tm != nil {
				tick(&tm.Attn, &last)
			}
		} else {
			cb.chainAttnLinear(s, il, lw)
			if tm != nil {
				tick(&tm.LinAttn, &last)
			}
		}

		cb.chainRouter(lw, sc.router, sc.cur)
		softmaxInPlace(sc.router)
		sel := topK(sc.router, c.NExpertUsed)
		var wsum float32
		for _, e := range sel {
			wsum += sc.router[e]
		}
		wts := sc.wts[:len(sel)]
		for i, e := range sel {
			wts[i] = sc.router[e] / wsum
		}
		cb.chainMoE(lw, sel, wts, sigmoid(dot(lw.gateInpShexp, sc.cur)))
		if chainTrace != nil {
			cb.chainGetRes(sc.res)
			chainTrace(il, sc.res)
		}
		if tm != nil {
			tick(&tm.FFN, &last)
		}
	}

	if s.h == nil {
		s.h = make([]float32, len(sc.res))
	}
	if sc.logits == nil {
		sc.logits = make([]float32, w.output.Rows)
	}
	cb.chainHead(w, sc.logits, s.h)
	copy(sc.res, s.h)
	if tm != nil {
		tick(&tm.Head, &last)
	}
	s.Pos++
	return sc.logits
}
