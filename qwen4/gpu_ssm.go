package qwen4

import (
	"fmt"
	"math"
	"runtime"
	"time"

	"aqlm-inference/cuda"
)

// ssmBackend is implemented by backends that can run a whole Gated DeltaNet layer on their
// own device, keeping its recurrent and conv state there.
type ssmBackend interface {
	// LinearAttn computes the layer's output into out and returns true, or returns false,
	// doing nothing, when it cannot run this layer.
	LinearAttn(s *State, il int, lw *layerWeights, x, out []float32) bool
}

// gpuSSMWeights are a linear-attention layer's small float tensors on the device.
type gpuSSMWeights struct {
	conv, dt, a, norm *cuda.Buffer
}

// gpuSSMState is one sequence's linear-attention state on the device, per layer.
type gpuSSMState struct {
	st, hist []*cuda.Buffer
	snapSt   [][]*cuda.Buffer // [slot][layer] saved copies (see SaveSSM)
	snapHist [][]*cuda.Buffer
}

// gpuSSM holds the kernels and scratch buffers shared by all linear-attention layers.
type gpuSSM struct {
	conv, delta *cuda.Function
	w           map[*layerWeights]*gpuSSMWeights
	qkvz, ba    *cuda.Buffer
	co, o       *cuda.Buffer
}

// enableSSM uploads the per-layer linear-attention tensors of the layers whose three matrices
// are on the device.
func (g *GPUBackend) enableSSM(m *Model) error {
	c := m.Config
	if c.SSMState != cuda.SSMHead {
		return nil
	}
	mod, err := g.Dev.LoadPTX(cuda.SSMPTX)
	if err != nil {
		return err
	}
	s := &gpuSSM{w: map[*layerWeights]*gpuSSMWeights{}}
	if s.conv, err = mod.Function("ssm_conv"); err != nil {
		return err
	}
	if s.delta, err = mod.Function("ssm_delta"); err != nil {
		return err
	}
	up := func(v []float32) *cuda.Buffer {
		if err != nil {
			return nil
		}
		var b *cuda.Buffer
		if b, err = g.Dev.Alloc(4 * len(v)); err == nil {
			err = cuda.Upload(g.Dev, b, 0, v)
		}
		return b
	}
	for il := range m.w.layers {
		lw := &m.w.layers[il]
		if !c.Recurrent[il] || g.mats[lw.wqkvz] == nil || g.mats[lw.wBetaAlph] == nil || g.mats[lw.ssmOut] == nil {
			continue
		}
		s.w[lw] = &gpuSSMWeights{conv: up(lw.ssmConv), dt: up(lw.ssmDt), a: up(lw.ssmA), norm: up(lw.ssmNorm)}
	}
	if len(s.w) == 0 {
		return err
	}
	valDim := c.SSMState * c.SSMDtRank
	convCh := 2*c.SSMState*c.SSMGroups + valDim
	s.qkvz = up(make([]float32, convCh+valDim))
	s.ba = up(make([]float32, 2*c.SSMDtRank))
	s.co = up(make([]float32, convCh))
	s.o = up(make([]float32, valDim))
	if err != nil {
		return err
	}
	g.ssm = s
	return nil
}

// ssmState returns the device copy of s's linear-attention state, creating it from the host
// state the first time. From then on the device copy is the live one.
func (g *GPUBackend) ssmState(m *Model, s *State) (*gpuSSMState, error) {
	if s.gpuSSM != nil {
		return s.gpuSSM, nil
	}
	c := m.Config
	ds := &gpuSSMState{st: make([]*cuda.Buffer, c.NLayer), hist: make([]*cuda.Buffer, c.NLayer)}
	var err error
	for il := range m.w.layers {
		if g.ssm.w[&m.w.layers[il]] == nil {
			continue
		}
		for _, p := range []struct {
			dst **cuda.Buffer
			src []float32
		}{{&ds.st[il], s.ssm[il]}, {&ds.hist[il], s.conv[il]}} {
			if err == nil {
				if *p.dst, err = g.alloc(4 * len(p.src)); err == nil {
					err = cuda.Upload(g.Dev, *p.dst, 0, p.src)
				}
			}
		}
	}
	if err != nil {
		freeSSMState(g.Dev, ds)
		return nil, err
	}
	// the State holds its device state, which is freed when the State is collected
	s.gpuSSM = ds
	dev := g.Dev
	runtime.AddCleanup(s, func(ds *gpuSSMState) { freeSSMState(dev, ds) }, ds)
	return ds, nil
}

// alloc allocates device memory; when the device is full it first lets the garbage collector
// free the device state of States no longer in use, then shrinks the expert caches.
func (g *GPUBackend) alloc(n int) (*cuda.Buffer, error) {
	b, err := g.Dev.Alloc(n)
	if err == nil {
		return b, nil
	}
	runtime.GC()
	time.Sleep(50 * time.Millisecond) // cleanups run in their own goroutine
	if b, err = g.Dev.Alloc(n); err == nil || !g.makeRoom(int64(n)) {
		return b, err
	}
	return g.Dev.Alloc(n)
}

func freeSSMState(dev *cuda.Device, ds *gpuSSMState) {
	all := append([][]*cuda.Buffer{ds.st, ds.hist}, ds.snapSt...)
	all = append(all, ds.snapHist...)
	for _, l := range all {
		for _, b := range l {
			if b != nil {
				dev.Free(b)
			}
		}
	}
}

// LinearAttn implements ssmBackend: projections, conv, delta-rule update, gated norm and the
// output projection all run on the device, with one host round trip.
func (g *GPUBackend) LinearAttn(s *State, il int, lw *layerWeights, x, out []float32) bool {
	if g.ssm == nil || g.model == nil || g.ssm.w[lw] == nil {
		return false
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	ds, err := g.ssmState(g.model, s)
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU ssm state: %v", err))
	}
	copy(g.xh.F32(), x[:lw.wqkvz.Cols])
	g.Dev.Label = "ssm"
	err = g.Dev.Run(func() error {
		err := cuda.CopyHtoDLocked(g.xbuf, 0, g.xh, 0, 4*lw.wqkvz.Cols)
		if err == nil {
			err = g.queueSSMLocked(ds, il, lw, g.xbuf.Ptr, g.ybuf.Ptr)
		}
		if err == nil {
			err = cuda.CopyDtoHLocked(g.yh, 0, g.ybuf, 0, 4*lw.ssmOut.Rows)
		}
		if err == nil {
			err = cuda.SyncLocked()
		}
		return err
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU linear attention layer %d: %v", il, err))
	}
	copy(out[:lw.ssmOut.Rows], g.yh.F32())
	return true
}

// queueSSMLocked queues, inside Dev.Run, linear-attention layer il on the input at xp, writing
// its output at yp (both on the device). ds is the sequence's device state (from ssmState).
func (g *GPUBackend) queueSSMLocked(ds *gpuSSMState, il int, lw *layerWeights, xp, yp uintptr) error {
	c := g.model.Config
	sw := g.ssm.w[lw]
	S, nK, nV := c.SSMState, c.SSMGroups, c.SSMDtRank
	valDim := S * nV
	convCh := 2*S*nK + valDim
	blk := [3]uint32{256, 1, 1}
	var err error
	q8 := func(mt *Mat, xp, yp uintptr) {
		if err == nil {
			gm := g.mats[mt]
			err = g.fn.LaunchLocked([3]uint32{uint32((mt.Rows + 7) / 8), 1, 1}, blk, 0, gm.q.Ptr, gm.s.Ptr, xp, yp, mt.Rows, mt.Cols)
		}
	}
	ss := g.ssm
	q8(lw.wqkvz, xp, ss.qkvz.Ptr)
	q8(lw.wBetaAlph, xp, ss.ba.Ptr)
	if err == nil {
		err = ss.conv.LaunchLocked([3]uint32{uint32((convCh + 255) / 256), 1, 1}, blk, 0,
			ss.qkvz.Ptr, ds.hist[il].Ptr, sw.conv.Ptr, ss.co.Ptr, uint32(convCh))
	}
	if err == nil {
		err = ss.delta.LaunchLocked([3]uint32{uint32(nV), 1, 1}, [3]uint32{512, 1, 1}, 0,
			ss.co.Ptr, ss.qkvz.Ptr+uintptr(4*convCh), ss.ba.Ptr, ds.st[il].Ptr, sw.dt.Ptr, sw.a.Ptr, sw.norm.Ptr, ss.o.Ptr,
			uint32(nK), uint32(nV), c.Eps, float32(1/math.Sqrt(float64(S))))
	}
	q8(lw.ssmOut, ss.o.Ptr, yp)
	return err
}

// OwnsSSM implements ssmSnapBackend.
func (g *GPUBackend) OwnsSSM(s *State, il int) bool {
	return g.ssm != nil && g.model != nil && g.ssm.w[&g.model.w.layers[il]] != nil
}

// SaveSSM implements ssmSnapBackend: copies s's device state into slot (allocated on first use).
func (g *GPUBackend) SaveSSM(s *State, slot int) { g.snapSSM(s, slot, true) }

// LoadSSM implements ssmSnapBackend: copies slot back into s's device state.
func (g *GPUBackend) LoadSSM(s *State, slot int) { g.snapSSM(s, slot, false) }

func (g *GPUBackend) snapSSM(s *State, slot int, save bool) {
	if g.ssm == nil || g.model == nil {
		return
	}
	g.mu.Lock()
	defer g.mu.Unlock()
	ds, err := g.ssmState(g.model, s)
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU ssm state: %v", err))
	}
	for len(ds.snapSt) <= slot {
		ds.snapSt = append(ds.snapSt, make([]*cuda.Buffer, len(ds.st)))
		ds.snapHist = append(ds.snapHist, make([]*cuda.Buffer, len(ds.hist)))
	}
	for il := range ds.st {
		if ds.st[il] == nil {
			continue
		}
		for _, p := range [2]struct{ live, snap **cuda.Buffer }{{&ds.st[il], &ds.snapSt[slot][il]}, {&ds.hist[il], &ds.snapHist[slot][il]}} {
			if *p.snap == nil {
				if *p.snap, err = g.alloc((*p.live).Size); err != nil {
					panic(fmt.Sprintf("qwen4: GPU ssm snapshot: %v", err))
				}
			}
		}
	}
	err = g.Dev.Run(func() error {
		for il := range ds.st {
			if ds.st[il] == nil {
				continue
			}
			pairs := [2][2]*cuda.Buffer{{ds.st[il], ds.snapSt[slot][il]}, {ds.hist[il], ds.snapHist[slot][il]}}
			for _, pr := range pairs {
				dst, src := pr[1], pr[0]
				if !save {
					dst, src = pr[0], pr[1]
				}
				if err := cuda.CopyDtoDLocked(dst, 0, src, 0, src.Size); err != nil {
					return err
				}
			}
		}
		return nil
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU ssm snapshot: %v", err))
	}
}
