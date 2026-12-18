package qwen4

import (
	"fmt"

	"aqlm-inference/cuda"
)

// hcBackend is implemented by backends that can run the hyper-connection mixer after its norm
// on their own device.
type hcBackend interface {
	// HCMix computes lo = down·xn * inv, silu on lo[:lowRank], gate = up·lo[:lowRank], and
	// mixed[i] = mean_h xn[h*n+i]*sigmoid(gate[h*n+i]); it copies lo[lowRank:] into inj.
	// It returns false, doing nothing, when it cannot.
	HCMix(xn []float32, down, up *Mat, lowRank int, inv float32, mixed, inj []float32) bool
}

type gpuHC struct {
	act, gmean    *cuda.Function
	lo, gate, mix *cuda.Buffer
}

func (g *GPUBackend) enableHC(m *Model) error {
	mod, err := g.Dev.LoadPTX(cuda.HCPTX)
	if err != nil {
		return err
	}
	h := &gpuHC{}
	if h.act, err = mod.Function("hc_act"); err != nil {
		return err
	}
	if h.gmean, err = mod.Function("hc_gmean"); err != nil {
		return err
	}
	c := m.Config
	if h.lo, err = g.Dev.Alloc(4 * (c.HCLowRank + c.HC)); err != nil {
		return err
	}
	if h.gate, err = g.Dev.Alloc(4 * c.HC * c.NEmbd); err != nil {
		return err
	}
	if h.mix, err = g.Dev.Alloc(4 * c.NEmbd); err != nil {
		return err
	}
	g.hc = h
	return nil
}

// HCMix implements hcBackend with one host round trip.
func (g *GPUBackend) HCMix(xn []float32, down, up *Mat, lowRank int, inv float32, mixed, inj []float32) bool {
	if !g.canHC(down, up) {
		return false
	}
	h := g.hc
	n := len(mixed)
	nInj := down.Rows - lowRank
	g.mu.Lock()
	defer g.mu.Unlock()
	copy(g.xh.F32(), xn[:down.Cols])
	g.Dev.Label = "hc"
	err := g.Dev.Run(func() error {
		err := cuda.CopyHtoDLocked(g.xbuf, 0, g.xh, 0, 4*down.Cols)
		if err == nil {
			err = g.queueHCLocked(g.xbuf.Ptr, down, up, lowRank, inv, n)
		}
		if err == nil {
			err = cuda.CopyDtoHLocked(g.yh, 0, h.mix, 0, 4*n)
		}
		if err == nil && nInj > 0 {
			err = cuda.CopyDtoHLocked(g.yh, 4*n, h.lo, 4*lowRank, 4*nInj)
		}
		if err == nil {
			err = cuda.SyncLocked()
		}
		return err
	})
	if err != nil {
		panic(fmt.Sprintf("qwen4: GPU hc mix %s: %v", down.Name, err))
	}
	y := g.yh.F32()
	copy(mixed, y[:n])
	copy(inj, y[n:n+nInj])
	return true
}

func (g *GPUBackend) canHC(down, up *Mat) bool {
	gd, gu := g.mats[down], g.mats[up]
	return g.hc != nil && gd.quantized() && gu.quantized()
}

// FuseHCAct runs the mixer's down projection and its activation as one kernel.
var FuseHCAct = true

// queueHCLocked queues, inside Dev.Run, the mixer on the normalized streams at xnp (on the device):
// the mixed input lands in hc.mix (n floats) and the injection logits in hc.lo[lowRank:].
func (g *GPUBackend) queueHCLocked(xnp uintptr, down, up *Mat, lowRank int, inv float32, n int) error {
	h := g.hc
	gd, gu := g.mats[down], g.mats[up]
	hc := up.Rows / n
	blk := [3]uint32{256, 1, 1}
	var err error
	q8 := func(gm *gpuMat, mt *Mat, xp, yp uintptr) {
		if err == nil {
			err = g.mvLocked(gm, mt, xp, yp)
		}
	}
	if gd.q != nil && FuseHCAct {
		// the down projection and hc_act in one kernel (same bits)
		err = g.fnAct.LaunchLocked([3]uint32{uint32((down.Rows + 7) / 8), 1, 1}, blk, 0,
			gd.q.Ptr, gd.s.Ptr, xnp, h.lo.Ptr, down.Rows, down.Cols, uint32(lowRank), inv)
	} else {
		q8(gd, down, xnp, h.lo.Ptr)
		if err == nil {
			err = h.act.LaunchLocked([3]uint32{uint32((down.Rows + 255) / 256), 1, 1}, blk, 0, h.lo.Ptr, uint32(down.Rows), uint32(lowRank), inv)
		}
	}
	q8(gu, up, h.lo.Ptr, h.gate.Ptr)
	if err == nil {
		err = h.gmean.LaunchLocked([3]uint32{uint32((n + 255) / 256), 1, 1}, blk, 0, xnp, h.gate.Ptr, h.mix.Ptr, uint32(n), uint32(hc))
	}
	return err
}
