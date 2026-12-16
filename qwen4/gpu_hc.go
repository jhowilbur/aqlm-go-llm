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
	h := g.hc
	gd, gu := g.mats[down], g.mats[up]
	if h == nil || gd == nil || gu == nil || gd.q == nil || gu.q == nil {
		return false
	}
	n := len(mixed)
	hc := up.Rows / n
	nInj := down.Rows - lowRank
	g.mu.Lock()
	defer g.mu.Unlock()
	copy(g.xh.F32(), xn[:down.Cols])
	blk := [3]uint32{256, 1, 1}
	err := g.Dev.Run(func() error {
		err := cuda.CopyHtoDLocked(g.xbuf, 0, g.xh, 0, 4*down.Cols)
		q8 := func(gm *gpuMat, mt *Mat, xp, yp uintptr) {
			if err == nil {
				err = g.fn.LaunchLocked([3]uint32{uint32((mt.Rows + 7) / 8), 1, 1}, blk, 0, gm.q.Ptr, gm.s.Ptr, xp, yp, mt.Rows, mt.Cols)
			}
		}
		q8(gd, down, g.xbuf.Ptr, h.lo.Ptr)
		if err == nil {
			err = h.act.LaunchLocked([3]uint32{uint32((down.Rows + 255) / 256), 1, 1}, blk, 0, h.lo.Ptr, uint32(down.Rows), uint32(lowRank), inv)
		}
		q8(gu, up, h.lo.Ptr, h.gate.Ptr)
		if err == nil {
			err = h.gmean.LaunchLocked([3]uint32{uint32((n + 255) / 256), 1, 1}, blk, 0, g.xbuf.Ptr, h.gate.Ptr, h.mix.Ptr, uint32(n), uint32(hc))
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
