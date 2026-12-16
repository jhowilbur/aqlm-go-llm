package qwen4

import (
	"os"
	"testing"
	"time"
)

func TestHCMixParts(t *testing.T) {
	if os.Getenv("QWEN4_SPEED") == "" {
		t.Skip("set QWEN4_SPEED=1")
	}
	m, err := Load(modelPath(t))
	if err != nil {
		t.Fatal(err)
	}
	maybeGPU(t, m)
	c := m.Config
	s := m.NewState()
	m.Forward(s, 760)
	sc := s.scratch
	lw := &m.w.layers[5]
	hcDim := c.HC * c.NEmbd
	const N = 200
	var tn, td, tu, tg time.Duration
	for i := 0; i < N; i++ {
		t0 := time.Now()
		groupedRMSNorm(sc.res, lw.hcAttnNorm, sc.xn[:hcDim], c.NEmbd, c.Eps)
		t1 := time.Now()
		m.Backend.MatVec(lw.hcAttnDownInject, sc.xn[:hcDim], sc.loInj)
		t2 := time.Now()
		m.Backend.MatVec(lw.hcAttnUp, sc.loInj[:c.HCLowRank], sc.gate)
		t3 := time.Now()
		gatedMean(sc.xn[:hcDim], sc.gate, sc.cur, c.NEmbd, c.HC)
		t4 := time.Now()
		tn += t1.Sub(t0)
		td += t2.Sub(t1)
		tu += t3.Sub(t2)
		tg += t4.Sub(t3)
	}
	t.Logf("per call: norm %v, down %v (%s %dx%d), up %v (%s %dx%d), gatedMean %v", tn/N, td/N,
		lw.hcAttnDownInject.Type, lw.hcAttnDownInject.Rows, lw.hcAttnDownInject.Cols, tu/N,
		lw.hcAttnUp.Type, lw.hcAttnUp.Rows, lw.hcAttnUp.Cols, tg/N)
}
