package qwen4

import (
	"os"
	"strconv"
	"testing"
	"time"
)

// TestDecodeSpeed runs a short greedy decode and reports tokens per second (needs the model).
func TestDecodeSpeed(t *testing.T) {
	if os.Getenv("QWEN4_SPEED") == "" {
		t.Skip("set QWEN4_SPEED=1")
	}
	m, err := Load(modelPath(t))
	if err != nil {
		t.Fatal(err)
	}
	maybeGPU(t, m)
	s := m.NewState()
	tok := 760
	m.Forward(s, tok)
	n := 16
	if v, err := strconv.Atoi(os.Getenv("QWEN4_N")); err == nil {
		n = v
	}
	if os.Getenv("QWEN4_TIMING") != "" {
		Timing = &Timers{}
		defer func() { t.Log(Timing); Timing = nil }()
	}
	start := time.Now()
	lap := start
	for i := 0; i < n; i++ {
		tok = argmax(m.Forward(s, tok))
		if (i+1)%32 == 0 {
			t.Logf("tokens %d-%d: %.2f tok/s", i-30, i+1, 32/time.Since(lap).Seconds())
			lap = time.Now()
		}
	}
	d := time.Since(start)
	t.Logf("%d tokens in %v: %.2f tok/s", n, d, float64(n)/d.Seconds())
}

// maybeGPU moves the dense weights to the GPU when QWEN4_GPU is set (to a MiB budget, or 6000).
func maybeGPU(t *testing.T, m *Model) {
	v := os.Getenv("QWEN4_GPU")
	if v == "" {
		return
	}
	mib, err := strconv.Atoi(v)
	if err != nil {
		mib = 6000
	}
	if v := os.Getenv("QWEN4_SLOTS"); v != "" {
		MaxExpertSlots, _ = strconv.Atoi(v)
	}
	if os.Getenv("QWEN4_UPLOAD") == "0" {
		UploadMisses = false
		t.Cleanup(func() { UploadMisses = true })
	}
	start := time.Now()
	g, err := EnableGPU(m, mib)
	if err != nil {
		t.Fatal(err)
	}
	on, total := g.Coverage(m)
	t.Logf("GPU %s: %d/%d dense matrices, expert cache %d slots x %d layers, %d MiB, set up in %v",
		g.Dev.Name, on, total, g.ExpertSlots, g.ExpertLayers, g.Bytes>>20, time.Since(start).Round(time.Millisecond))
	t.Cleanup(func() { t.Logf("expert swaps: %d, hits %d, misses %d", g.Swaps, g.Hits, g.Misses) })
}
