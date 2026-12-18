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
	m := testModel(t, modelPath(t))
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
	if v, err := strconv.Atoi(os.Getenv("QWEN4_ATTN_MIN")); err == nil {
		AttnGPUMin = v
	}
	if v := os.Getenv("QWEN4_SLOTS"); v != "" {
		MaxExpertSlots, _ = strconv.Atoi(v)
	}
	if v, err := strconv.Atoi(os.Getenv("QWEN4_PF")); err == nil {
		PrefetchK = v
		t.Cleanup(func() { PrefetchK = 0 })
	}
	if os.Getenv("QWEN4_Q8") == "0" {
		ExpertsQ8 = false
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
	logGPUStats(t, g)
}

func logGPUStats(t *testing.T, g *GPUBackend) {
	t.Cleanup(func() {
		t.Logf("expert swaps: %d, hits %d, misses %d (totals for the test binary); %d slots per layer after %d shrinks",
			g.Swaps, g.Hits, g.Misses, g.ExpertSlots, g.Shrinks)
	})
}

// shared holds the model the tests load: a GPU backend keeps its device memory until the process
// ends, so the tests of one binary share one model, backend and MTP block.
var shared struct {
	path, mtpPath string
	m             *Model
	x             *MTP
}

// testModel loads the model at path once per test binary, on the GPU when QWEN4_GPU is set.
func testModel(t *testing.T, path string) *Model {
	if shared.m != nil && shared.path == path {
		if g, ok := shared.m.Backend.(*GPUBackend); ok {
			logGPUStats(t, g)
		}
		return shared.m
	}
	if os.Getenv("QWEN4_PREFAULT") == "0" {
		PrefaultExperts = false
	}
	start := time.Now()
	m, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	if m.prefaulted != nil {
		<-m.prefaulted
		t.Logf("experts prefaulted %v after load", time.Since(start).Round(time.Millisecond))
	}
	maybeGPU(t, m)
	shared.m, shared.path, shared.x = m, path, nil
	return m
}

// testMTP loads the MTP block once per test binary (QWEN4_MTP_SLOTS and QWEN4_DRAFT_VOCAB apply
// to that first load) and puts it on the GPU with the model.
func testMTP(t *testing.T, m *Model, path string) *MTP {
	if shared.x != nil && shared.mtpPath == path && shared.m == m {
		return shared.x
	}
	x, err := m.LoadMTP(path)
	if err != nil {
		t.Fatal(err)
	}
	if v, err := strconv.Atoi(os.Getenv("QWEN4_MTP_SLOTS")); err == nil {
		MTPExpertSlots = v
	}
	if v, err := strconv.Atoi(os.Getenv("QWEN4_DRAFT_VOCAB")); err == nil {
		DraftVocab = v
	}
	if g, ok := m.Backend.(*GPUBackend); ok {
		if err := g.UploadMTP(x); err != nil {
			t.Fatal(err)
		}
	}
	shared.x, shared.mtpPath = x, path
	return x
}
