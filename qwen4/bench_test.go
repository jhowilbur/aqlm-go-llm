package qwen4

import (
	"os"
	"sort"

	"aqlm-inference/cuda"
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
	var runs0 int64
	if g, ok := m.Backend.(*GPUBackend); ok {
		runs0 = g.Dev.Runs
		l0 := cuda.Launches
		g.Dev.Profile = os.Getenv("QWEN4_PROF") != ""
		if g.Dev.Profile {
			c := m.Config
			lw := &m.w.layers[0]
			t.Logf("dims: embd %d, hc %d x lowrank %d, vocab %d, nff_exp %d, hc down %dx%d up %dx%d, head %v",
				c.NEmbd, c.HC, c.HCLowRank, c.NVocab, c.NFFExp, lw.hcAttnDownInject.Rows, lw.hcAttnDownInject.Cols,
				lw.hcAttnUp.Rows, lw.hcAttnUp.Cols, m.w.output.Type)
		}
		g.Dev.GPUTime, g.Dev.GPUBy, g.Dev.CallsBy = 0, nil, nil
		g.Dev.KernelProf = os.Getenv("QWEN4_PROF") == "kernels"
		g.Dev.KernelBy, g.Dev.KernelN = nil, nil
		defer func() {
			if g.Dev.KernelProf {
				type kt struct {
					k  string
					ms float64
				}
				var ks []kt
				var tot float64
				for k, v := range g.Dev.KernelBy {
					ks = append(ks, kt{k, v})
					tot += v
				}
				sort.Slice(ks, func(i, j int) bool { return ks[i].ms > ks[j].ms })
				t.Logf("kernels: %.2f ms per token in all", tot/float64(n))
				for i, e := range ks {
					if i == 30 {
						break
					}
					c := g.Dev.KernelN[e.k]
					t.Logf("  %-26s %6.3f ms per token, %5.1f per token, %6.1f µs each", e.k, e.ms/float64(n), float64(c)/float64(n), 1000*e.ms/float64(c))
				}
				g.Dev.KernelProf = false
			}
			t.Logf("device calls per token: %.1f, kernel launches per token: %.1f, GPU busy %.2f ms per token",
				float64(g.Dev.Runs-runs0)/float64(n), float64(cuda.Launches-l0)/float64(n), g.Dev.GPUTime/float64(n))
			for k, v := range g.Dev.GPUBy {
				t.Logf("  GPU %-9s %6.2f ms per token in %5.1f calls", k, v/float64(n), float64(g.Dev.CallsBy[k])/float64(n))
			}
			g.Dev.Profile = false
		}()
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
	if os.Getenv("QWEN4_Q8") == "0" {
		ExpertsQ8 = false
	}
	if os.Getenv("QWEN4_CHAIN") == "0" {
		ChainDecode = false
		t.Cleanup(func() { ChainDecode = true })
	}
	if os.Getenv("QWEN4_OVERLAP") == "0" {
		OverlapShared = false
		t.Cleanup(func() { OverlapShared = true })
	}
	if os.Getenv("QWEN4_FUSE") == "0" {
		FuseHCAct = false
		t.Cleanup(func() { FuseHCAct = true })
	}
	if os.Getenv("QWEN4_NATIVE") == "0" {
		NativeKQuant = false
		t.Cleanup(func() { NativeKQuant = true })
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
	t.Logf("chained decode: %v", g.chain != nil && ChainDecode)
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
