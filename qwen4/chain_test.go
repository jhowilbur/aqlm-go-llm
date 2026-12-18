package qwen4

import (
	"encoding/json"
	"math"
	"os"
	"testing"
)

// TestChainMatchesUnchained runs every llama.cpp oracle case, teacher-forced through all its steps,
// with the chained GPU path and with one round trip per block, and checks that the chained path is
// as close to llama.cpp as the unchained one (needs the model and QWEN4_GPU).
func TestChainMatchesUnchained(t *testing.T) {
	if os.Getenv("QWEN4_GPU") == "" {
		t.Skip("set QWEN4_GPU")
	}
	m := testModel(t, modelPath(t))
	g, ok := m.Backend.(*GPUBackend)
	if !ok || g.chain == nil {
		t.Skip("chained decode not available")
	}
	raw, err := os.ReadFile("testdata/oracle.json")
	if err != nil {
		t.Fatal(err)
	}
	var cases []oracleCase
	if err := json.Unmarshal(raw, &cases); err != nil {
		t.Fatal(err)
	}
	defer func() { ChainDecode = true }()
	type score struct {
		steps, agree, ties int
		dlp, maxDlp        float64
	}
	run := func(chain bool) score {
		ChainDecode = chain
		var sc score
		for _, c := range cases {
			s := m.NewState()
			var logits []float32
			for _, id := range c.PromptIDs {
				logits = m.Forward(s, id)
			}
			for _, st := range c.Steps {
				lp := logSoftmax(logits, st.ID)
				got := argmax(logits)
				sc.steps++
				if got == st.ID {
					sc.agree++
				} else if logSoftmax(logits, got)-lp <= 0.25 {
					sc.ties++
				}
				d := math.Abs(lp - float64(st.Logprob))
				sc.dlp += d
				sc.maxDlp = math.Max(sc.maxDlp, d)
				logits = m.Forward(s, st.ID)
			}
		}
		return sc
	}
	for _, chain := range []bool{false, true} {
		sc := run(chain)
		t.Logf("chained %-5v: %d steps, argmax = llama.cpp at %d, near ties %d, other %d; |logprob - llama.cpp| mean %.4f, max %.4f",
			chain, sc.steps, sc.agree, sc.ties, sc.steps-sc.agree-sc.ties, sc.dlp/float64(sc.steps), sc.maxDlp)
		if sc.steps-sc.agree-sc.ties > 0 || sc.maxDlp > 0.5 {
			t.Errorf("chained %v disagrees with llama.cpp", chain)
		}
	}
}

func top2(x []float32) (int, int) {
	a, b := 0, 1
	if x[b] > x[a] {
		a, b = b, a
	}
	for i := 2; i < len(x); i++ {
		if x[i] > x[a] {
			a, b = i, a
		} else if x[i] > x[b] {
			b = i
		}
	}
	return a, b
}

// TestChainLayers checks that the chained pass gives the host path's bits: the residual streams
// after every layer of the first token, then the logits of 40 greedy steps.
func TestChainLayers(t *testing.T) {
	if os.Getenv("QWEN4_GPU") == "" {
		t.Skip("set QWEN4_GPU")
	}
	m := testModel(t, modelPath(t))
	if g, ok := m.Backend.(*GPUBackend); !ok || g.chain == nil {
		t.Skip("chained decode not available")
	}
	c := m.Config
	ref := make([][]float32, c.NLayer)
	Debug = func(name string, il int, v []float32) {
		if name == "l_last" {
			ref[il] = append([]float32(nil), v...)
		}
	}
	m.Forward(m.NewState(), 760)
	Debug = nil
	got := make([][]float32, c.NLayer)
	chainTrace = func(il int, res []float32) { got[il] = append([]float32(nil), res...) }
	m.Forward(m.NewState(), 760)
	chainTrace = nil
	for il := range ref {
		if d := bitDiff(got[il], ref[il]); d > 0 {
			t.Fatalf("layer %d: %d of %d residual values differ from the host path", il, d, len(ref[il]))
		}
	}

	defer func() { ChainDecode = true }()
	run := func(chain bool) [][]float32 {
		ChainDecode = chain
		s := m.NewState()
		tok := 760
		var all [][]float32
		for i := 0; i < 40; i++ {
			lg := m.Forward(s, tok)
			all = append(all, append([]float32(nil), lg...))
			tok = argmax(lg)
		}
		return all
	}
	a, b := run(false), run(true)
	for i := range a {
		if d := bitDiff(a[i], b[i]); d > 0 {
			t.Fatalf("step %d: %d logits differ between the chained and host paths", i, d)
		}
	}
	t.Logf("%d layers and 40 steps: chained pass identical to the host path, bit for bit", c.NLayer)
}

func bitDiff(a, b []float32) int {
	n := 0
	for i := range a {
		if math.Float32bits(a[i]) != math.Float32bits(b[i]) {
			n++
		}
	}
	return n
}
