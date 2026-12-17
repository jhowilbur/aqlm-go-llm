package qwen4

import (
	"os"
	"strconv"
	"testing"
	"time"

	"aqlm-inference/bpe"
)

func testTokenizer(t *testing.T, m *Model) *bpe.Tokenizer {
	f := m.File
	pre, _ := f.String("tokenizer.ggml.pre")
	tk, err := bpe.New(f.Strings("tokenizer.ggml.tokens"), f.Int32s("tokenizer.ggml.token_type"), f.Strings("tokenizer.ggml.merges"), pre)
	if err != nil {
		t.Fatal(err)
	}
	return tk
}

var mtpPrompts = []string{
	"Explain why the sky is blue, in a short paragraph.",
	"Write a Python function that checks whether a number is prime.",
	"List five tips for sleeping better.",
}

// TestMTPAcceptance decodes greedily with the trunk and, at every step, drafts two tokens with the
// MTP block, then reports how often the drafts match the trunk's next tokens (QWEN4_MTP=path).
func TestMTPAcceptance(t *testing.T) {
	mtpPath := os.Getenv("QWEN4_MTP")
	if mtpPath == "" {
		t.Skip("set QWEN4_MTP to the MTP GGUF")
	}
	m, err := Load(modelPath(t))
	if err != nil {
		t.Fatal(err)
	}
	maybeGPU(t, m)
	x, err := m.LoadMTP(mtpPath)
	if err != nil {
		t.Fatal(err)
	}
	if g, ok := m.Backend.(*GPUBackend); ok {
		if err := g.UploadMTP(x); err != nil {
			t.Fatal(err)
		}
	}
	tk := testTokenizer(t, m)
	n := 64
	if v, err := strconv.Atoi(os.Getenv("QWEN4_N")); err == nil {
		n = v
	}
	kvDim := m.Config.NHeadKV * m.Config.HeadDim
	var steps, ok1, ok2 int
	var mtpTime time.Duration
	for _, p := range mtpPrompts {
		ids := tk.Encode(bpe.ChatPrompt([]bpe.Message{{Role: "user", Content: p}}, true, false), true)
		s := m.NewState()
		ms := m.NewMTPState()
		var logits []float32
		var prevH []float32
		for i, id := range ids {
			logits = m.Forward(s, id)
			if i > 0 {
				m.MTPStep(x, ms, prevH, id, i, false) // catch-up: (h of i-1, token i)
			}
			prevH = append(prevH[:0], s.H()...)
		}
		var out []int
		var drafts [][2]int
		for step := 0; step < n; step++ {
			next := argmax(logits)
			out = append(out, next)
			pos := s.Pos
			// draft: (h of pos-1, next) at pos -> d1; (h', d1) at pos+1 -> d2
			start := time.Now()
			d1 := argmax(m.MTPStep(x, ms, s.H(), next, pos, true))
			d2 := argmax(m.MTPStep(x, ms, ms.H(), d1, pos+1, true))
			ms.Truncate(pos+1, kvDim) // keep only the entry made from true inputs
			mtpTime += time.Since(start)
			drafts = append(drafts, [2]int{d1, d2})
			logits = m.Forward(s, next)
		}
		for i := 0; i+2 < len(out); i++ {
			steps++
			if drafts[i][0] == out[i+1] {
				ok1++
				if drafts[i][1] == out[i+2] {
					ok2++
				}
			}
		}
		t.Logf("%q -> %q", p, tk.Decode(out))
	}
	a1, a2 := float64(ok1)/float64(steps), float64(ok2)/float64(steps)
	t.Logf("draft 1 accepted %.1f%%, drafts 1+2 accepted %.1f%% of %d steps: %.2f tokens per verify with 2 drafts; MTP %.1f ms per draft",
		100*a1, 100*a2, steps, 1+a1+a2, float64(mtpTime.Milliseconds())/float64(2*steps))
}

// TestSpeculative checks that MTP speculative decoding gives exactly the trunk's greedy output and
// compares their speed (QWEN4_MTP=path, QWEN4_DRAFTS=1..3).
func TestSpeculative(t *testing.T) {
	mtpPath := os.Getenv("QWEN4_MTP")
	if mtpPath == "" {
		t.Skip("set QWEN4_MTP to the MTP GGUF")
	}
	m, err := Load(modelPath(t))
	if err != nil {
		t.Fatal(err)
	}
	maybeGPU(t, m)
	x, err := m.LoadMTP(mtpPath)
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
	tk := testTokenizer(t, m)
	n := 96
	if v, err := strconv.Atoi(os.Getenv("QWEN4_N")); err == nil {
		n = v
	}
	drafts := 2
	if v, err := strconv.Atoi(os.Getenv("QWEN4_DRAFTS")); err == nil {
		drafts = v
	}
	if os.Getenv("QWEN4_BATCH") == "0" {
		BatchVerify = false
		defer func() { BatchVerify = true }()
	}
	// each new State costs device memory for its linear-attention state: run with fewer QWEN4_SLOTS
	plain := func(ids []int) ([]int, time.Duration) {
		s := m.NewState()
		var lg []float32
		for _, id := range ids {
			lg = m.Forward(s, id)
		}
		start := time.Now()
		var out []int
		for len(out) < n {
			tok := argmax(lg)
			out = append(out, tok)
			lg = m.Forward(s, tok)
		}
		return out, time.Since(start)
	}
	var tm *Timers
	if os.Getenv("QWEN4_TIMING") != "" {
		tm = &Timers{}
	}
	spec := func(ids []int) ([]int, time.Duration, *Speculator) {
		sp := &Speculator{M: m, X: x, S: m.NewState(), MS: m.NewMTPState(), Drafts: drafts}
		sp.Prefill(ids)
		Timing = tm
		defer func() { Timing = nil }()
		start := time.Now()
		var out []int
		for len(out) < n {
			sp.Next(func(tok int) bool {
				out = append(out, tok)
				return len(out) < n
			})
		}
		return out, time.Since(start), sp
	}
	var tDraft, tVerify, tCatch time.Duration
	warm := tk.Encode(bpe.ChatPrompt([]bpe.Message{{Role: "user", Content: "Say hello."}}, true, false), true)
	plain(warm)
	var tPlain, tSpec time.Duration
	var nTok, steps, gen int
	for _, p := range mtpPrompts {
		ids := tk.Encode(bpe.ChatPrompt([]bpe.Message{{Role: "user", Content: p}}, true, false), true)
		a, ta := plain(ids)
		b, tb, sp := spec(ids)
		for i := range a {
			if a[i] != b[i] {
				t.Fatalf("%q: token %d differs: greedy %d %q, speculative %d %q\ngreedy: %q\nspec:   %q",
					p, i, a[i], tk.Decode(a[i:i+1]), b[i], tk.Decode(b[i:i+1]), tk.Decode(a), tk.Decode(b))
			}
		}
		tPlain += ta
		tSpec += tb
		nTok += n
		steps += sp.Steps
		gen += sp.Gen
		tDraft += sp.TDraft
		tVerify += sp.TVerify
		tCatch += sp.TCatch
		t.Logf("%q: greedy %.1f tok/s, speculative %.1f tok/s, %.2f tokens per verification",
			p, float64(n)/ta.Seconds(), float64(n)/tb.Seconds(), float64(sp.Gen)/float64(sp.Steps))
	}
	t.Logf("all: greedy %.1f tok/s, speculative (%d drafts) %.1f tok/s, %.2f tokens per verification, outputs identical",
		float64(nTok)/tPlain.Seconds(), drafts, float64(nTok)/tSpec.Seconds(), float64(gen)/float64(steps))
	ms := func(d time.Duration) float64 { return float64(d.Microseconds()) / 1000 / float64(steps) }
	t.Logf("per verification: draft %.1f ms, verify %.1f ms, catch-up %.1f ms", ms(tDraft), ms(tVerify), ms(tCatch))
	if tm != nil {
		t.Logf("trunk stages per token during speculation (MTP steps included): %v", tm)
	}
}
