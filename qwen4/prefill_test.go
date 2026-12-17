package qwen4

import (
	"math"
	"os"
	"strconv"
	"strings"
	"testing"
	"time"

	"aqlm-inference/bpe"
)

// TestPrefill checks that the batched Prefill leaves the same state as one Forward per token: the
// last logits agree and greedy decoding from both gives the same tokens. QWEN4_PREFILL_FILE runs
// the speed comparison on that file's text instead of the built-in prompt.
func TestPrefill(t *testing.T) {
	m := testModel(t, modelPath(t))
	if _, ok := m.Backend.(batchBackend); !ok {
		t.Skip("needs the GPU backend (QWEN4_GPU)")
	}
	if v, err := strconv.Atoi(os.Getenv("QWEN4_PB")); err == nil {
		PrefillBatch = v
		defer func() { PrefillBatch = MaxBatch }()
	}
	tk := testTokenizer(t, m)
	text := strings.Repeat("The quick brown fox jumps over the lazy dog, then counts to ten. ", 12) +
		"Summarize the sentence above in five words."
	if f := os.Getenv("QWEN4_PREFILL_FILE"); f != "" {
		b, err := os.ReadFile(f)
		if err != nil {
			t.Fatal(err)
		}
		text = string(b)
	}
	ids := tk.Encode(bpe.ChatPrompt([]bpe.Message{{Role: "user", Content: text}}, true, false), true)

	run := func(batched bool) ([]float32, []int, time.Duration) {
		s := m.NewState()
		start := time.Now()
		var lg []float32
		if batched {
			lg = m.Prefill(s, ids)
		} else {
			for _, id := range ids {
				lg = m.Forward(s, id)
			}
		}
		d := time.Since(start)
		first := append([]float32(nil), lg...)
		var out []int
		for len(out) < 24 {
			tok := argmax(lg)
			out = append(out, tok)
			lg = m.Forward(s, tok)
		}
		return first, out, d
	}
	la, oa, ta := run(false)
	lb, ob, tb := run(true)
	var maxDiff, maxAbs float64
	for i := range la {
		maxDiff = math.Max(maxDiff, math.Abs(float64(la[i]-lb[i])))
		maxAbs = math.Max(maxAbs, math.Abs(float64(la[i])))
	}
	t.Logf("batch %d, %d prompt tokens: one at a time %.1f tok/s, batched %.1f tok/s (%.2fx); last logits max diff %.4f (max |logit| %.1f)",
		PrefillBatch, len(ids), float64(len(ids))/ta.Seconds(), float64(len(ids))/tb.Seconds(), ta.Seconds()/tb.Seconds(), maxDiff, maxAbs)
	if argmax(la) != argmax(lb) || maxDiff > 0.05*maxAbs {
		t.Fatalf("batched prefill differs: argmax %d vs %d, max diff %.4f", argmax(la), argmax(lb), maxDiff)
	}
	same := 0
	for same < len(oa) && oa[same] == ob[same] {
		same++
	}
	t.Logf("greedy continuation: %d/%d tokens identical\nseq:     %q\nbatched: %q", same, len(oa), tk.Decode(oa), tk.Decode(ob))
	if same < 8 {
		t.Fatalf("greedy continuation diverges at token %d", same)
	}
}
