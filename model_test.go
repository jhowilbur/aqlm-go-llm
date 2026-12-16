package main

import (
	"os"
	"strings"
	"testing"
)

const (
	testModelPath     = "./models/llama-3.2-1b-aqlm/model.safetensors"
	testTokenizerPath = "./models/llama-3.2-1b-aqlm/tokenizer.json"
)

func argmax(x []float32) int {
	best := 0
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return best
}

// TestRealModelAnswersCapitalOfFrance runs the real model end to end with greedy
// decoding. It needs the weights (python3 scripts/download_model.py) and ~4 GB
// of RAM, so it is skipped with -short or when the files are missing.
func TestRealModelAnswersCapitalOfFrance(t *testing.T) {
	if testing.Short() {
		t.Skip("skipping real-model test in -short mode")
	}
	if _, err := os.Stat(testModelPath); err != nil {
		t.Skip("model not downloaded; run: python3 scripts/download_model.py")
	}
	tk, err := LoadTokenizer(testTokenizerPath)
	if err != nil {
		t.Fatal(err)
	}
	tr, lmHead, err := LoadModel(testModelPath)
	if err != nil {
		t.Fatal(err)
	}

	const BOS, SH, EH, EOT = 128000, 128006, 128007, 128009
	var ids []int
	add := func(s string) { ids = append(ids, tk.Encode(s)...) }
	ids = append(ids, BOS, SH)
	add("system")
	ids = append(ids, EH)
	add("\n\nYou are a helpful assistant.")
	ids = append(ids, EOT, SH)
	add("user")
	ids = append(ids, EH)
	add("\n\nWhat is the capital of France?")
	ids = append(ids, EOT, SH)
	add("assistant")
	ids = append(ids, EH)
	add("\n\n")

	var state []float32
	pos := 0
	for _, id := range ids {
		state = tr.Forward(id, pos)
		pos++
	}

	var out []int
	for i := 0; i < 12; i++ {
		next := argmax(projectLogits(state, lmHead, tr.VocabSize, tr.HiddenDim))
		if next == EOT || next == 128001 {
			break
		}
		out = append(out, next)
		state = tr.Forward(next, pos)
		pos++
	}
	answer := tk.Decode(out)
	t.Logf("model answered: %q", answer)
	if !strings.Contains(answer, "Paris") {
		t.Fatalf("expected the answer to mention Paris, got %q", answer)
	}
}
