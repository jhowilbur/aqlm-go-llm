package main

import (
	"fmt"
	"time"
)

// chatPrompt builds a Llama 3 chat prompt for one user turn.
func chatPrompt(tk *Tokenizer, user string) []int {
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
	add("\n\n" + user)
	ids = append(ids, EOT, SH)
	add("assistant")
	ids = append(ids, EH)
	add("\n\n")
	return ids
}

// runBench runs greedy decoding and reports prefill and decode speed.
func runBench(t *Transformer, lmHead []float32, tk *Tokenizer, user string, maxNew int) {
	ids := chatPrompt(tk, user)
	start := time.Now()
	var state []float32
	pos := 0
	for _, id := range ids {
		state = t.Forward(id, pos)
		pos++
	}
	prefill := time.Since(start)

	start = time.Now()
	var out []int
	for i := 0; i < maxNew; i++ {
		next := argmaxF(projectLogits(state, lmHead, t.VocabSize, t.HiddenDim))
		if next == 128009 || next == 128001 {
			break
		}
		out = append(out, next)
		state = t.Forward(next, pos)
		pos++
	}
	decode := time.Since(start)
	fmt.Printf("output: %q\n", tk.Decode(out))
	fmt.Printf("prefill: %d tokens in %v (%.1f tok/s)\n", len(ids), prefill.Round(time.Millisecond), float64(len(ids))/prefill.Seconds())
	fmt.Printf("decode:  %d tokens in %v (%.1f tok/s)\n", len(out), decode.Round(time.Millisecond), float64(len(out))/decode.Seconds())
}

func argmaxF(x []float32) int {
	best := 0
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return best
}
