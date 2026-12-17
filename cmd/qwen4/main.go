// Command qwen4 runs the Qwen4-35B-A3B model (GGUF) with the pure-Go engine.
//
//	go build -o qwen4 ./cmd/qwen4
//	./qwen4 -p "What is the capital of France?"            # chat prompt, greedy
//	./qwen4 -raw -p "The capital of France is" -n 16      # plain text continuation
package main

import (
	"bufio"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
	"runtime/pprof"
	"sort"
	"strings"
	"time"

	"aqlm-inference/bpe"
	"aqlm-inference/qwen4"
)

const defaultModel = "models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"

func main() {
	modelPath := flag.String("m", defaultModel, "GGUF model (first part of a split model)")
	prompt := flag.String("p", "", "prompt; empty starts an interactive chat")
	raw := flag.Bool("raw", false, "use the prompt as plain text, without the chat template")
	think := flag.Bool("think", false, "let the model think before answering")
	n := flag.Int("n", 256, "max tokens to generate")
	temp := flag.Float64("temp", 0, "sampling temperature (0 = greedy)")
	topP := flag.Float64("top-p", 0.95, "nucleus sampling")
	gpu := flag.Bool("gpu", false, "run matrix products on the NVIDIA GPU (CUDA driver, no cgo)")
	gpuMem := flag.Int("gpu-mem", 6000, "MiB of GPU memory to fill with weights")
	cpuProfile := flag.String("cpuprofile", "", "write a CPU profile")
	seqPrefill := flag.Bool("seq-prefill", false, "feed the prompt one token at a time (no batched prefill)")
	flag.Parse()

	start := time.Now()
	m, err := qwen4.Load(*modelPath)
	if err != nil {
		log.Fatal(err)
	}
	defer m.Close()
	tk, err := newTokenizer(m)
	if err != nil {
		log.Fatal(err)
	}
	if *gpu {
		if err := enableGPU(m, *gpuMem); err != nil {
			log.Fatalf("gpu: %v", err)
		}
	}
	fmt.Fprintf(os.Stderr, "loaded %s in %v\n", *modelPath, time.Since(start).Round(time.Millisecond))

	if *cpuProfile != "" {
		f, err := os.Create(*cpuProfile)
		if err != nil {
			log.Fatal(err)
		}
		pprof.StartCPUProfile(f)
		defer pprof.StopCPUProfile()
	}

	rng := rand.New(rand.NewSource(time.Now().UnixNano()))
	gen := func(s *qwen4.State, text string) {
		ids := tk.Encode(text, true)
		t0 := time.Now()
		var logits []float32
		if *seqPrefill {
			for _, id := range ids {
				logits = m.Forward(s, id)
			}
		} else {
			logits = m.Prefill(s, ids)
		}
		prefill := time.Since(t0)
		t0 = time.Now()
		count := 0
		w := bufio.NewWriter(os.Stdout)
		for count < *n {
			next := pick(logits, *temp, *topP, rng)
			if tk.IsEOG(next) {
				break
			}
			w.WriteString(tk.Decode([]int{next}))
			w.Flush()
			count++
			logits = m.Forward(s, next)
		}
		dec := time.Since(t0)
		fmt.Fprintf(os.Stderr, "\n[prefill %d tok %.1f tok/s | decode %d tok %.2f tok/s]\n",
			len(ids), float64(len(ids))/prefill.Seconds(), count, float64(count)/dec.Seconds())
	}

	if *prompt != "" {
		s := m.NewState()
		text := *prompt
		if !*raw {
			text = bpe.ChatPrompt([]bpe.Message{{Role: "user", Content: *prompt}}, true, *think)
		}
		gen(s, text)
		fmt.Println()
		return
	}

	// interactive chat: every turn is appended to the same state
	s := m.NewState()
	in := bufio.NewScanner(os.Stdin)
	first := true
	for {
		fmt.Print("\nYou: ")
		if !in.Scan() {
			return
		}
		line := strings.TrimSpace(in.Text())
		if line == "" {
			continue
		}
		if line == "exit" || line == "quit" {
			return
		}
		text := bpe.ChatPrompt([]bpe.Message{{Role: "user", Content: line}}, true, *think)
		if !first {
			// close the assistant turn of the previous answer
			text = "<|im_end|>\n" + text
		}
		first = false
		fmt.Print("AI: ")
		gen(s, text)
	}
}

func newTokenizer(m *qwen4.Model) (*bpe.Tokenizer, error) {
	f := m.File
	pre, _ := f.String("tokenizer.ggml.pre")
	types := f.Int32s("tokenizer.ggml.token_type")
	tk, err := bpe.New(f.Strings("tokenizer.ggml.tokens"), types, f.Strings("tokenizer.ggml.merges"), pre)
	if err != nil {
		return nil, err
	}
	var eog []int
	if id, ok := f.Uint("tokenizer.ggml.eos_token_id"); ok {
		eog = append(eog, int(id))
	}
	for _, name := range []string{"<|im_end|>", "<|endoftext|>"} {
		if id, ok := tk.TokenID(name); ok {
			eog = append(eog, id)
		}
	}
	tk.AddEOG(eog...)
	return tk, nil
}

func pick(logits []float32, temp, topP float64, rng *rand.Rand) int {
	best := 0
	for i, v := range logits {
		if v > logits[best] {
			best = i
		}
	}
	if temp <= 0 {
		return best
	}
	type cand struct {
		id int
		p  float64
	}
	maxV := float64(logits[best])
	var cands []cand
	var sum float64
	for i, v := range logits {
		p := math.Exp((float64(v) - maxV) / temp)
		if p > 1e-6 {
			cands = append(cands, cand{i, p})
			sum += p
		}
	}
	sort.Slice(cands, func(a, b int) bool { return cands[a].p > cands[b].p })
	var acc float64
	cut := len(cands)
	for i, c := range cands {
		acc += c.p / sum
		if acc >= topP {
			cut = i + 1
			break
		}
	}
	cands = cands[:cut]
	var tot float64
	for _, c := range cands {
		tot += c.p
	}
	r := rng.Float64() * tot
	for _, c := range cands {
		r -= c.p
		if r <= 0 {
			return c.id
		}
	}
	return cands[0].id
}

// enableGPU moves the dense weights to the GPU; the routed experts stay on the CPU.
func enableGPU(m *qwen4.Model, mib int) error {
	t0 := time.Now()
	g, err := qwen4.EnableGPU(m, mib)
	if err != nil {
		return err
	}
	on, total := g.Coverage(m)
	fmt.Fprintf(os.Stderr, "GPU %s: %d/%d dense matrices, %d MiB, uploaded in %v\n",
		g.Dev.Name, on, total, g.Bytes>>20, time.Since(t0).Round(time.Millisecond))
	return nil
}
