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
	"strings"
	"time"

	"github.com/nlpodyssey/safetensors"
)

func main() {
	debugMode := flag.Bool("debug", false, "Enable debug mode to see context")
	benchPrompt := flag.String("bench", "", "Run a greedy-decoding speed benchmark on this prompt and exit")
	benchTokens := flag.Int("bench-tokens", 128, "Max tokens to generate in -bench mode")
	cpuProfile := flag.String("cpuprofile", "", "Write a CPU profile to this file")
	flag.Parse()
	rand.Seed(time.Now().UnixNano())
	// 1. Initialize Tokenizer (Using Local tokenizer.go)
	tokenizerPath := "./models/llama-3.2-1b-aqlm/tokenizer.json"
	fmt.Println("Loading tokenizer...")
	tk, err := LoadTokenizer(tokenizerPath)
	if err != nil {
		log.Fatalf("Failed to load tokenizer: %v", err)
	}
	// 2. Load Model weights
	modelPath := "./models/llama-3.2-1b-aqlm/model.safetensors"
	t, lmHead, err := LoadModel(modelPath)
	if err != nil {
		log.Fatalf("%v", err)
	}
	if *cpuProfile != "" {
		f, err := os.Create(*cpuProfile)
		if err != nil {
			log.Fatal(err)
		}
		pprof.StartCPUProfile(f)
		defer pprof.StopCPUProfile()
	}
	if *benchPrompt != "" {
		runBench(t, lmHead, tk, *benchPrompt, *benchTokens)
		return
	}
	// 4. Chat Loop
	fmt.Println("\n--- LLM Chat Start ---\nType 'exit' or 'quit' to end the session.")
	const (
		BOS         = 128000
		StartHeader = 128006
		EndHeader   = 128007
		EOT         = 128009
	)
	// Initialize history with System Prompt
	encodedHistory := []int{}
	addToHistory := func(val interface{}) {
		switch v := val.(type) {
		case int:
			encodedHistory = append(encodedHistory, v)
		case string:
			enc := tk.Encode(v)
			encodedHistory = append(encodedHistory, enc...)
		}
	}
	addToHistory(BOS)
	addToHistory(StartHeader)
	addToHistory("system")
	addToHistory(EndHeader)
	addToHistory("\n\nYou are a helpful assistant.")
	addToHistory(EOT)
	// Prefill System Prompt
	// We need to keep track of current position for KV cache
	currentPos := 0
	var logits []float32
	fmt.Print("Prefilling system prompt... ")
	for _, token := range encodedHistory {
		logits = t.Forward(token, currentPos)
		currentPos++
	}
	fmt.Println("Done.")
	reader := bufio.NewReader(os.Stdin)
	for {
		fmt.Print("\nUser: ")
		input, err := reader.ReadString('\n')
		if err != nil {
			break
		}
		userPrompt := strings.TrimSpace(input)
		if userPrompt == "exit" || userPrompt == "quit" {
			break
		}
		if userPrompt == "" {
			continue
		}
		// Prepare new tokens for this turn
		newTokens := []int{}
		addToTokens := func(val interface{}) {
			switch v := val.(type) {
			case int:
				newTokens = append(newTokens, v)
			case string:
				enc := tk.Encode(v)
				newTokens = append(newTokens, enc...)
			}
		}
		// User Message
		addToTokens(StartHeader)
		addToTokens("user")
		addToTokens(EndHeader)
		addToTokens("\n\n" + userPrompt)
		addToTokens(EOT)
		// Assistant Start
		addToTokens(StartHeader)
		addToTokens("assistant")
		addToTokens(EndHeader)
		addToTokens("\n\n")
		// Prefill user input
		for _, token := range newTokens {
			logits = t.Forward(token, currentPos)
			currentPos++
			encodedHistory = append(encodedHistory, token)
		}
		if *debugMode {
			fmt.Println("\n[DEBUG] Context so far:")
			fmt.Println(tk.Decode(encodedHistory))
			fmt.Println("[DEBUG] End of Context")
		}
		fmt.Print("AI: ")
		// Generation Loop
		generatedCount := 0
		for i := 0; i < 200; i++ { // Increased limit for chat
			finalLogits := projectLogits(logits, lmHead, 128256, 2048)
			nextToken := sample(finalLogits, 0.7, 0.9)
			if (nextToken == EOT || nextToken == 128001) && generatedCount == 0 {
				fmt.Println("\n[DEBUG] Generated EOT immediately!")
				// Print top 5 probs
				probs := softmax(finalLogits) // Softmax modifies in place? No, returns new slice.
				// Wait, softmax in main.go returns new slice.
				// Let's create a small helper or just loop.
				type pItem struct {
					Id int
					P  float32
				}
				var items []pItem
				for idx, val := range probs {
					items = append(items, pItem{idx, val})
				}
				// Sort
				// simple bubble sort for top 5
				for x := 0; x < 5; x++ {
					for y := x + 1; y < len(items); y++ {
						if items[y].P > items[x].P {
							items[x], items[y] = items[y], items[x]
						}
					}
				}
				fmt.Println("[DEBUG] Top 5 Predictions:")
				for x := 0; x < 5; x++ {
					fmt.Printf("  %d: %.4f (%s)\n", items[x].Id, items[x].P, tk.Decode([]int{items[x].Id}))
				}
				fmt.Println("[DEBUG] Last 10 history tokens:")
				startIdx := len(encodedHistory) - 10
				if startIdx < 0 {
					startIdx = 0
				}
				fmt.Printf("  %v\n", encodedHistory[startIdx:])
			}
			if nextToken == EOT || nextToken == 128001 { // EOT or EOS
				encodedHistory = append(encodedHistory, nextToken)
				t.Forward(nextToken, currentPos)
				currentPos++
				break
			}
			text := tk.Decode([]int{nextToken})
			fmt.Print(text)
			// Update state
			encodedHistory = append(encodedHistory, nextToken)
			logits = t.Forward(nextToken, currentPos)
			currentPos++
			generatedCount++
		}
		fmt.Println() // Newline after response
	}
	fmt.Println("\nBye!")
}
func projectLogits(state []float32, headWeight []float32, vocabSize, dim int) []float32 {
	logits := make([]float32, vocabSize)
	runTasks(splitTasks(nil, vocabSize, 1, func(s, e int) {
		for idx := s; idx < e; idx++ {
			logits[idx] = dot4(state[:dim], headWeight[idx*dim:idx*dim+dim])
		}
	}))
	return logits
}

// dot4 is a dot product with four independent accumulators, which lets the
// CPU overlap the multiply-adds instead of waiting on one running sum.
func dot4(a, b []float32) float32 {
	b = b[:len(a)]
	var s0, s1, s2, s3 float32
	i := 0
	for ; i+4 <= len(a); i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < len(a); i++ {
		s0 += a[i] * b[i]
	}
	return (s0 + s1) + (s2 + s3)
}

func sample(logits []float32, temp float32, topP float32) int {
	return SampleTopP(logits, topP, temp)
}
func SampleTopP(logits []float32, p float32, temperature float32) int {
	// 1. Apply Temperature
	if temperature > 0 {
		for i := range logits {
			logits[i] /= temperature
		}
	}
	// 2. Calculate Softmax
	probs := softmax(logits)
	// 3. Sort candidates by probability (descending). Sorting all 128k tokens
	// every step is slow, so first keep only tokens above a tiny threshold;
	// if they don't add up to p, fall back to sorting everything.
	indices := topCandidates(probs, p)
	// 4. Cumulative Sum and Cutoff (Nucleus)
	var cumProb float32
	var cutoffIndex int
	for i, idx := range indices {
		cumProb += probs[idx]
		cutoffIndex = i
		if cumProb >= p {
			break
		}
	}
	// 5. Sample from the top fraction
	// We need to re-normalize the selected subset
	r := rand.Float32() * cumProb
	var cur float32
	for i := 0; i <= cutoffIndex; i++ {
		idx := indices[i]
		cur += probs[idx]
		if cur >= r {
			return idx
		}
	}
	return indices[0]
}

// topCandidates returns token ids sorted by descending probability, covering at
// least probability mass p (with a small margin for float rounding). The
// probabilities at each rank up to the top-p cutoff match a full sort of the
// vocabulary; tokens with equal probability may come out in a different order.
func topCandidates(probs []float32, p float32) []int {
	var maxP float32
	for _, v := range probs {
		if v > maxP {
			maxP = v
		}
	}
	for _, frac := range []float32{1e-4, 1e-7} {
		thr := maxP * frac
		var idx []int
		var mass float32
		for i, v := range probs {
			if v >= thr {
				idx = append(idx, i)
				mass += v
			}
		}
		if mass >= p+1e-3 {
			quickSort(idx, probs, 0, len(idx)-1)
			return idx
		}
	}
	idx := make([]int, len(probs))
	for i := range idx {
		idx[i] = i
	}
	quickSort(idx, probs, 0, len(idx)-1)
	return idx
}

func softmax(x []float32) []float32 {
	var maxVal float32 = -1e10
	for _, v := range x {
		if v > maxVal {
			maxVal = v
		}
	}
	var sum float32
	res := make([]float32, len(x))
	for i := range x {
		res[i] = float32(math.Exp(float64(x[i] - maxVal)))
		sum += res[i]
	}
	for i := range res {
		res[i] /= sum
	}
	return res
}
func quickSort(indices []int, probs []float32, low, high int) {
	if low < high {
		p := partition(indices, probs, low, high)
		quickSort(indices, probs, low, p-1)
		quickSort(indices, probs, p+1, high)
	}
}
func partition(indices []int, probs []float32, low, high int) int {
	pivot := probs[indices[high]]
	i := low - 1
	for j := low; j < high; j++ {
		if probs[indices[j]] > pivot {
			i++
			indices[i], indices[j] = indices[j], indices[i]
		}
	}
	indices[i+1], indices[high] = indices[high], indices[i+1]
	return i + 1
}
func loadTensorAsFloat32(st safetensors.SafeTensors, name string, dest []float32) {
	tensor, found := st.Tensor(name)
	if !found {
		log.Printf("Warning: Tensor %s not found, keeping as zeros\n", name)
		return
	}
	// Use the shared helper from aqlm_logic.go
	res := BytesToFloat32(tensor.Data(), len(dest), tensor.DType())
	copy(dest, res)
}
