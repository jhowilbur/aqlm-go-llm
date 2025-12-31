package main

import (
	"bufio"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand"
	"os"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/nlpodyssey/safetensors"
)

func main() {
	debugMode := flag.Bool("debug", false, "Enable debug mode to see context")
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
	fmt.Printf("Loading model from %s ...\n", modelPath)
	data, err := os.ReadFile(modelPath)
	if err != nil {
		log.Fatalf("Failed to read model: %v", err)
	}
	st, err := safetensors.Deserialize(data)
	if err != nil {
		log.Fatalf("Failed to deserialize: %v", err)
	}
	// 3. Initialize Custom Transformer Engine (Correct RoPE support)
	t := &Transformer{
		HiddenDim:  2048,   // Llama 3.2 1B
		VocabSize:  128256, // Llama 3.2 vocab
		Layers:     make([]*LlamaLayer, 16),
		Embeddings: make([]float32, 128256*2048),
	}
	// Load Embeddings
	fmt.Println("Loading Embeddings...")
	loadTensorAsFloat32(st, "model.embed_tokens.weight", t.Embeddings)
	// Load Layers
	fmt.Println("Loading Layers...")
	for i := 0; i < 16; i++ {
		layerPrefix := fmt.Sprintf("model.layers.%d", i)
		fmt.Printf(".")
		l := &LlamaLayer{}
		// Load AQLM Layers
		var err error
		l.AttentionQ, err = LoadAQLM(st, layerPrefix+".self_attn.q_proj")
		if err != nil {
			log.Fatalf("Layer %d Q failed: %v", i, err)
		}
		l.AttentionK, err = LoadAQLM(st, layerPrefix+".self_attn.k_proj")
		if err != nil {
			log.Fatalf("Layer %d K failed: %v", i, err)
		}
		l.AttentionV, err = LoadAQLM(st, layerPrefix+".self_attn.v_proj")
		if err != nil {
			log.Fatalf("Layer %d V failed: %v", i, err)
		}
		l.AttentionOut, err = LoadAQLM(st, layerPrefix+".self_attn.o_proj")
		if err != nil {
			log.Fatalf("Layer %d Out failed: %v", i, err)
		}
		l.MLPGate, err = LoadAQLM(st, layerPrefix+".mlp.gate_proj")
		if err != nil {
			log.Fatalf("Layer %d Gate failed: %v", i, err)
		}
		l.MLPUp, err = LoadAQLM(st, layerPrefix+".mlp.up_proj")
		if err != nil {
			log.Fatalf("Layer %d Up failed: %v", i, err)
		}
		l.MLPDown, err = LoadAQLM(st, layerPrefix+".mlp.down_proj")
		if err != nil {
			log.Fatalf("Layer %d Down failed: %v", i, err)
		}
		// Load Norms
		l.InputNorm = make([]float32, 2048)
		loadTensorAsFloat32(st, layerPrefix+".input_layernorm.weight", l.InputNorm)
		l.PostAttnNorm = make([]float32, 2048)
		loadTensorAsFloat32(st, layerPrefix+".post_attention_layernorm.weight", l.PostAttnNorm)
		t.Layers[i] = l
	}
	fmt.Println("\nLayers Loaded.")
	// Load Final Norm
	t.NormWeight = make([]float32, 2048)
	loadTensorAsFloat32(st, "model.norm.weight", t.NormWeight)
	// Load LM Head or tie with embeddings
	var lmHead []float32
	if _, ok := st.Tensor("lm_head.weight"); ok {
		lmHead = make([]float32, 128256*2048)
		loadTensorAsFloat32(st, "lm_head.weight", lmHead)
	} else {
		fmt.Println("lm_head.weight not found, using embeddings.")
		lmHead = t.Embeddings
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
	numCPU := runtime.NumCPU()
	var wg sync.WaitGroup
	chunkSize := (vocabSize + numCPU - 1) / numCPU
	for i := 0; i < numCPU; i++ {
		start := i * chunkSize
		end := start + chunkSize
		if end > vocabSize {
			end = vocabSize
		}
		if start >= end {
			break
		}
		wg.Add(1)
		go func(s, e int) {
			defer wg.Done()
			for idx := s; idx < e; idx++ {
				var dotProduct float32
				offset := idx * dim
				headChunk := headWeight[offset : offset+dim]
				// Basic loop unrolling or just simple iteration
				// Go compiler handles SIMD reasonable well if loop is simple
				for j := 0; j < dim; j++ {
					dotProduct += state[j] * headChunk[j]
				}
				logits[idx] = dotProduct
			}
		}(start, end)
	}
	wg.Wait()
	return logits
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
	// 3. Sort indices by probability
	indices := make([]int, len(probs))
	for i := range indices {
		indices[i] = i
	}
	// Sort indices based on probs value (descending)
	// Using a simple sort for now, or the existing quickSort if compatible.
	// Let's use the provided logic pattern but use standard library or custom sort.
	// Since we can't import sort easily without changing imports (which we can but multi-step).
	// Let's use the existing quickSort but modified or just implement a bubble/selection sort
	// since vocab is large (128k), bubble is bad.
	// The previous quickSort implementation was for indices based on probs. Let's reuse it if possible.
	// Or just re-implement a quick sort here.
	quickSort(indices, probs, 0, len(indices)-1)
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
