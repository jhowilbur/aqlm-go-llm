package main

import (
	"fmt"
	"os"

	"github.com/nlpodyssey/safetensors"
)

// LoadModel reads an AQLM 2x8 Llama 3.2 1B safetensors file and returns the
// transformer plus the output head (tied to the embeddings when the file has
// no lm_head.weight).
func LoadModel(modelPath string) (*Transformer, []float32, error) {
	fmt.Printf("Loading model from %s ...\n", modelPath)
	data, err := os.ReadFile(modelPath)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to read model: %w", err)
	}
	st, err := safetensors.Deserialize(data)
	if err != nil {
		return nil, nil, fmt.Errorf("failed to deserialize: %w", err)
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
		l.AttentionQ, err = LoadAQLM(st, layerPrefix+".self_attn.q_proj")
		if err != nil {
			return nil, nil, fmt.Errorf("layer %d Q failed: %w", i, err)
		}
		l.AttentionK, err = LoadAQLM(st, layerPrefix+".self_attn.k_proj")
		if err != nil {
			return nil, nil, fmt.Errorf("layer %d K failed: %w", i, err)
		}
		l.AttentionV, err = LoadAQLM(st, layerPrefix+".self_attn.v_proj")
		if err != nil {
			return nil, nil, fmt.Errorf("layer %d V failed: %w", i, err)
		}
		l.AttentionOut, err = LoadAQLM(st, layerPrefix+".self_attn.o_proj")
		if err != nil {
			return nil, nil, fmt.Errorf("layer %d Out failed: %w", i, err)
		}
		l.MLPGate, err = LoadAQLM(st, layerPrefix+".mlp.gate_proj")
		if err != nil {
			return nil, nil, fmt.Errorf("layer %d Gate failed: %w", i, err)
		}
		l.MLPUp, err = LoadAQLM(st, layerPrefix+".mlp.up_proj")
		if err != nil {
			return nil, nil, fmt.Errorf("layer %d Up failed: %w", i, err)
		}
		l.MLPDown, err = LoadAQLM(st, layerPrefix+".mlp.down_proj")
		if err != nil {
			return nil, nil, fmt.Errorf("layer %d Down failed: %w", i, err)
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
	return t, lmHead, nil
}
