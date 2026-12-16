// Package qwen4 runs the Qwen4-35B-A3B ("qwen4exp") model from a GGUF file in pure Go.
//
// The architecture, ported from llama.cpp b13171 (src/models/qwen4exp.cpp):
//   - 40 layers; every 4th is full (gated, GQA) attention, the rest are Gated DeltaNet linear attention
//   - hyper-connections: 4 parallel residual streams mixed before each block (no plain layer norms)
//   - mixture of experts: 256 experts, 8 active, plus a sigmoid-gated shared expert
//   - one "PLE" layer (layer 1) adds hashed n-gram embeddings through a gated, dilated causal conv
//   - partial rotary position embedding (64 of 256 dims), NEOX pairing
//
// The QSA sparse attention indexer is not implemented: with fewer than indexer_top_k (2048) cached
// tokens it selects every visible token, so plain causal attention is exact up to that length.
package qwen4

import (
	"fmt"

	"aqlm-inference/gguf"
)

// Config holds the hyperparameters read from the GGUF metadata.
type Config struct {
	NLayer      int // trunk layers (the MTP block, if present, is not counted)
	NEmbd       int
	NHead       int
	NHeadKV     int
	HeadDim     int // full-attention head size (key_length)
	RopeDims    int
	RopeBase    float64
	Eps         float32
	NExpert     int
	NExpertUsed int
	NFFExp      int
	NFFShexp    int
	HC          int // hyper-connection streams
	HCLowRank   int
	SSMConv     int // conv kernel
	SSMState    int // head size of the linear attention
	SSMGroups   int // key heads
	SSMDtRank   int // value heads
	SSMInner    int
	Recurrent   []bool
	NVocab      int
	PLELayer    int // -1 if absent
	PLENgram    int
	PLEPerGram  int
	PLEHeads    int
	PLEHeadDim  int
	PLEConv     int
	PLEEOS      int
	PLEMult     []uint64
	PLEOffsets  []uint64
	PLEVocab    []uint64
	IndexerTopK int
	EOSToken    int
}

func loadConfig(f *gguf.File) (Config, error) {
	var c Config
	var missing []string
	u := func(key string) int {
		v, ok := f.Uint("qwen4exp." + key)
		if !ok {
			missing = append(missing, key)
		}
		return int(v)
	}
	c.NLayer = u("block_count")
	// block_count includes the MTP (next-token prediction) blocks, which the trunk does not run
	if v, ok := f.Uint("qwen4exp.nextn_predict_layers"); ok {
		c.NLayer -= int(v)
	}
	c.NEmbd = u("embedding_length")
	c.NHead = u("attention.head_count")
	c.NHeadKV = u("attention.head_count_kv")
	c.HeadDim = u("attention.key_length")
	c.RopeDims = u("rope.dimension_count")
	c.NExpert = u("expert_count")
	c.NExpertUsed = u("expert_used_count")
	c.NFFExp = u("expert_feed_forward_length")
	c.NFFShexp = u("expert_shared_feed_forward_length")
	c.HC = u("hyper_connection.count")
	c.HCLowRank = u("hyper_connection.low_rank")
	c.SSMConv = u("ssm.conv_kernel")
	c.SSMState = u("ssm.state_size")
	c.SSMGroups = u("ssm.group_count")
	c.SSMDtRank = u("ssm.time_step_rank")
	c.SSMInner = u("ssm.inner_size")
	c.IndexerTopK = u("attention.indexer.top_k")
	base, ok := f.Float("qwen4exp.rope.freq_base")
	if !ok {
		missing = append(missing, "rope.freq_base")
	}
	c.RopeBase = base
	eps, ok := f.Float("qwen4exp.attention.layer_norm_rms_epsilon")
	if !ok {
		missing = append(missing, "layer_norm_rms_epsilon")
	}
	c.Eps = float32(eps)
	if len(missing) > 0 {
		return c, fmt.Errorf("qwen4: missing metadata %v", missing)
	}

	rec := f.Uints("qwen4exp.attention.recurrent_layers")
	c.Recurrent = make([]bool, c.NLayer)
	for i := 0; i < c.NLayer; i++ {
		if len(rec) > i {
			c.Recurrent[i] = rec[i] != 0
		} else {
			c.Recurrent[i] = (i+1)%4 != 0
		}
	}

	c.PLELayer = -1
	if layers := f.Uints("qwen4exp.ple.layers"); len(layers) == 1 {
		c.PLELayer = int(layers[0])
		c.PLENgram = u("ple.ngram_size")
		c.PLEPerGram = u("ple.heads_per_ngram")
		c.PLEConv = u("ple.conv_kernel")
		c.PLEEOS = u("ple.eos_token_id")
		c.PLEHeadDim = u("embedding_length_per_layer_input")
		c.PLEHeads = (c.PLENgram - 1) * c.PLEPerGram
		c.PLEMult = f.Uints("qwen4exp.ple.layer_multipliers")
		c.PLEOffsets = f.Uints("qwen4exp.ple.head_offsets")
		c.PLEVocab = f.Uints("qwen4exp.ple.head_vocab_sizes")
		if len(c.PLEMult) < c.PLENgram || len(c.PLEOffsets) < c.PLEHeads || len(c.PLEVocab) < c.PLEHeads {
			return c, fmt.Errorf("qwen4: PLE metadata arrays too short")
		}
	} else if len(layers) > 1 {
		return c, fmt.Errorf("qwen4: %d PLE layers, only one is supported", len(layers))
	}
	if eos, ok := f.Uint("tokenizer.ggml.eos_token_id"); ok {
		c.EOSToken = int(eos)
	}
	return c, nil
}
