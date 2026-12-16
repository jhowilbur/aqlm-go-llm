package main

import (
	"math"
	"sync"
)

type Transformer struct {
	HiddenDim  int
	VocabSize  int
	Layers     []*LlamaLayer
	Embeddings []float32
	NormWeight []float32

	lut []float32 // reused lookup-table scratch for the AQLM matmuls
}

type LlamaLayer struct {
	// Attention
	AttentionQ   *Layer
	AttentionK   *Layer
	AttentionV   *Layer
	AttentionOut *Layer

	// MLP
	MLPGate *Layer
	MLPUp   *Layer
	MLPDown *Layer

	// Norms
	InputNorm    []float32
	PostAttnNorm []float32

	// Cache
	KCache []float32 // [NumKVHeads * MaxSeqLen * HeadDim]
	VCache []float32
}

// Global config mostly constant for Llama 3.2 1B
const (
	HeadDim    = 64
	NumHeads   = 32
	NumKVHeads = 8
	MaxSeqLen  = 8192
)

func (t *Transformer) Forward(token int, pos int) []float32 {
	// 1. Embedding
	// Embeddings are [VocabSize * HiddenDim]
	offset := token * t.HiddenDim
	x := make([]float32, t.HiddenDim)
	copy(x, t.Embeddings[offset:offset+t.HiddenDim])

	// Reuse LUT buffer for this forward pass to avoid allocs in loop
	// Max LUT size: NumBlocks(2048/8=256) * M(2) * Entries(256) = 131072
	// If input dim is larger (intermediate layer), adjust.
	// Intermediate ~8192 -> 1024 blocks -> 524k floats.
	// Safe upper bound: 1024 * 2 * 256 = 524288
	if t.lut == nil {
		t.lut = make([]float32, 1024*2*256)
	}
	lut := t.lut

	// 2. Layers
	for _, l := range t.Layers {
		// Initialize KV cache if needed
		if l.KCache == nil {
			l.KCache = make([]float32, NumKVHeads*MaxSeqLen*HeadDim)
			l.VCache = make([]float32, NumKVHeads*MaxSeqLen*HeadDim)
		}

		// --- Attention Block ---
		residual := make([]float32, len(x))
		copy(residual, x)

		// RMSNorm
		normalized := make([]float32, t.HiddenDim)
		RMSNorm(x, l.InputNorm, normalized)

		// Q, K, V Projections (Quantized)
		q := make([]float32, t.HiddenDim)        // 2048
		k := make([]float32, NumKVHeads*HeadDim) // 8 * 64 = 512
		v := make([]float32, NumKVHeads*HeadDim) // 512

		// Use ParallelMatVecBuffered
		// Q, K and V share one parallel phase.
		t.lut = MultiMatVec([]MatVecJob{
			{l.AttentionQ, normalized, q},
			{l.AttentionK, normalized, k},
			{l.AttentionV, normalized, v},
		}, t.lut)
		lut = t.lut

		// RoPE
		// Apply RoPE to Q
		for h := 0; h < NumHeads; h++ {
			applyRoPE(q[h*HeadDim:(h+1)*HeadDim], pos, HeadDim)
		}
		// Apply RoPE to K
		for h := 0; h < NumKVHeads; h++ {
			applyRoPE(k[h*HeadDim:(h+1)*HeadDim], pos, HeadDim)
		}

		// Update Cache
		// Memory layout: [NumKVHeads][MaxSeqLen][HeadDim]
		for h := 0; h < NumKVHeads; h++ {
			destIdx := (h * MaxSeqLen * HeadDim) + (pos * HeadDim)
			copy(l.KCache[destIdx:], k[h*HeadDim:(h+1)*HeadDim])
			copy(l.VCache[destIdx:], v[h*HeadDim:(h+1)*HeadDim])
		}

		// Attention Calculation (GQA)
		attnOut := make([]float32, t.HiddenDim)

		var wgAttn sync.WaitGroup
		wgAttn.Add(NumHeads)
		for h := 0; h < NumHeads; h++ {
			go func(headIdx int) {
				defer wgAttn.Done()
				kvHeadIdx := headIdx / (NumHeads / NumKVHeads)

				// Score = Q dot K / sqrt(dim)
				scores := make([]float32, pos+1)
				qVec := q[headIdx*HeadDim : (headIdx+1)*HeadDim]
				scale := float32(1.0 / math.Sqrt(float64(HeadDim)))

				for p := 0; p <= pos; p++ {
					// Retrieve K from cache
					kIdx := (kvHeadIdx * MaxSeqLen * HeadDim) + (p * HeadDim)
					kVec := l.KCache[kIdx : kIdx+HeadDim]
					scores[p] = DotProduct(qVec, kVec) * scale
				}

				// Softmax
				Softmax(scores)

				// Weighted sum of V
				outVec := attnOut[headIdx*HeadDim : (headIdx+1)*HeadDim]
				// Zero out (already zeroed by make)

				for p := 0; p <= pos; p++ {
					val := scores[p]
					vIdx := (kvHeadIdx * MaxSeqLen * HeadDim) + (p * HeadDim)
					vVec := l.VCache[vIdx : vIdx+HeadDim]
					for j := 0; j < HeadDim; j++ {
						outVec[j] += val * vVec[j]
					}
				}
			}(h)
		}
		wgAttn.Wait()

		// Output Projection
		finalAttn := make([]float32, t.HiddenDim)
		l.AttentionOut.ParallelMatVecBuffered(attnOut, finalAttn, lut)

		// Residual Add
		for j := range x {
			x[j] = residual[j] + finalAttn[j]
		}

		// --- MLP Block ---
		copy(residual, x) // Update residual

		// Norm
		RMSNorm(x, l.PostAttnNorm, normalized)

		// Determine intermediate dim from scale size
		intermediateDim := len(l.MLPGate.Scales)

		gate := make([]float32, intermediateDim)
		up := make([]float32, intermediateDim)

		// Gate and Up share one parallel phase.
		t.lut = MultiMatVec([]MatVecJob{
			{l.MLPGate, normalized, gate},
			{l.MLPUp, normalized, up},
		}, t.lut)
		lut = t.lut

		// Act (SiLU) and Multiply
		for j := range gate {
			gate[j] = SiLU(gate[j]) * up[j]
		}

		// Down
		down := make([]float32, t.HiddenDim)
		l.MLPDown.ParallelMatVecBuffered(gate, down, lut)

		// Residual Add
		for j := range x {
			x[j] = residual[j] + down[j]
		}
	}

	// 3. Final Norm
	finalHF := make([]float32, t.HiddenDim)
	RMSNorm(x, t.NormWeight, finalHF)

	return finalHF
}
