package qwen4

import "math"

// Replacement policy of the GPU expert caches, after llama.cpp's MoE cache (b13378, ClassLRU):
// each expert has a CRF (combined recency and frequency), its uses decayed with a half-life of
// crfHalfLife tokens and kept across evictions. Its class is floor(log2(CRF)) as of its last use.
// The victim is an empty slot, else the slot with the largest age/2^class among the experts the
// current token does not use: old experts go first, and each frequency class doubles the age an
// expert may reach before it is evicted.

const (
	crfHalfLife = 128.0 // tokens
	crfClasses  = 8     // classes 0..7: the CRF of an expert used every token tends to 1/(1-2^(-1/128)) ≈ 185
)

var crfDecay = math.Exp2(-1.0 / crfHalfLife)

// UploadMisses makes the experts that miss the GPU cache go to the GPU (copied into a slot, then
// computed there with the hits), as llama.cpp's MoE cache does. False computes them on the CPU.
var UploadMisses = true

type expStats struct {
	clock   int64     // tokens seen by the layer
	crf     []float32 // [NExpert]
	last    []int64   // [NExpert] clock at the last use, -1 if never used
	class   []int8    // [NExpert] floor(log2(crf)) as of the last use
	usedGen []int64   // [NExpert] clock of the token that uses it now
}

func newExpStats(nExpert int) *expStats {
	s := &expStats{crf: make([]float32, nExpert), last: make([]int64, nExpert),
		class: make([]int8, nExpert), usedGen: make([]int64, nExpert)}
	for i := range s.last {
		s.last[i] = -1
		s.usedGen[i] = -1
	}
	return s
}

// use records that the current token selects the experts in sel. Call once per token.
func (s *expStats) use(sel []int) {
	s.clock++
	t := s.clock
	for _, e := range sel {
		c := float64(s.crf[e])
		if l := s.last[e]; l >= 0 {
			c *= math.Pow(crfDecay, float64(t-l))
		}
		c++
		s.crf[e] = float32(c)
		s.last[e] = t
		cls := int(math.Floor(math.Log2(c)))
		s.class[e] = int8(min(max(cls, 0), crfClasses-1))
		s.usedGen[e] = t
	}
}

// victim returns the slot to evict: an empty one, else the largest age/2^class among the slots
// whose expert the current token does not use. -1 if every slot is in use by this token.
func (s *expStats) victim(expOf []int16) int { return s.victimKeep(expOf, nil) }

// victimKeep is victim, but it also passes over the experts with keep[e] > 0 (needed by later
// tokens of the same batch) while another slot can go.
func (s *expStats) victimKeep(expOf []int16, keep []int16) int {
	if keep != nil {
		if sl := s.victimKeep2(expOf, keep); sl >= 0 {
			return sl
		}
	}
	return s.victimKeep2(expOf, nil)
}

func (s *expStats) victimKeep2(expOf []int16, keep []int16) int {
	best, bestScore := -1, -1.0
	for sl, e := range expOf {
		if e < 0 {
			return sl
		}
		if s.usedGen[e] == s.clock || (keep != nil && keep[e] > 0) {
			continue
		}
		score := math.Ldexp(float64(s.clock-s.last[e]), -int(s.class[e]))
		if score > bestScore {
			best, bestScore = sl, score
		}
	}
	return best
}
