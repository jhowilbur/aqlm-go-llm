package qwen4

import (
	"fmt"
	"time"
)

// Speculative decoding with the MTP block: the block drafts tokens, the trunk checks them all in
// one Verify call, and the state keeps the accepted ones.

// ssmSnapBackend is implemented by backends that keep the linear-attention state on their device:
// they save it to, and restore it from, numbered slots there.
type ssmSnapBackend interface {
	// OwnsSSM reports whether layer il's state for s lives on the device.
	OwnsSSM(s *State, il int) bool
	SaveSSM(s *State, slot int)
	LoadSSM(s *State, slot int)
}

// checkpoint is the host part of a State after some token of a Verify batch.
type checkpoint struct {
	pos, nTok int
	kvLen     []int
	ssm, conv [][]float32 // the layers whose state is on the host
	ple       [][]float32
	h         []float32
}

func (m *Model) save(s *State, slot int) {
	for len(s.ckpts) <= slot {
		s.ckpts = append(s.ckpts, &checkpoint{})
	}
	cp := s.ckpts[slot]
	c := m.Config
	cp.pos, cp.nTok = s.Pos, len(s.tokens)
	cp.kvLen = cp.kvLen[:0]
	for il := 0; il < c.NLayer; il++ {
		cp.kvLen = append(cp.kvLen, len(s.k[il]))
	}
	sb, _ := m.Backend.(ssmSnapBackend)
	if cp.ssm == nil {
		cp.ssm = make([][]float32, c.NLayer)
		cp.conv = make([][]float32, c.NLayer)
	}
	for il := 0; il < c.NLayer; il++ {
		if !c.Recurrent[il] || (sb != nil && sb.OwnsSSM(s, il)) {
			continue
		}
		cp.ssm[il] = append(cp.ssm[il][:0], s.ssm[il]...)
		cp.conv[il] = append(cp.conv[il][:0], s.conv[il]...)
	}
	if sb != nil {
		sb.SaveSSM(s, slot)
	}
	if len(cp.ple) != len(s.pleHist) {
		cp.ple = make([][]float32, len(s.pleHist))
	}
	for i, row := range s.pleHist {
		cp.ple[i] = append(cp.ple[i][:0], row...)
	}
	cp.h = append(cp.h[:0], s.h...)
}

func (m *Model) restore(s *State, slot int) {
	cp := s.ckpts[slot]
	c := m.Config
	s.Pos = cp.pos
	s.tokens = s.tokens[:cp.nTok]
	for il := 0; il < c.NLayer; il++ {
		s.k[il] = s.k[il][:cp.kvLen[il]]
		s.truncKV(il, cp.kvLen[il]/(c.NHeadKV*c.HeadDim))
		s.v[il] = s.v[il][:cp.kvLen[il]]
	}
	sb, _ := m.Backend.(ssmSnapBackend)
	for il := 0; il < c.NLayer; il++ {
		if !c.Recurrent[il] || (sb != nil && sb.OwnsSSM(s, il)) {
			continue
		}
		copy(s.ssm[il], cp.ssm[il])
		copy(s.conv[il], cp.conv[il])
	}
	if sb != nil {
		sb.LoadSSM(s, slot)
	}
	for i := range s.pleHist {
		copy(s.pleHist[i], cp.ple[i])
	}
	copy(s.h, cp.h)
}

// Verify runs toks through the trunk at positions s.Pos, s.Pos+1, ... and returns, for each, the
// logits of the next token and the trunk residual (the MTP block's h). The buffers belong to s and
// stay valid until the next Verify. Call Keep afterwards to keep a prefix of toks.
func (m *Model) Verify(s *State, toks []int) (logits, hs [][]float32) {
	if m.canBatch(s, len(toks)) {
		m.forwardBatch(s, toks)
		return s.vLogits[:len(toks)], s.vH[:len(toks)]
	}
	if len(s.vLogits) < len(toks) {
		s.vLogits = append(s.vLogits, make([][]float32, len(toks)-len(s.vLogits))...)
		s.vH = append(s.vH, make([][]float32, len(toks)-len(s.vH))...)
	}
	for i, t := range toks {
		lg := m.Forward(s, t)
		s.vLogits[i] = append(s.vLogits[i][:0], lg...)
		s.vH[i] = append(s.vH[i][:0], s.h...)
		if i < len(toks)-1 {
			m.save(s, i)
		}
	}
	s.vN = len(toks)
	return s.vLogits[:len(toks)], s.vH[:len(toks)]
}

// Keep keeps the first k tokens of the last Verify call (1 <= k <= its length).
func (m *Model) Keep(s *State, k int) {
	if k < 1 || k > s.vN {
		panic(fmt.Sprintf("qwen4: Keep(%d) after a Verify of %d tokens", k, s.vN))
	}
	if k < s.vN {
		m.restore(s, k-1)
	}
	s.vN = 0
}

// Speculator generates greedily with MTP drafts. The output is the trunk's greedy output: a draft
// is kept only when it equals the trunk's own next token.
type Speculator struct {
	M      *Model
	X      *MTP
	S      *State
	MS     *MTPState
	Drafts int // draft tokens per verification (1 to 3)

	logits []float32 // the trunk's logits for the token after the last one fed
	Steps  int       // verifications so far
	Gen    int       // tokens generated so far

	TDraft, TVerify, TCatch time.Duration // time spent drafting, verifying and catching the MTP cache up
}

// Prefill feeds the prompt to the trunk and the MTP block.
func (sp *Speculator) Prefill(ids []int) {
	m, x, s, ms := sp.M, sp.X, sp.S, sp.MS
	var prevH []float32
	for _, id := range ids {
		pos := s.Pos
		lg := m.Forward(s, id)
		sp.logits = append(sp.logits[:0], lg...)
		if pos > 0 {
			m.MTPStep(x, ms, prevH, id, pos, false)
		}
		prevH = append(prevH[:0], s.h...)
	}
}

// Next generates one batch of tokens (at least one) and passes them to emit; it stops early when
// emit returns false and returns false then.
func (sp *Speculator) Next(emit func(tok int) bool) bool {
	m, x, s, ms := sp.M, sp.X, sp.S, sp.MS
	c := m.Config
	kvDim := c.NHeadKV * c.HeadDim
	nd := min(max(sp.Drafts, 1), 3)

	next := argmaxF(sp.logits)
	pos := s.Pos
	// drafts: (trunk h of pos-1, next) at pos -> d1, then (block h, d1) at pos+1 -> d2, ...
	t0 := time.Now()
	toks := []int{next}
	h := s.h
	for j := 0; j < nd; j++ {
		d := argmaxF(m.MTPStep(x, ms, h, toks[j], pos+j, true))
		toks = append(toks, d)
		h = ms.h
	}
	ms.Truncate(pos+1, kvDim) // only the entry at pos came from true inputs
	sp.Steps++
	t1 := time.Now()
	sp.TDraft += t1.Sub(t0)

	logits, hs := m.Verify(s, toks)
	k := 1 // tokens kept: next, then each draft that the trunk agrees with
	for k < len(toks) && argmaxF(logits[k-1]) == toks[k] {
		k++
	}
	m.Keep(s, k)
	sp.logits = append(sp.logits[:0], logits[k-1]...)
	t2 := time.Now()
	sp.TVerify += t2.Sub(t1)
	// the MTP cache catches up on the kept drafts with the trunk's h
	for j := 1; j < k; j++ {
		m.MTPStep(x, ms, hs[j-1], toks[j], pos+j, false)
	}
	sp.TCatch += time.Since(t2)
	for j := 0; j < k; j++ {
		sp.Gen++
		if !emit(toks[j]) {
			return false
		}
	}
	return true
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
