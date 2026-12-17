package qwen4

import (
	"fmt"

	"aqlm-inference/cuda"
	"aqlm-inference/gguf"
	"aqlm-inference/quant"
)

// MTP is the multi-token-prediction (nextn) block of Qwen4: one full-attention layer that reads
// the trunk's hyper-connection residual h of position p-1 and the embedding of token p, and
// predicts token p+1. Its output residual feeds the next draft step as h. It follows llama.cpp's
// graph_mtp (src/models/qwen4exp.cpp, b13378):
//
//	h_norm = RMS(h) over all HC*NEmbd values (one norm, not per stream)
//	e_norm = RMS(embed(token))
//	res[s] = eh_proj · [e_norm ; h_norm[s]]           for each stream s
//	res    = one trunk-style layer (hc mix, attention, hc combine, hc mix, MoE, hc combine)
//	logits = output · hc_head_mix(res)
//
// The token embedding and the output head are the trunk's (the unsloth MTP file repeats them).
type MTP struct {
	f        *gguf.File
	lw       layerWeights
	ehProj   *Mat
	enorm    []float32
	hnorm    []float32
	headNorm []float32
	headDown *Mat
	headUp   *Mat
	head     *Mat // the drafts' output head: the trunk's, cut to its first DraftVocab rows
}

// DraftVocab is how many of the vocabulary's first (most frequent) tokens a draft can be: the
// draft head scores only those, which costs a fraction of the full head. 0: the whole vocabulary.
// It changes only how often drafts are accepted, never the output. Measured on 3 prompts, 32768
// halved the draft time but lowered acceptance (2.53 to 2.37 tokens per verification): a net loss.
var DraftVocab = 0

// MTPState is the MTP block's own attention cache. Entry p holds the keys and values of the pair
// (h of p-1, token p).
type MTPState struct {
	s     *State
	h     []float32 // the block's output residual of the last step: the h of the next draft step
	xn    []float32
	ehIn  []float32
	eNorm []float32
}

// LoadMTP opens an MTP file (a qwen4exp GGUF that holds the nextn block, such as unsloth's
// mtp-Qwen4-35B-A3B-Q8_0.gguf) and checks that it matches the trunk.
func (m *Model) LoadMTP(path string) (*MTP, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	mc, err := loadConfig(f)
	if err != nil {
		f.Close()
		return nil, err
	}
	c := m.Config
	if mc.NEmbd != c.NEmbd || mc.HC != c.HC || mc.NExpert != c.NExpert || mc.NHead != c.NHead ||
		mc.NHeadKV != c.NHeadKV || mc.HeadDim != c.HeadDim || mc.NLayer != c.NLayer {
		f.Close()
		return nil, fmt.Errorf("qwen4: MTP file %s does not match the model", path)
	}
	l := &loader{f: f}
	hcDim := c.HC * c.NEmbd
	p := func(s string) string { return fmt.Sprintf("blk.%d.%s", c.NLayer, s) }
	x := &MTP{f: f}
	lw := &x.lw
	lw.hcAttnNorm = l.vec(p("hc_attn_norm.weight"), hcDim)
	lw.hcAttnDownInject = l.mat(p("hc_attn_down_inject.weight"), hcDim, c.HCLowRank+c.HC)
	lw.hcAttnUp = l.mat(p("hc_attn_up.weight"), c.HCLowRank, hcDim)
	lw.hcFFNNorm = l.vec(p("hc_ffn_norm.weight"), hcDim)
	lw.hcFFNDownInject = l.mat(p("hc_ffn_down_inject.weight"), hcDim, c.HCLowRank+c.HC)
	lw.hcFFNUp = l.mat(p("hc_ffn_up.weight"), c.HCLowRank, hcDim)
	lw.wq = l.mat(p("attn_q.weight"), c.NEmbd, 2*c.NHead*c.HeadDim)
	lw.wk = l.mat(p("attn_k.weight"), c.NEmbd, c.NHeadKV*c.HeadDim)
	lw.wv = l.mat(p("attn_v.weight"), c.NEmbd, c.NHeadKV*c.HeadDim)
	lw.wo = l.mat(p("attn_output.weight"), c.NHead*c.HeadDim, c.NEmbd)
	lw.qNorm = l.vec(p("attn_q_norm.weight"), c.HeadDim)
	lw.kNorm = l.vec(p("attn_k_norm.weight"), c.HeadDim)
	lw.gateInp = l.mat(p("ffn_gate_inp.weight"), c.NEmbd, c.NExpert)
	lw.gateExps = l.experts(p("ffn_gate_exps.weight"), c.NEmbd, c.NFFExp, c.NExpert)
	lw.upExps = l.experts(p("ffn_up_exps.weight"), c.NEmbd, c.NFFExp, c.NExpert)
	lw.downExps = l.experts(p("ffn_down_exps.weight"), c.NFFExp, c.NEmbd, c.NExpert)
	lw.gateInpShexp = l.vec(p("ffn_gate_inp_shexp.weight"), c.NEmbd)
	lw.gateShexp = l.mat(p("ffn_gate_shexp.weight"), c.NEmbd, c.NFFShexp)
	lw.upShexp = l.mat(p("ffn_up_shexp.weight"), c.NEmbd, c.NFFShexp)
	lw.downShexp = l.mat(p("ffn_down_shexp.weight"), c.NFFShexp, c.NEmbd)
	x.ehProj = l.mat(p("nextn.eh_proj.weight"), 2*c.NEmbd, c.NEmbd)
	x.enorm = l.vec(p("nextn.enorm.weight"), c.NEmbd)
	x.hnorm = l.vec(p("nextn.hnorm.weight"), hcDim)
	x.headNorm = l.vec(p("nextn.hc_head_norm.weight"), hcDim)
	x.headDown = l.mat(p("nextn.hc_head_down.weight"), hcDim, c.HCLowRank)
	x.headUp = l.mat(p("nextn.hc_head_up.weight"), c.HCLowRank, hcDim)
	if l.err != nil {
		f.Close()
		return nil, l.err
	}
	return x, nil
}

// Close unmaps the MTP file.
func (x *MTP) Close() error { return x.f.Close() }

// mats lists the MTP block's dense matrices, for uploading them to the GPU.
func (x *MTP) mats() []*Mat {
	lw := &x.lw
	return []*Mat{lw.hcAttnDownInject, lw.hcAttnUp, lw.hcFFNDownInject, lw.hcFFNUp, lw.wq, lw.wk, lw.wv, lw.wo,
		lw.gateShexp, lw.upShexp, lw.downShexp, x.ehProj, x.headDown, x.headUp}
}

// NewMTPState allocates an empty MTP cache.
func (m *Model) NewMTPState() *MTPState {
	c := m.Config
	hcDim := c.HC * c.NEmbd
	return &MTPState{
		s:     &State{k: make([][]float32, 1), v: make([][]float32, 1), scratch: newScratch(c)},
		h:     make([]float32, hcDim),
		xn:    make([]float32, hcDim),
		ehIn:  make([]float32, 2*c.NEmbd),
		eNorm: make([]float32, c.NEmbd),
	}
}

// Len is the number of positions in the MTP cache.
func (ms *MTPState) Len() int { return ms.s.Pos }

// Truncate drops the MTP cache entries from position pos on.
func (ms *MTPState) Truncate(pos int, kvDim int) {
	if pos < ms.s.Pos {
		ms.s.k[0] = ms.s.k[0][:pos*kvDim]
		ms.s.truncKV(0, pos)
		ms.s.v[0] = ms.s.v[0][:pos*kvDim]
		ms.s.Pos = pos
	}
}

// H is the MTP block's output residual of the last step.
func (ms *MTPState) H() []float32 { return ms.h }

// Step runs the MTP block on (h, token) at position pos, which must be ms.Len() (the cache is
// filled position by position; use Truncate to go back). It stores the output residual (see H)
// and, if wantLogits, returns the logits of the predicted next token (a buffer of ms).
func (m *Model) MTPStep(x *MTP, ms *MTPState, h []float32, token, pos int, wantLogits bool) []float32 {
	c := m.Config
	n := c.NEmbd
	w := m.w
	s := ms.s
	sc := s.scratch
	lw := &x.lw
	if pos > s.Pos {
		// a gap (the first positions of a prompt are skipped): keep the positions aligned with zero entries
		kvDim := c.NHeadKV * c.HeadDim
		for s.Pos < pos {
			s.k[0] = append(s.k[0], make([]float32, kvDim)...)
			s.v[0] = append(s.v[0], make([]float32, kvDim)...)
			s.Pos++
		}
	}
	if pos != s.Pos {
		panic(fmt.Sprintf("qwen4: MTP step at position %d, cache holds %d", pos, s.Pos))
	}

	// h_norm over the whole residual, e_norm of the token embedding
	copy(ms.xn, h)
	rmsNormInPlace(ms.xn, x.hnorm, c.Eps)
	quant.DequantRow(w.tokEmbd.Type, w.tokEmbd.Row(token), ms.eNorm)
	rmsNormInPlace(ms.eNorm, x.enorm, c.Eps)
	copy(ms.ehIn[:n], ms.eNorm)
	for st := 0; st < c.HC; st++ {
		copy(ms.ehIn[n:], ms.xn[st*n:(st+1)*n])
		m.Backend.MatVec(x.ehProj, ms.ehIn, sc.res[st*n:(st+1)*n])
	}

	inject := m.hcMix(sc, sc.res, lw.hcAttnNorm, lw.hcAttnDownInject, lw.hcAttnUp, sc.cur)
	m.fullAttn(s, 0, lw, sc.cur, sc.out)
	hcCombine(sc.res, sc.out, inject, n)
	inject = m.hcMix(sc, sc.res, lw.hcFFNNorm, lw.hcFFNDownInject, lw.hcFFNUp, sc.cur)
	m.ffn(sc, lw, sc.cur, sc.out)
	hcCombine(sc.res, sc.out, inject, n)
	copy(ms.h, sc.res)
	s.Pos++
	if !wantLogits {
		return nil
	}
	m.hcMixNoInject(sc, sc.res, x.headNorm, x.headDown, x.headUp, sc.cur)
	head := x.draftHead(w.output)
	if len(sc.logits) != head.Rows {
		sc.logits = make([]float32, head.Rows)
	}
	m.Backend.MatVec(head, sc.cur, sc.logits)
	return sc.logits
}

// UploadMTP puts the MTP block's dense matrices and router on the GPU (its experts stay on the CPU).
func (g *GPUBackend) UploadMTP(x *MTP) error {
	for _, mat := range x.mats() {
		if g.mats[mat] != nil || mat.Cols%cuda.Q8Block != 0 {
			continue
		}
		gm, err := uploadQ8(g.Dev, mat)
		if err != nil && g.makeRoom(int64(mat.Rows*mat.Cols)*5/4) {
			gm, err = uploadQ8(g.Dev, mat)
		}
		if err != nil {
			return fmt.Errorf("upload %s: %w", mat.Name, err)
		}
		g.mats[mat] = gm
		g.Bytes += int64(mat.Rows*mat.Cols) + int64(mat.Rows*mat.Cols/cuda.Q8Block*4)
	}
	if out := g.model.w.output; g.mats[out] != nil {
		g.mats[x.draftHead(out)] = g.mats[out] // its rows are a prefix of the full head's
	}
	if err := g.mtpExperts(x); err != nil {
		return err
	}
	if r := x.lw.gateInp; r != nil && r.Type == quant.F32 && g.mats[r] == nil {
		b, err := g.alloc(len(r.Data))
		if err != nil {
			return err
		}
		if err := cuda.Upload(g.Dev, b, 0, r.Data); err != nil {
			return err
		}
		g.mats[r] = &gpuMat{f32: b}
		g.Bytes += int64(len(r.Data))
	}
	return nil
}

// MTPExpertSlots is the size of the MTP block's expert cache on the GPU (0: none, the experts stay
// on the CPU).
var MTPExpertSlots = 64

// mtpExperts gives the MTP block's Q8_0 experts a cache on the GPU, run by the trunk's MoE path.
func (g *GPUBackend) mtpExperts(x *MTP) error {
	lw := &x.lw
	if MTPExpertSlots <= 0 || g.siluFn == nil || g.iq == nil || g.iq[lw] != nil {
		return nil
	}
	if lw.gateExps.Type != quant.Q8_0 || lw.upExps.Type != quant.Q8_0 || lw.downExps.Type != quant.Q8_0 {
		return nil
	}
	if g.mats[lw.gateShexp] == nil || g.mats[lw.upShexp] == nil || g.mats[lw.downShexp] == nil {
		return nil
	}
	c := g.model.Config
	slots := min(MTPExpertSlots, c.NExpert)
	ge := &gpuExperts{gt: cuda.Q80, ut: cuda.Q80, dt: cuda.Q80,
		gs: uint64(lw.gateExps.perExpt), us: uint64(lw.upExps.perExpt), ds: uint64(lw.downExps.perExpt),
		slotOf: make([]int16, c.NExpert), expOf: make([]int16, slots), stats: newExpStats(c.NExpert)}
	for i := range ge.slotOf {
		ge.slotOf[i] = -1
	}
	for i := range ge.expOf {
		ge.expOf[i] = -1
	}
	per := lw.gateExps.perExpt + lw.upExps.perExpt + lw.downExps.perExpt
	var err error
	if ge.gate, err = g.alloc(slots * lw.gateExps.perExpt); err != nil {
		return err
	}
	if ge.up, err = g.alloc(slots * lw.upExps.perExpt); err != nil {
		g.Dev.Free(ge.gate)
		return err
	}
	if ge.down, err = g.alloc(slots * lw.downExps.perExpt); err != nil {
		g.Dev.Free(ge.gate)
		g.Dev.Free(ge.up)
		return err
	}
	if ge.stage, err = g.Dev.AllocHost(8 * per); err != nil {
		g.Dev.Free(ge.gate)
		g.Dev.Free(ge.up)
		g.Dev.Free(ge.down)
		return err
	}
	g.iq[lw] = ge
	g.Bytes += int64(slots) * int64(per)
	return nil
}

// draftHead returns the output head the drafts use (see DraftVocab).
func (x *MTP) draftHead(output *Mat) *Mat {
	if DraftVocab <= 0 || DraftVocab >= output.Rows {
		return output
	}
	if x.head == nil || x.head.Rows != DraftVocab {
		h := *output
		h.Name += " (draft)"
		h.Rows = DraftVocab
		h.Data = output.Data[:DraftVocab*quant.RowBytes(output.Type, output.Cols)]
		x.head = &h
	}
	return x.head
}
