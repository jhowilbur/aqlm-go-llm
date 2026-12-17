package qwen4

import (
	"sync"
	"time"

	"aqlm-inference/quant"
)

// batchBackend runs one step of the model for several consecutive tokens with one host round trip
// (GPUBackend; see gpu_batch.go). Each method returns false, doing nothing, when it cannot run
// the step on the device.
type batchBackend interface {
	MatVecsBatch(mats []*Mat, xs [][]float32, outs [][][]float32) bool
	HCMixBatch(xns [][]float32, down, up *Mat, lowRank int, inv float32, mixed, inj [][]float32) bool
	LinearAttnBatch(s *State, il int, lw *layerWeights, xs, outs [][]float32, snap bool) bool
	MoEBatch(lw *layerWeights, sels [][]int, xs, ys [][]float32) bool
}

// batchScratch holds per-token buffers of ForwardBatch.
type batchScratch struct {
	res, xn        [][]float32 // [HC*NEmbd]
	cur, out       [][]float32 // [NEmbd]
	inj            [][]float32 // [HC]
	q, k, v        [][]float32
	attn           [][]float32
	router         [][]float32
	moeY           [][]float32
	pleEmb         [][]float32
	pleKey, pleVal [][]float32
	sels           [][]int
}

func newBatchScratch(c Config, b int) *batchScratch {
	hcDim := c.HC * c.NEmbd
	mk := func(n int) [][]float32 {
		r := make([][]float32, b)
		for i := range r {
			r[i] = make([]float32, n)
		}
		return r
	}
	return &batchScratch{
		res: mk(hcDim), xn: mk(hcDim), cur: mk(c.NEmbd), out: mk(c.NEmbd), inj: mk(c.HC),
		q: mk(2 * c.NHead * c.HeadDim), k: mk(c.NHeadKV * c.HeadDim), v: mk(c.NHeadKV * c.HeadDim),
		attn: mk(c.NHead * c.HeadDim), router: mk(c.NExpert), moeY: mk((c.NExpertUsed + 1) * c.NEmbd),
		pleEmb: mk(c.PLEHeads * c.PLEHeadDim), pleKey: mk(hcDim), pleVal: mk(c.NEmbd),
		sels: make([][]int, b),
	}
}

// BatchVerify lets Verify run its tokens as one batch (ForwardBatch) when the backend can.
var BatchVerify = true

// canBatch reports whether ForwardBatch can run b tokens of s on this backend.
func (m *Model) canBatch(s *State, b int) bool {
	if _, ok := m.Backend.(batchBackend); !ok || !BatchVerify || b < 2 || b > MaxBatch {
		return false
	}
	sb, ok := m.Backend.(ssmSnapBackend)
	if !ok {
		return false
	}
	for il := 0; il < m.Config.NLayer; il++ {
		if m.Config.Recurrent[il] && !sb.OwnsSSM(s, il) {
			return false
		}
	}
	return true
}

// matVecs computes outs[j][i] = mats[i]·xs[j], batched on the device when it can be.
func (m *Model) matVecs(mats []*Mat, xs [][]float32, outs [][][]float32) {
	if bb, ok := m.Backend.(batchBackend); ok && bb.MatVecsBatch(mats, xs, outs) {
		return
	}
	for j, x := range xs {
		for i, mt := range mats {
			m.Backend.MatVec(mt, x, outs[j][i])
		}
	}
}

// hcMixBatch is hcMix for every token of the batch: res[j] -> mixed[j], with the injection
// logits written to inj[j] (nil: the final mixer, which has none).
func (m *Model) hcMixBatch(s *State, bs *batchScratch, b int, wNorm []float32, down, up *Mat, mixed, inj [][]float32) {
	c := m.Config
	hcDim := c.HC * c.NEmbd
	inv := 1 / float32(c.HC)
	for j := 0; j < b; j++ {
		groupedRMSNorm(bs.res[j], wNorm, bs.xn[j][:hcDim], c.NEmbd, c.Eps)
	}
	if bb, ok := m.Backend.(batchBackend); ok && bb.HCMixBatch(bs.xn[:b], down, up, c.HCLowRank, inv, mixed[:b], inj) {
		return
	}
	// one token at a time through the scalar path (which renormalizes from res)
	sc := s.scratch
	for j := 0; j < b; j++ {
		if inj != nil {
			copy(inj[j], m.hcMix(sc, bs.res[j], wNorm, down, up, mixed[j]))
		} else {
			m.hcMixNoInject(sc, bs.res[j], wNorm, down, up, mixed[j])
		}
	}
}

// forwardBatch runs toks through the trunk at positions s.Pos, s.Pos+1, ... like that many Forward
// calls, but each step of each layer runs for all tokens in one device round trip. It writes each
// token's logits and residual into s.vLogits and s.vH, and saves the state after every token but
// the last into checkpoint slots 0, 1, ... (for Keep). Use it only when canBatch.
func (m *Model) forwardBatch(s *State, toks []int) { m.forwardBatchMode(s, toks, false) }

// forwardBatchMode is forwardBatch; with pre (prompt prefill) it saves no checkpoints or SSM
// snapshots, computes the logits of the last token only (into s.vLogits[0]) and leaves nothing
// for Keep.
func (m *Model) forwardBatchMode(s *State, toks []int, pre bool) {
	c := m.Config
	w := m.w
	n := c.NEmbd
	hcDim := c.HC * n
	b := len(toks)
	if s.bsc == nil {
		s.bsc = newBatchScratch(c, MaxBatch)
	}
	bs := s.bsc
	kvDim := c.NHeadKV * c.HeadDim

	pos0 := s.Pos
	nTok0 := len(s.tokens)
	kv0 := make([]int, c.NLayer)
	for il := range kv0 {
		kv0[il] = len(s.k[il])
	}
	s.tokens = append(s.tokens, toks...)

	for j, t := range toks {
		quant.DequantRow(w.tokEmbd.Type, w.tokEmbd.Row(t), s.scratch.embRow)
		for h := 0; h < c.HC; h++ {
			copy(bs.res[j][h*n:(h+1)*n], s.scratch.embRow)
		}
	}
	var pleWG sync.WaitGroup
	if c.PLELayer >= 0 {
		for j := 0; j < b; j++ {
			pleWG.Add(1)
			go func() {
				defer pleWG.Done()
				m.pleGatherInto(s.tokens[:nTok0+j+1], bs.pleEmb[j])
			}()
		}
	}

	// host checkpoints of the tokens but the last; the device SSM state is snapshotted by
	// LinearAttnBatch into the same slots
	for j := 0; j < b-1 && !pre; j++ {
		for len(s.ckpts) <= j {
			s.ckpts = append(s.ckpts, &checkpoint{})
		}
		cp := s.ckpts[j]
		cp.pos, cp.nTok = pos0+j+1, nTok0+j+1
		cp.kvLen = cp.kvLen[:0]
		for il := 0; il < c.NLayer; il++ {
			l := kv0[il]
			if !c.Recurrent[il] {
				l += (j + 1) * kvDim
			}
			cp.kvLen = append(cp.kvLen, l)
		}
		if len(cp.ple) != len(s.pleHist) {
			cp.ple = make([][]float32, len(s.pleHist))
		}
	}

	bb := m.Backend.(batchBackend)
	tm := Timing
	var last time.Time
	if tm != nil {
		last = time.Now()
		tm.Tokens += b
	}
	outs3 := func(xs ...[][]float32) [][][]float32 {
		r := make([][][]float32, b)
		for j := range r {
			r[j] = make([][]float32, len(xs))
			for i, x := range xs {
				r[j][i] = x[j]
			}
		}
		return r
	}
	for il := 0; il < c.NLayer; il++ {
		lw := &w.layers[il]
		if il == c.PLELayer {
			pleWG.Wait()
			m.matVecs([]*Mat{lw.pleKey, lw.pleValue}, bs.pleEmb[:b], outs3(bs.pleKey, bs.pleVal))
			for j := 0; j < b; j++ {
				m.pleApply(s, lw, bs.res[j], bs.pleKey[j], bs.pleVal[j])
				if j < b-1 && !pre {
					cp := s.ckpts[j]
					for i, row := range s.pleHist {
						cp.ple[i] = append(cp.ple[i][:0], row...)
					}
				}
			}
			if tm != nil {
				tick(&tm.PLE, &last)
			}
		}

		m.hcMixBatch(s, bs, b, lw.hcAttnNorm, lw.hcAttnDownInject, lw.hcAttnUp, bs.cur, bs.inj)
		if tm != nil {
			tick(&tm.HCMix, &last)
		}
		if c.Recurrent[il] {
			if !bb.LinearAttnBatch(s, il, lw, bs.cur[:b], bs.out[:b], !pre) {
				panic("qwen4: ForwardBatch: linear attention not on the device")
			}
			if tm != nil {
				tick(&tm.LinAttn, &last)
			}
		} else {
			m.fullAttnBatch(s, il, lw, b, pos0)
			if tm != nil {
				tick(&tm.Attn, &last)
			}
		}
		for j := 0; j < b; j++ {
			hcCombine(bs.res[j], bs.out[j], bs.inj[j], n)
		}

		m.hcMixBatch(s, bs, b, lw.hcFFNNorm, lw.hcFFNDownInject, lw.hcFFNUp, bs.cur, bs.inj)
		if tm != nil {
			tick(&tm.HCMix, &last)
		}
		m.ffnBatch(s, lw, b)
		for j := 0; j < b; j++ {
			hcCombine(bs.res[j], bs.out[j], bs.inj[j], n)
		}
		if tm != nil {
			tick(&tm.FFN, &last)
		}
	}

	if s.h == nil {
		s.h = make([]float32, hcDim)
	}
	if pre {
		copy(s.h, bs.res[b-1])
		// the head for the last token only: move it to slot 0
		bs.res[0], bs.res[b-1] = bs.res[b-1], bs.res[0]
		m.hcMixBatch(s, bs, 1, w.hcHeadNorm, w.hcHeadDown, w.hcHeadUp, bs.cur, nil)
		if len(s.vLogits) == 0 {
			s.vLogits = append(s.vLogits, nil)
		}
		if len(s.vLogits[0]) != w.output.Rows {
			s.vLogits[0] = make([]float32, w.output.Rows)
		}
		m.matVecs([]*Mat{w.output}, bs.cur[:1], [][][]float32{{s.vLogits[0]}})
		if tm != nil {
			tick(&tm.Head, &last)
		}
		s.Pos += b
		s.vN = 0
		return
	}
	if len(s.vLogits) < b {
		s.vLogits = append(s.vLogits, make([][]float32, b-len(s.vLogits))...)
		s.vH = append(s.vH, make([][]float32, b-len(s.vH))...)
	}
	for j := 0; j < b; j++ {
		s.vH[j] = append(s.vH[j][:0], bs.res[j][:hcDim]...)
		if j < b-1 {
			s.ckpts[j].h = append(s.ckpts[j].h[:0], bs.res[j][:hcDim]...)
		}
	}
	if s.h == nil {
		s.h = make([]float32, hcDim)
	}
	copy(s.h, bs.res[b-1])

	m.hcMixBatch(s, bs, b, w.hcHeadNorm, w.hcHeadDown, w.hcHeadUp, bs.cur, nil)
	for j := 0; j < b; j++ {
		if len(s.vLogits[j]) != w.output.Rows {
			s.vLogits[j] = make([]float32, w.output.Rows)
		}
	}
	lg := make([][][]float32, b)
	for j := range lg {
		lg[j] = [][]float32{s.vLogits[j]}
	}
	m.matVecs([]*Mat{w.output}, bs.cur[:b], lg)
	if tm != nil {
		tick(&tm.Head, &last)
	}
	s.Pos += b
	s.vN = b
}

// fullAttnBatch is fullAttn for the tokens of the batch at positions pos0, pos0+1, ...: every token
// attends to the cache plus the batch tokens up to itself.
func (m *Model) fullAttnBatch(s *State, il int, lw *layerWeights, b, pos0 int) {
	c := m.Config
	bs := s.bsc
	D := c.HeadDim
	outs := make([][][]float32, b)
	for j := range outs {
		outs[j] = [][]float32{bs.q[j], bs.k[j], bs.v[j]}
	}
	m.matVecs([]*Mat{lw.wq, lw.wk, lw.wv}, bs.cur[:b], outs)
	for j := 0; j < b; j++ {
		pos := pos0 + j
		q := bs.q[j]
		for h := 0; h < c.NHead; h++ {
			qh := q[h*2*D : h*2*D+D]
			rmsNormInPlace(qh, lw.qNorm, c.Eps)
			rope(qh, pos, c.RopeDims, c.RopeBase)
		}
		k := bs.k[j]
		for h := 0; h < c.NHeadKV; h++ {
			kh := k[h*D : (h+1)*D]
			rmsNormInPlace(kh, lw.kNorm, c.Eps)
			rope(kh, pos, c.RopeDims, c.RopeBase)
		}
		s.k[il] = append(s.k[il], k...)
		s.v[il] = append(s.v[il], bs.v[j]...)
	}
	if ab, ok := m.Backend.(attnBackend); !ok || !ab.Attend(s, il, bs.q[:b], s.k[il], s.v[il], pos0, bs.attn[:b]) {
		for j := 0; j < b; j++ {
			m.attend(bs.q[j], s.k[il], s.v[il], pos0+j+1, bs.attn[j])
		}
	}
	wo := make([][][]float32, b)
	for j := range wo {
		wo[j] = [][]float32{bs.out[j]}
	}
	m.matVecs([]*Mat{lw.wo}, bs.attn[:b], wo)
}

// ffnBatch is ffn for every token of the batch: bs.cur[j] -> bs.out[j].
func (m *Model) ffnBatch(s *State, lw *layerWeights, b int) {
	c := m.Config
	bs := s.bsc
	n := c.NEmbd
	bb, _ := m.Backend.(batchBackend)
	rt := make([][][]float32, b)
	for j := range rt {
		rt[j] = [][]float32{bs.router[j]}
	}
	m.matVecs([]*Mat{lw.gateInp}, bs.cur[:b], rt)
	for j := 0; j < b; j++ {
		softmaxInPlace(bs.router[j])
		bs.sels[j] = topK(bs.router[j], c.NExpertUsed)
	}
	if bb == nil || !bb.MoEBatch(lw, bs.sels[:b], bs.cur[:b], bs.moeY[:b]) {
		for j := 0; j < b; j++ {
			m.ffn(s.scratch, lw, bs.cur[j], bs.out[j])
		}
		return
	}
	for j := 0; j < b; j++ {
		x, out, sel, router := bs.cur[j], bs.out[j], bs.sels[j], bs.router[j]
		var wsum float32
		for _, e := range sel {
			wsum += router[e]
		}
		shared := sigmoid(dot(lw.gateInpShexp, x))
		ys := bs.moeY[j]
		sh := ys[len(sel)*n:]
		for r := 0; r < n; r++ {
			out[r] = shared * sh[r]
		}
		for i, e := range sel {
			axpy(router[e]/wsum, ys[i*n:(i+1)*n], out)
		}
	}
}

// PrefillBatch is the most prompt tokens Prefill runs in one batch (at most MaxBatch).
var PrefillBatch = MaxBatch

// Prefill feeds ids to s like a Forward call per token, but runs them MaxBatch at a time through
// the batched path when the backend can (canBatch), so each weight matrix is read once per batch.
// It returns the logits of the token after the last id (valid until the next call on s).
func (m *Model) Prefill(s *State, ids []int) []float32 {
	var lg []float32
	for i := 0; i < len(ids); {
		b := min(PrefillBatch, MaxBatch, len(ids)-i)
		if b >= 2 && m.canBatch(s, b) {
			m.forwardBatchMode(s, ids[i:i+b], true)
			lg = s.vLogits[0]
		} else {
			b = 1
			lg = m.Forward(s, ids[i])
		}
		i += b
	}
	return lg
}
