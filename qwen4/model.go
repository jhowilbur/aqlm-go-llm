package qwen4

import (
	"fmt"
	"math"
	"sort"
	"sync"
	"sync/atomic"
	"time"

	"aqlm-inference/gguf"
	"aqlm-inference/quant"
)

// Backend computes matrix-vector products. The CPU backend uses package quant; a GPU backend can
// replace it for the matrices it holds.
type Backend interface {
	// MatVec computes out = m * x (len(x) == m.Cols, len(out) == m.Rows).
	MatVec(m *Mat, x, out []float32)
}

// moeBackend is implemented by backends that can run MoE layers on their own device.
type moeBackend interface {
	// MoE runs the shared expert and the selected experts the device holds. While the device
	// works it calls cpu with the selected experts it does not hold (possibly none). On return,
	// for every i with onDev[i], ys[i*n:(i+1)*n] = down(silu(gate x) * up x) of expert sel[i],
	// and ys[len(sel)*n:] is the unweighted shared expert. It returns false, doing nothing and
	// without calling cpu, when it cannot run this layer.
	MoE(lw *layerWeights, sel []int, x, ys []float32, onDev []bool, cpu func(miss []int)) bool
}

// CPUBackend runs everything with the pure-Go quant kernels.
type CPUBackend struct{}

// MatVec implements Backend.
func (CPUBackend) MatVec(m *Mat, x, out []float32) {
	quant.MatVec(m.Type, m.Data, m.Rows, m.Cols, x, out)
}

// Model is a loaded Qwen4 model.
type Model struct {
	Config  Config
	File    *gguf.File
	Backend Backend
	w       *weights

	prefaulted chan struct{} // closed when prefaultExperts is done
	closing    atomic.Bool
}

// Load opens a GGUF file (the first part of a split model is enough) and maps its weights.
func Load(path string) (*Model, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	if arch, _ := f.String("general.architecture"); arch != "qwen4exp" {
		f.Close()
		return nil, fmt.Errorf("qwen4: architecture %q, want qwen4exp", arch)
	}
	c, err := loadConfig(f)
	if err != nil {
		f.Close()
		return nil, err
	}
	w, err := loadWeights(f, c)
	if err != nil {
		f.Close()
		return nil, err
	}
	c.NVocab = w.output.Rows
	m := &Model{Config: c, File: f, Backend: CPUBackend{}, w: w}
	if PrefaultExperts {
		m.prefaulted = make(chan struct{})
		go m.prefaultExperts()
	}
	return m, nil
}

// PrefaultExperts makes Load map the routed experts' pages in the background, so the first copy
// or read of each expert does not take a page fault per 4 KiB (5x slower than a mapped copy).
// The pages are the file's cached pages: this takes page tables, not more memory.
var PrefaultExperts = true

func (m *Model) prefaultExperts() {
	defer close(m.prefaulted)
	for il := range m.w.layers {
		if m.closing.Load() {
			return
		}
		lw := &m.w.layers[il]
		for _, x := range []*Experts{lw.gateExps, lw.upExps, lw.downExps} {
			if x != nil {
				if gguf.Populate(x.Data) != nil {
					return // an older kernel: the pages fault in on first use, as before
				}
			}
		}
	}
}

// Close unmaps the model file.
func (m *Model) Close() error {
	if m.prefaulted != nil {
		m.closing.Store(true)
		<-m.prefaulted
	}
	return m.File.Close()
}

// State is the per-sequence cache: attention KV, linear-attention recurrent and conv states,
// the PLE conv history and the token history the PLE hash needs.
type State struct {
	Pos    int
	tokens []int

	k, v [][]float32 // per layer: [pos][NHeadKV*HeadDim]

	ssm     [][]float32 // per layer: [DtRank][S][S], stored as M[j][i] = S[i][j]
	conv    [][]float32 // per layer: [kernel-1][channels], oldest first
	pleHist [][]float32 // [(kernel-1)*ngram][hcDim], oldest first
	h       []float32   // the residual streams after the last layer of the last token (the MTP block's input)

	ckpts       []*checkpoint // the state after each token of the last Verify batch but its last
	vLogits, vH [][]float32
	vN          int
	bsc         *batchScratch
	gpuSSM      *gpuSSMState // the device copy of the linear-attention state (GPUBackend)
	gpuKV       *gpuKVState  // the device copy of the full-attention cache (GPUBackend)
	scratch     *scratch
}

// H is the trunk's residual after the last layer of the last token: the MTP block's h input.
func (s *State) H() []float32 { return s.h }

// NewState allocates an empty cache.
func (m *Model) NewState() *State {
	c := m.Config
	s := &State{
		k:    make([][]float32, c.NLayer),
		v:    make([][]float32, c.NLayer),
		ssm:  make([][]float32, c.NLayer),
		conv: make([][]float32, c.NLayer),
	}
	convCh := 2*c.SSMState*c.SSMGroups + c.SSMState*c.SSMDtRank
	for il := 0; il < c.NLayer; il++ {
		if c.Recurrent[il] {
			s.ssm[il] = make([]float32, c.SSMDtRank*c.SSMState*c.SSMState)
			s.conv[il] = make([]float32, (c.SSMConv-1)*convCh)
		}
	}
	if c.PLELayer >= 0 {
		hist := (c.PLEConv - 1) * c.PLENgram
		s.pleHist = make([][]float32, hist)
		for i := range s.pleHist {
			s.pleHist[i] = make([]float32, c.HC*c.NEmbd)
		}
	}
	s.scratch = newScratch(c)
	return s
}

type scratch struct {
	pleWG    sync.WaitGroup // the background PLE row lookup of the current token
	res      []float32      // [HC][NEmbd] residual streams
	xn       []float32      // [HC*NEmbd]
	loInj    []float32
	gate     []float32
	cur      []float32
	out      []float32
	qkvz     []float32
	ba       []float32
	convOut  []float32
	attnOut  []float32
	q, k, v  []float32
	scores   []float32
	logits   []float32
	router   []float32
	ffG, ffU []float32
	ffOut    []float32
	pleEmb   []float32
	pleKey   []float32
	pleVal   []float32
	pleGated []float32
	embRow   []float32
	act      []float32
	actUp    []float32
	shG, shU []float32
	shF      []float32
	shOut    []float32
	moeY     []float32 // [NExpertUsed+1][NEmbd]: per-slot expert outputs, then the shared expert
	wts      []float32
	onDev    []bool
	xq       quant.Q8K // x quantized for the integer expert kernels
	actQ     quant.Q8K
}

func newScratch(c Config) *scratch {
	hcDim := c.HC * c.NEmbd
	convCh := 2*c.SSMState*c.SSMGroups + c.SSMState*c.SSMDtRank
	valDim := c.SSMState * c.SSMDtRank
	attnQ := 2 * c.NHead * c.HeadDim
	maxFF := c.NFFExp
	if c.NFFShexp > maxFF {
		maxFF = c.NFFShexp
	}
	return &scratch{
		res:      make([]float32, hcDim),
		xn:       make([]float32, hcDim),
		loInj:    make([]float32, c.HCLowRank+c.HC),
		gate:     make([]float32, hcDim),
		cur:      make([]float32, c.NEmbd),
		out:      make([]float32, c.NEmbd),
		qkvz:     make([]float32, convCh+valDim),
		ba:       make([]float32, 2*c.SSMDtRank),
		convOut:  make([]float32, convCh),
		attnOut:  make([]float32, max(valDim, c.NHead*c.HeadDim)),
		q:        make([]float32, attnQ),
		k:        make([]float32, c.NHeadKV*c.HeadDim),
		v:        make([]float32, c.NHeadKV*c.HeadDim),
		router:   make([]float32, c.NExpert),
		ffG:      make([]float32, maxFF),
		ffU:      make([]float32, maxFF),
		ffOut:    make([]float32, c.NEmbd),
		pleEmb:   make([]float32, c.PLEHeads*c.PLEHeadDim),
		pleKey:   make([]float32, hcDim),
		pleVal:   make([]float32, c.NEmbd),
		pleGated: make([]float32, hcDim),
		embRow:   make([]float32, c.NEmbd),
		act:      make([]float32, c.NExpertUsed*c.NFFExp),
		actUp:    make([]float32, c.NExpertUsed*c.NFFExp),
		shG:      make([]float32, maxFF),
		shU:      make([]float32, maxFF),
		shF:      make([]float32, c.NEmbd),
		shOut:    make([]float32, c.NEmbd),
		moeY:     make([]float32, (c.NExpertUsed+1)*c.NEmbd),
		wts:      make([]float32, c.NExpertUsed),
		onDev:    make([]bool, c.NExpertUsed),
	}
}

// Forward runs one token through the model at position s.Pos and returns the logits
// (a buffer owned by the state, valid until the next call).
// Debug, when set, receives named intermediate vectors (for comparing against llama.cpp dumps).
var Debug func(name string, il int, v []float32)

func dbg(name string, il int, v []float32) {
	if Debug != nil {
		Debug(name, il, v)
	}
}

// traceBlock, when set (tests only), sees each layer's mixed attention input (ffn=false) and mixed
// FFN input (ffn=true) during Forward. x is scratch: copy it to keep it.
var traceBlock func(il int, ffn bool, x []float32)

func (m *Model) Forward(s *State, token int) []float32 {
	c := m.Config
	w := m.w
	sc := s.scratch
	be := m.Backend
	n := c.NEmbd

	s.tokens = append(s.tokens, token)

	// embedding, copied into every hyper-connection stream
	quant.DequantRow(w.tokEmbd.Type, w.tokEmbd.Row(token), sc.embRow)
	for h := 0; h < c.HC; h++ {
		copy(sc.res[h*n:(h+1)*n], sc.embRow)
	}

	if c.PLELayer >= 0 {
		sc.pleWG.Add(1)
		go func() {
			defer sc.pleWG.Done()
			m.pleGather(s)
		}()
	}

	tm := Timing
	var last time.Time
	if tm != nil {
		last = time.Now()
		tm.Tokens++
	}
	for il := 0; il < c.NLayer; il++ {
		lw := &w.layers[il]
		if il == c.PLELayer {
			m.ple(s, lw)
			if tm != nil {
				tick(&tm.PLE, &last)
			}
		}

		inject := m.hcMix(sc, sc.res, lw.hcAttnNorm, lw.hcAttnDownInject, lw.hcAttnUp, sc.cur)
		dbg("hc_mixed_attn", il, sc.cur)
		if traceBlock != nil {
			traceBlock(il, false, sc.cur)
		}
		if tm != nil {
			tick(&tm.HCMix, &last)
		}
		if c.Recurrent[il] {
			m.linearAttn(s, il, lw, sc.cur, sc.out)
			if tm != nil {
				tick(&tm.LinAttn, &last)
			}
		} else {
			m.fullAttn(s, il, lw, sc.cur, sc.out)
			if tm != nil {
				tick(&tm.Attn, &last)
			}
		}
		dbg("attn_out", il, sc.out)
		hcCombine(sc.res, sc.out, inject, n)

		inject = m.hcMix(sc, sc.res, lw.hcFFNNorm, lw.hcFFNDownInject, lw.hcFFNUp, sc.cur)
		dbg("hc_mixed_ffn", il, sc.cur)
		if traceBlock != nil {
			traceBlock(il, true, sc.cur)
		}
		if tm != nil {
			tick(&tm.HCMix, &last)
		}
		pf, _ := be.(prefetcher)
		if pf != nil && il+1 < c.NLayer {
			pf.PrefetchNext(&w.layers[il+1])
		}
		m.ffn(sc, lw, sc.cur, sc.out)
		if pf != nil {
			pf.PrefetchNext(nil)
		}
		dbg("ffn_out", il, sc.out)
		hcCombine(sc.res, sc.out, inject, n)
		dbg("l_last", il, sc.res)
		if tm != nil {
			tick(&tm.FFN, &last)
		}
	}

	if s.h == nil {
		s.h = make([]float32, len(sc.res))
	}
	copy(s.h, sc.res)

	// the final mixer is the output norm
	m.hcMixNoInject(sc, sc.res, w.hcHeadNorm, w.hcHeadDown, w.hcHeadUp, sc.cur)
	dbg("result_norm", -1, sc.cur)
	if sc.logits == nil {
		sc.logits = make([]float32, w.output.Rows)
	}
	be.MatVec(w.output, sc.cur, sc.logits)
	if tm != nil {
		tick(&tm.Head, &last)
	}
	s.Pos++
	return sc.logits
}

// hcMix collapses the residual streams into one block input (written to mixed) and returns the
// per-stream injection logits (a slice of the scratch).
func (m *Model) hcMix(sc *scratch, res, wNorm []float32, downInject, up *Mat, mixed []float32) []float32 {
	c := m.Config
	hcDim := c.HC * c.NEmbd
	groupedRMSNorm(res, wNorm, sc.xn[:hcDim], c.NEmbd, c.Eps)
	inv := 1 / float32(c.HC)
	if hb, ok := m.Backend.(hcBackend); ok {
		inj := sc.loInj[c.HCLowRank : c.HCLowRank+c.HC]
		if hb.HCMix(sc.xn[:hcDim], downInject, up, c.HCLowRank, inv, mixed[:c.NEmbd], inj) {
			return inj
		}
	}
	m.Backend.MatVec(downInject, sc.xn[:hcDim], sc.loInj)
	for i := range sc.loInj {
		sc.loInj[i] *= inv
	}
	lo := sc.loInj[:c.HCLowRank]
	for i := range lo {
		lo[i] = silu(lo[i])
	}
	m.Backend.MatVec(up, lo, sc.gate)
	gatedMean(sc.xn[:hcDim], sc.gate, mixed, c.NEmbd, c.HC)
	return sc.loInj[c.HCLowRank : c.HCLowRank+c.HC]
}

func (m *Model) hcMixNoInject(sc *scratch, res, wNorm []float32, down, up *Mat, mixed []float32) {
	c := m.Config
	hcDim := c.HC * c.NEmbd
	groupedRMSNorm(res, wNorm, sc.xn[:hcDim], c.NEmbd, c.Eps)
	inv := 1 / float32(c.HC)
	if hb, ok := m.Backend.(hcBackend); ok && hb.HCMix(sc.xn[:hcDim], down, up, c.HCLowRank, inv, mixed[:c.NEmbd], nil) {
		return
	}
	lo := sc.loInj[:c.HCLowRank]
	m.Backend.MatVec(down, sc.xn[:hcDim], lo)
	for i := range lo {
		lo[i] = silu(lo[i] * inv)
	}
	m.Backend.MatVec(up, lo, sc.gate)
	gatedMean(sc.xn[:hcDim], sc.gate, mixed, c.NEmbd, c.HC)
}

// gatedMean: mixed = mean over streams of xn * sigmoid(gate).
func gatedMean(xn, gate, mixed []float32, n, hc int) {
	parallelFor(n, 512, func(lo, hi int) {
		for i := lo; i < hi; i++ {
			var s float32
			for h := 0; h < hc; h++ {
				j := h*n + i
				s += xn[j] * sigmoid(gate[j])
			}
			mixed[i] = s / float32(hc)
		}
	})
}

// hcCombine: every stream adds the block output, scaled by 2*sigmoid(inject[stream]).
func hcCombine(res, out, inject []float32, n int) {
	for h, inj := range inject {
		wgt := 2 * sigmoid(inj)
		r := res[h*n : (h+1)*n]
		for i, o := range out[:n] {
			r[i] += wgt * o
		}
	}
}

// groupedRMSNorm normalizes each n-sized group of x on its own and multiplies by w (same length as x).
func groupedRMSNorm(x, w, out []float32, n int, eps float32) {
	for g := 0; g < len(x)/n; g++ {
		xs := x[g*n : (g+1)*n]
		var ss float64
		for _, v := range xs {
			ss += float64(v) * float64(v)
		}
		scale := float32(1 / math.Sqrt(ss/float64(n)+float64(eps)))
		os := out[g*n : (g+1)*n]
		ws := w[g*n : (g+1)*n]
		for i, v := range xs {
			os[i] = v * scale * ws[i]
		}
	}
}

// rmsNormInPlace normalizes x and multiplies by w (len(w) == len(x)).
func rmsNormInPlace(x, w []float32, eps float32) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	scale := float32(1 / math.Sqrt(ss/float64(len(x))+float64(eps)))
	for i := range x {
		x[i] = x[i] * scale * w[i]
	}
}

// l2Norm: x / sqrt(sum(x^2) + eps).
func l2Norm(x []float32, eps float32) {
	var ss float64
	for _, v := range x {
		ss += float64(v) * float64(v)
	}
	scale := float32(1 / math.Sqrt(ss+float64(eps)))
	for i := range x {
		x[i] *= scale
	}
}

func sigmoid(x float32) float32 { return 1 / (1 + expf(-x)) }
func silu(x float32) float32    { return x * sigmoid(x) }
func softplus(x float32) float32 {
	if x > 20 {
		return x
	}
	return float32(math.Log1p(math.Exp(float64(x))))
}

func dot(a, b []float32) float32 {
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

// axpy: y += a*x
func axpy(a float32, x, y []float32) {
	y = y[:len(x)]
	for i, v := range x {
		y[i] += a * v
	}
}

// topK returns the indices of the k largest values, largest first.
func topK(x []float32, k int) []int {
	idx := make([]int, len(x))
	for i := range idx {
		idx[i] = i
	}
	sort.SliceStable(idx, func(a, b int) bool { return x[idx[a]] > x[idx[b]] })
	return idx[:k]
}
