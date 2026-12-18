package qwen4

import (
	"math"
	"runtime"
	"sync"
	"sync/atomic"
	"time"

	"aqlm-inference/quant"
)

// linearAttn is the Gated DeltaNet block (qwen4exp build_layer_attn_linear).
func (m *Model) linearAttn(s *State, il int, lw *layerWeights, x, out []float32) {
	c := m.Config
	sc := s.scratch
	S := c.SSMState
	nK := c.SSMGroups
	nV := c.SSMDtRank
	keyDim := S * nK
	valDim := S * nV
	convCh := 2*keyDim + valDim
	if sb, ok := m.Backend.(ssmBackend); ok && sb.LinearAttn(s, il, lw, x, out) {
		return
	}

	m.Backend.MatVec(lw.wqkvz, x, sc.qkvz)
	m.Backend.MatVec(lw.wBetaAlph, x, sc.ba)
	qkv := sc.qkvz[:convCh]
	z := sc.qkvz[convCh : convCh+valDim]
	beta := sc.ba[:nV]
	alpha := sc.ba[nV : 2*nV]

	// causal depthwise conv over [history..., x]; weights are [channel][kernel], oldest tap first
	K := c.SSMConv
	hist := s.conv[il]
	co := sc.convOut
	for ch := 0; ch < convCh; ch++ {
		wk := lw.ssmConv[ch*K : (ch+1)*K]
		var acc float32
		for k := 0; k < K-1; k++ {
			acc += wk[k] * hist[k*convCh+ch]
		}
		acc += wk[K-1] * qkv[ch]
		co[ch] = silu(acc)
	}
	// shift the history and append x
	copy(hist, hist[convCh:])
	copy(hist[(K-2)*convCh:], qkv)

	q := co[:keyDim]
	k := co[keyDim : 2*keyDim]
	v := co[2*keyDim : convCh]
	for h := 0; h < nK; h++ {
		l2Norm(q[h*S:(h+1)*S], c.Eps)
		l2Norm(k[h*S:(h+1)*S], c.Eps)
	}

	scale := float32(1 / math.Sqrt(float64(S)))
	o := sc.attnOut[:valDim]
	st := s.ssm[il]
	parallelHeads(nV, func(h int) {
		kh := h % nK // value head h reads key/query head h mod nK (ggml broadcast)
		qh := q[kh*S : (kh+1)*S]
		khv := k[kh*S : (kh+1)*S]
		vh := v[h*S : (h+1)*S]
		g := softplus(alpha[h]+lw.ssmDt[h]) * lw.ssmA[h]
		decay := float32(math.Exp(float64(g)))
		b := sigmoid(beta[h])
		M := st[h*S*S : (h+1)*S*S] // M[j*S+i] = S[i][j]
		for i := range M {
			M[i] *= decay
		}
		oh := o[h*S : (h+1)*S]
		for j := 0; j < S; j++ {
			row := M[j*S : (j+1)*S]
			delta := (vh[j] - dot(row, khv)) * b
			axpy(delta, khv, row)
			oh[j] = dot(row, qh) * scale
		}
		// gated RMS norm: norm(o) * sigmoid(z)
		rmsNormInPlace(oh, lw.ssmNorm, c.Eps)
		zh := z[h*S : (h+1)*S]
		for j := range oh {
			oh[j] *= sigmoid(zh[j])
		}
	})
	m.Backend.MatVec(lw.ssmOut, o, out)
}

// fullAttn is gated GQA attention with partial NEOX rotary embedding (qwen4exp build_layer_attn).
func (m *Model) fullAttn(s *State, il int, lw *layerWeights, x, out []float32) {
	sc := s.scratch
	m.Backend.MatVec(lw.wq, x, sc.q)
	m.Backend.MatVec(lw.wk, x, sc.k)
	m.Backend.MatVec(lw.wv, x, sc.v)
	o := m.fullAttnCore(s, il, lw)
	m.Backend.MatVec(lw.wo, o, out)
}

// fullAttnCore is fullAttn after the projections (in sc.q, sc.k, sc.v): q/k norms, rope, the cache
// append and the attention. It returns the attention output (scratch).
func (m *Model) fullAttnCore(s *State, il int, lw *layerWeights) []float32 {
	c := m.Config
	sc := s.scratch
	D := c.HeadDim
	pos := s.Pos
	for h := 0; h < c.NHead; h++ {
		qh := sc.q[h*2*D : h*2*D+D]
		rmsNormInPlace(qh, lw.qNorm, c.Eps)
		rope(qh, pos, c.RopeDims, c.RopeBase)
	}
	kNew := make([]float32, c.NHeadKV*D)
	copy(kNew, sc.k)
	for h := 0; h < c.NHeadKV; h++ {
		kh := kNew[h*D : (h+1)*D]
		rmsNormInPlace(kh, lw.kNorm, c.Eps)
		rope(kh, pos, c.RopeDims, c.RopeBase)
	}
	vNew := make([]float32, c.NHeadKV*D)
	copy(vNew, sc.v)
	s.k[il] = append(s.k[il], kNew...)
	s.v[il] = append(s.v[il], vNew...)

	o := sc.attnOut[:c.NHead*D]
	if ab, ok := m.Backend.(attnBackend); !ok || !ab.Attend(s, il, [][]float32{sc.q}, s.k[il], s.v[il], pos, [][]float32{o}) {
		m.attend(sc.q, s.k[il], s.v[il], pos+1, o)
	}
	return o
}

// attend computes the gated attention output o of the queries q (with their gates) over the
// first nPos cached keys and values.
func (m *Model) attend(q, keys, vals []float32, nPos int, o []float32) {
	c := m.Config
	D := c.HeadDim
	kvStride := c.NHeadKV * D
	group := c.NHead / c.NHeadKV
	scale := float32(1 / math.Sqrt(float64(D)))
	parallelHeads(c.NHead, func(h int) {
		kvh := h / group
		qh := q[h*2*D : h*2*D+D]
		scores := make([]float32, nPos)
		maxS := float32(math.Inf(-1))
		for t := 0; t < nPos; t++ {
			sv := dot(qh, keys[t*kvStride+kvh*D:t*kvStride+(kvh+1)*D]) * scale
			scores[t] = sv
			if sv > maxS {
				maxS = sv
			}
		}
		var sum float32
		for t := range scores {
			e := float32(math.Exp(float64(scores[t] - maxS)))
			scores[t] = e
			sum += e
		}
		oh := o[h*D : (h+1)*D]
		for i := range oh {
			oh[i] = 0
		}
		inv := 1 / sum
		for t := 0; t < nPos; t++ {
			axpy(scores[t]*inv, vals[t*kvStride+kvh*D:t*kvStride+(kvh+1)*D], oh)
		}
		gate := q[h*2*D+D : (h+1)*2*D]
		for i := range oh {
			oh[i] *= sigmoid(gate[i])
		}
	})
}

// rope rotates the first nDims values of x in NEOX pairs (i, i+nDims/2).
func rope(x []float32, pos, nDims int, base float64) {
	half := nDims / 2
	for i := 0; i < half; i++ {
		theta := float64(pos) * math.Pow(base, -2*float64(i)/float64(nDims))
		sin, cos := math.Sincos(theta)
		x0, x1 := float64(x[i]), float64(x[i+half])
		x[i] = float32(x0*cos - x1*sin)
		x[i+half] = float32(x0*sin + x1*cos)
	}
}

// ffn is the routed mixture of experts plus the sigmoid-gated shared expert.
func (m *Model) ffn(sc *scratch, lw *layerWeights, x, out []float32) {
	c := m.Config
	var t0 time.Time
	if Timing != nil {
		t0 = time.Now()
	}
	m.Backend.MatVec(lw.gateInp, x, sc.router)
	if Timing != nil {
		Timing.Router += time.Since(t0)
	}
	softmaxInPlace(sc.router)
	sel := topK(sc.router, c.NExpertUsed)
	var wsum float32
	for _, e := range sel {
		wsum += sc.router[e]
	}

	shared := sigmoid(dot(lw.gateInpShexp, x))
	wts := sc.wts[:len(sel)]
	for i, e := range sel {
		wts[i] = sc.router[e] / wsum
	}
	if mb, ok := m.Backend.(moeBackend); ok {
		n := c.NEmbd
		ys := sc.moeY[:(len(sel)+1)*n]
		onDev := sc.onDev[:len(sel)]
		cpuOut := sc.ffOut[:n]
		ran := mb.MoE(lw, sel, x, ys, onDev, func(miss []int) {
			if len(miss) == 0 {
				clear(cpuOut)
				return
			}
			if Timing != nil {
				t := time.Now()
				defer func() { Timing.MoECPU += time.Since(t) }()
			}
			mw := make([]float32, len(miss))
			for i, e := range miss {
				mw[i] = sc.router[e] / wsum
			}
			m.routedExperts(sc, lw, miss, mw, x, cpuOut)
		})
		if ran {
			sh := ys[len(sel)*n:]
			for r := 0; r < n; r++ {
				out[r] = shared*sh[r] + cpuOut[r]
			}
			for i := range sel {
				if onDev[i] {
					axpy(wts[i], ys[i*n:(i+1)*n], out)
				}
			}
			return
		}
	}

	// the shared expert runs on the backend (the GPU, when enabled) while the CPU does the routed ones
	shOut := sc.shOut
	done := make(chan struct{})
	go func() {
		for i := range shOut {
			shOut[i] = 0
		}
		m.expertFFNInto(lw.gateShexp, lw.upShexp, lw.downShexp, x, shared, sc.shG, sc.shU, sc.shF, shOut)
		close(done)
	}()

	m.routedExperts(sc, lw, sel, wts, x, out)
	<-done
	axpy(1, shOut, out)
}

// routedExperts computes out = sum over the selected experts of w_e * down_e(silu(gate_e x) * up_e x),
// spreading all experts' rows over the CPUs in two parallel phases.
func (m *Model) routedExperts(sc *scratch, lw *layerWeights, sel []int, weights []float32, x, out []float32) {
	c := m.Config
	nff := lw.gateExps.Rows
	ne := len(sel)
	act := sc.act[:ne*nff]
	up := sc.actUp[:ne*nff]
	gates := make([]Mat, ne)
	ups := make([]Mat, ne)
	downs := make([]Mat, ne)
	wts := make([]float32, ne)
	for i, e := range sel {
		gates[i] = lw.gateExps.Expert(e)
		ups[i] = lw.upExps.Expert(e)
		downs[i] = lw.downExps.Expert(e)
		wts[i] = weights[i]
	}

	// the 2/3-bit expert types use integer dots on a q8 copy of the input (like llama.cpp)
	intGU := quant.HasDotQ8K(gates[0].Type) && quant.HasDotQ8K(ups[0].Type)
	intD := quant.HasDotQ8K(downs[0].Type)
	if intGU {
		quant.QuantizeQ8K(x, &sc.xq)
	}

	// phase 1: gate and up rows of every selected expert
	parallelFor(2*ne*nff, 64, func(lo, hi int) {
		for j := lo; j < hi; j++ {
			mat, dst := &gates, act
			k := j
			if k >= ne*nff {
				mat, dst, k = &ups, up, k-ne*nff
			}
			e, r := k/nff, k%nff
			if intGU {
				dst[k] = quant.DotQ8K((*mat)[e].Type, (*mat)[e].Row(r), sc.xq.Q, sc.xq.D)
			} else {
				dst[k] = quant.Dot((*mat)[e].Type, (*mat)[e].Row(r), x)
			}
		}
	})
	for i := range act {
		act[i] = silu(act[i]) * up[i]
	}
	if intD {
		quant.QuantizeQ8K(act, &sc.actQ)
	}
	nb := nff / quant.QK_K

	// phase 2: each output row sums the weighted down projections of all experts
	parallelFor(c.NEmbd, 32, func(lo, hi int) {
		for r := lo; r < hi; r++ {
			var acc float32
			for e := 0; e < ne; e++ {
				if intD {
					acc += wts[e] * quant.DotQ8K(downs[e].Type, downs[e].Row(r), sc.actQ.Q[e*nff:(e+1)*nff], sc.actQ.D[e*nb:(e+1)*nb])
				} else {
					acc += wts[e] * quant.Dot(downs[e].Type, downs[e].Row(r), act[e*nff:(e+1)*nff])
				}
			}
			out[r] = acc
		}
	})
}

// expertFFNInto adds weight * down(silu(gate(x)) * up(x)) to out using the given scratch.
func (m *Model) expertFFNInto(gate, up, down *Mat, x []float32, weight float32, g, u, f, out []float32) {
	nff := gate.Rows
	g, u = g[:nff], u[:nff]
	m.Backend.MatVec(gate, x, g)
	m.Backend.MatVec(up, x, u)
	for i := range g {
		g[i] = silu(g[i]) * u[i]
	}
	m.Backend.MatVec(down, g, f)
	axpy(weight, f[:down.Rows], out)
}

// parallelFor splits [0, n) into chunks of at least minChunk and runs fn on them across the CPUs.
func parallelFor(n, minChunk int, fn func(lo, hi int)) {
	workers := runtime.GOMAXPROCS(0)
	chunk := max(minChunk, (n+workers*4-1)/(workers*4))
	nChunks := (n + chunk - 1) / chunk
	if nChunks <= 1 {
		fn(0, n)
		return
	}
	workers = min(workers, nChunks)
	var next atomic.Int64
	var wg sync.WaitGroup
	run := func() {
		for {
			ci := int(next.Add(1) - 1)
			if ci >= nChunks {
				return
			}
			fn(ci*chunk, min(n, (ci+1)*chunk))
		}
	}
	wg.Add(workers - 1)
	for i := 0; i < workers-1; i++ {
		go func() { defer wg.Done(); run() }()
	}
	run()
	wg.Wait()
}

// ple adds the hashed n-gram embeddings of layer PLELayer to the residual (qwen4exp build_ple).
// pleGather looks up this token's hashed n-gram embedding rows into sc.pleEmb. The table is
// large and mostly cold, so Forward starts it in the background at the start of the token.
func (m *Model) pleGather(s *State) { m.pleGatherInto(s.tokens, s.scratch.pleEmb) }

// pleGatherInto looks up the rows of the last token of tokens into emb.
func (m *Model) pleGatherInto(tokens []int, emb []float32) {
	c := m.Config

	// n-gram context: the token, then its predecessors; a missing or EOS predecessor cuts the window
	ctx := make([]uint64, c.PLENgram)
	rows := make([]int, (c.PLENgram-1)*c.PLEPerGram)
	cur := len(tokens) - 1
	ctx[0] = uint64(tokens[cur])
	cut := false
	for k := 1; k < c.PLENgram; k++ {
		t := -1
		if !cut && cur-k >= 0 {
			t = tokens[cur-k]
		}
		cut = cut || t < 0 || t == c.PLEEOS
		if cut {
			ctx[k] = uint64(c.PLEEOS)
		} else {
			ctx[k] = uint64(t)
		}
	}
	for ng := 2; ng <= c.PLENgram; ng++ {
		mixed := ctx[0] * c.PLEMult[0]
		for j := 1; j < ng; j++ {
			mixed ^= ctx[j] * c.PLEMult[j]
		}
		base := (ng - 2) * c.PLEPerGram
		for g := 0; g < c.PLEPerGram; g++ {
			h := base + g
			rows[h] = int(mixed%c.PLEVocab[h] + c.PLEOffsets[h])
		}
	}
	// the rows are scattered over ~11 GB: fetch them concurrently so cold pages load in parallel
	var wg sync.WaitGroup
	for h, row := range rows {
		wg.Add(1)
		go func() {
			defer wg.Done()
			quant.DequantRow(m.w.pleTable.Type, m.w.pleTable.Row(row), emb[h*c.PLEHeadDim:(h+1)*c.PLEHeadDim])
		}()
	}
	wg.Wait()
}

func (m *Model) ple(s *State, lw *layerWeights) {
	sc := s.scratch
	sc.pleWG.Wait()

	dbg("ple_embd", -1, sc.pleEmb)
	m.Backend.MatVec(lw.pleKey, sc.pleEmb, sc.pleKey)
	m.Backend.MatVec(lw.pleValue, sc.pleEmb, sc.pleVal)
	m.pleApply(s, lw, sc.res, sc.pleKey, sc.pleVal)
}

// pleApply adds one token's PLE output to res, given its key and value projections (key is
// normalized in place), and pushes the token into s's PLE conv history.
func (m *Model) pleApply(s *State, lw *layerWeights, res, key, val []float32) {
	c := m.Config
	sc := s.scratch
	n := c.NEmbd
	hc := c.HC
	hcDim := hc * n
	groupedRMSNorm(key, lw.pleNormKey, key, n, c.Eps)
	query := sc.xn[:hcDim]
	groupedRMSNorm(res, lw.pleNormQuery, query, n, c.Eps)

	gated := sc.pleGated
	for h := 0; h < hc; h++ {
		sv := dot(key[h*n:(h+1)*n], query[h*n:(h+1)*n]) / float32(math.Sqrt(float64(n)))
		mag := float32(math.Sqrt(math.Max(math.Abs(float64(sv)), 1e-6)))
		if sv < 0 {
			mag = -mag
		} else if sv == 0 {
			mag = 0
		}
		gate := sigmoid(mag)
		for i := 0; i < n; i++ {
			gated[h*n+i] = val[i] * gate
		}
	}

	// normalized input of the dilated causal conv
	norm := sc.gate[:hcDim]
	groupedRMSNorm(gated, lw.pleNormConv, norm, n, c.Eps)

	K := c.PLEConv
	dil := c.PLENgram
	hist := s.pleHist // (K-1)*dil entries, oldest first; position k*dil is tap k
	for ch := 0; ch < hcDim; ch++ {
		wk := lw.pleConv[ch*K : (ch+1)*K]
		acc := wk[K-1] * norm[ch]
		for k := 0; k < K-1; k++ {
			acc += wk[k] * hist[k*dil][ch]
		}
		res[ch] += gated[ch] + silu(acc)
	}
	// shift the history and append this token's normalized input
	first := hist[0]
	copy(hist, hist[1:])
	copy(first, norm)
	hist[len(hist)-1] = first
}

func softmaxInPlace(x []float32) {
	maxV := x[0]
	for _, v := range x {
		if v > maxV {
			maxV = v
		}
	}
	var sum float64
	for i, v := range x {
		e := math.Exp(float64(v - maxV))
		x[i] = float32(e)
		sum += e
	}
	inv := float32(1 / sum)
	for i := range x {
		x[i] *= inv
	}
}

// parallelHeads runs fn(0..n-1) across the CPUs.
func parallelHeads(n int, fn func(h int)) {
	workers := runtime.GOMAXPROCS(0)
	if workers > n {
		workers = n
	}
	var next atomic.Int64
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		go func() {
			defer wg.Done()
			for {
				h := int(next.Add(1)) - 1
				if h >= n {
					return
				}
				fn(h)
			}
		}()
	}
	wg.Wait()
}
