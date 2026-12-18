package gliner

import (
	"fmt"
	"math"
	"sort"

	"aqlm-inference/par"
)

// Input is a tokenized prompt + text.
type Input struct {
	IDs       []int32
	WordsMask []int32 // 1-based index of the text word whose first sub-token is here, else 0
	Words     []Word
	Labels    []string
}

// BuildInput tokenizes "[CLS] <<ENT>> label ... <<SEP>> words [SEP]" as GLiNER does. Like
// GLiNER it keeps at most max_len (384) words of text; DeBERTa has no absolute positions,
// so there is no token limit beyond that.
func (m *Model) BuildInput(text string, labels []string) (*Input, error) {
	if len(labels) == 0 {
		return nil, fmt.Errorf("gliner: no labels")
	}
	c := &m.Cfg
	words := SplitWords(text)
	if n := c.Gliner.MaxLen; n > 0 && len(words) > n {
		words = words[:n]
	}
	in := &Input{Labels: labels, Words: words}
	ids := []int32{c.Special.CLS}
	for _, l := range labels {
		ids = append(ids, c.Gliner.ClassTokenIndex)
		if l != "" {
			ids = m.Tok.EncodeWord(l, ids)
		}
	}
	ids = append(ids, c.Special.EntSep)
	mask := make([]int32, len(ids))
	for wi, w := range words {
		before := len(ids)
		ids = m.Tok.EncodeWord(w.Text, ids)
		for p := before; p < len(ids); p++ {
			v := int32(0)
			if p == before {
				v = int32(wi + 1)
			}
			mask = append(mask, v)
		}
	}
	ids = append(ids, c.Special.SEP)
	mask = append(mask, 0)
	in.IDs, in.WordsMask = ids, mask
	return in, nil
}

// encode runs DeBERTa + the projection: returns [T, D] token representations.
func (m *Model) encode(ids []int32) []float32 {
	T, H := len(ids), m.H
	eps := float32(m.Cfg.Encoder.Eps)
	x := make([]float32, T*H)
	for i, id := range ids {
		copy(x[i*H:(i+1)*H], m.emb[int(id)*H:(int(id)+1)*H])
	}
	layerNorm(x, T, H, m.embLNg, m.embLNb, eps)

	// Relative position index of every (query, key) pair, shared by all layers.
	maxPos := m.Cfg.Encoder.MaxRelPos
	if maxPos < 1 {
		maxPos = m.Cfg.Encoder.MaxPosEmb
	}
	half := m.span / 2
	idx := make([]int32, T*T)
	lo, hi := m.span, 0 // range of rows of posK/posQ that are used
	for i := 0; i < T; i++ {
		for j := 0; j < T; j++ {
			r := logBucket(i-j, m.Cfg.Encoder.Buckets, maxPos) + half
			r = min(max(r, 0), m.span-1)
			idx[i*T+j] = int32(r)
			lo, hi = min(lo, r), max(hi, r)
		}
	}
	// Widen the used posK/posQ columns and the key count to whole 32-wide kernel tiles.
	plo, phi := lo&^(tileN-1), min(m.span, (hi+tileN)&^(tileN-1))
	Tp := (T + tileN - 1) &^ (tileN - 1)

	q := make([]float32, T*H)
	k := make([]float32, T*H)
	v := make([]float32, T*H)
	ctx := make([]float32, T*H)
	att := make([]float32, T*H)
	ff := make([]float32, T*m.Cfg.Encoder.Intermediate)
	scale := float32(1 / math.Sqrt(float64(m.hd*3)))
	hd, span := m.hd, m.span
	for li := range m.layers {
		L := &m.layers[li]
		linearT(q, x, T, L.q)
		linearT(k, x, T, L.k)
		linearT(v, x, T, L.v)
		par.Default().For(m.heads, 1, func(h0, h1 int) {
			// Key columns and value rows are zero-padded to Tp (a multiple of the kernel
			// width) so every product runs on the vector kernel, with no scalar tails.
			qh := make([]float32, T*hd)
			kh := make([]float32, T*hd)
			khT := make([]float32, hd*Tp)
			vh := make([]float32, Tp*hd)
			sc := make([]float32, T*Tp)
			c2p := make([]float32, T*span)
			p2c := make([]float32, T*span)
			ch := make([]float32, T*hd)
			for h := h0; h < h1; h++ {
				off := h * hd
				for t := 0; t < T; t++ {
					copy(qh[t*hd:(t+1)*hd], q[t*H+off:t*H+off+hd])
					copy(kh[t*hd:(t+1)*hd], k[t*H+off:t*H+off+hd])
					copy(vh[t*hd:(t+1)*hd], v[t*H+off:t*H+off+hd])
					for d := 0; d < hd; d++ {
						khT[d*Tp+t] = k[t*H+off+d]
					}
				}
				pk := L.posKT[h*hd*span : (h+1)*hd*span]
				pq := L.posQT[h*hd*span : (h+1)*hd*span]
				gemmCols(sc, qh, T, hd, khT, Tp, nil, 0, Tp)      // q_i · k_j
				gemmCols(c2p, qh, T, hd, pk, span, nil, plo, phi) // q_i · posK_r
				gemmCols(p2c, kh, T, hd, pq, span, nil, plo, phi) // k_j · posQ_r
				for i := 0; i < T; i++ {
					row := sc[i*Tp : i*Tp+T]
					ix := idx[i*T : (i+1)*T]
					c2pi := c2p[i*span : (i+1)*span]
					for j := range row {
						r := ix[j]
						row[j] = (row[j] + c2pi[r] + p2c[j*span+int(r)]) * scale
					}
					softmaxRow(row)
					clear(sc[i*Tp+T : (i+1)*Tp]) // padded keys get probability 0
				}
				gemmCols(ch, sc, T, Tp, vh, hd, nil, 0, hd) // probabilities · values
				for t := 0; t < T; t++ {
					copy(ctx[t*H+off:t*H+off+hd], ch[t*hd:(t+1)*hd])
				}
			}
		})
		linearT(att, ctx, T, L.o)
		for i := range att {
			att[i] += x[i]
		}
		layerNorm(att, T, H, L.ln1g, L.ln1b, eps)
		linearT(ff, att, T, L.ff1)
		gelu(ff)
		linearT(x, ff, T, L.ff2)
		for i := range x {
			x[i] += att[i]
		}
		layerNorm(x, T, H, L.ln2g, L.ln2b, eps)
	}
	out := make([]float32, T*m.D)
	linearT(out, x, T, m.proj)
	return out
}

// biLSTM runs the bidirectional LSTM over x[W, D] and returns [W, D] (forward ‖ backward).
func (m *Model) biLSTM(x []float32, W int) []float32 {
	D, h := m.D, m.D/2
	out := make([]float32, W*D)
	var pre [2][]float32 // x · W_ih^T + b for every step, per direction
	for d, dir := range []lstmDir{m.fwd, m.bwd} {
		pre[d] = make([]float32, W*4*h)
		linearT(pre[d], x, W, dir.wih)
	}
	par.Default().For(2, 1, func(d0, d1 int) {
		for d := d0; d < d1; d++ {
			dir := m.fwd
			if d == 1 {
				dir = m.bwd
			}
			hs := make([]float32, h)
			cs := make([]float32, h)
			g := make([]float32, 4*h)
			for s := 0; s < W; s++ {
				t := s
				if d == 1 {
					t = W - 1 - s
				}
				copy(g, pre[d][t*4*h:(t+1)*4*h])
				for r := 0; r < 4*h; r++ {
					g[r] += dot(dir.whh[r*h:(r+1)*h], hs)
				}
				for j := 0; j < h; j++ { // gate order i, f, g, o
					ig := sigmoid(g[j])
					fg := sigmoid(g[h+j])
					gg := float32(math.Tanh(float64(g[2*h+j])))
					og := sigmoid(g[3*h+j])
					cs[j] = fg*cs[j] + ig*gg
					hs[j] = og * float32(math.Tanh(float64(cs[j])))
				}
				copy(out[t*D+d*h:t*D+(d+1)*h], hs)
			}
		}
	})
	return out
}

// Scores holds the logits of every (start word, width, label).
type Scores struct {
	W, K, C int
	Logits  []float32 // [W, K, C]; spans past the last word are left at -Inf
}

// Forward runs the model and returns the span logits.
func (m *Model) Forward(in *Input) (*Scores, error) {
	tok := m.encode(in.IDs)
	D, W, C := m.D, len(in.Words), len(in.Labels)
	words := make([]float32, W*D)
	prompts := make([]float32, 0, C*D)
	for p, id := range in.IDs {
		if wi := in.WordsMask[p]; wi > 0 {
			copy(words[int(wi-1)*D:int(wi)*D], tok[p*D:(p+1)*D])
		}
		if id == m.Cfg.Gliner.ClassTokenIndex {
			prompts = append(prompts, tok[p*D:(p+1)*D]...)
		}
	}
	if len(prompts) != C*D {
		return nil, fmt.Errorf("gliner: found %d label markers for %d labels", len(prompts)/D, C)
	}
	K := m.Cfg.Gliner.MaxWidth
	s := &Scores{W: W, K: K, C: C, Logits: make([]float32, W*K*C)}
	if W == 0 {
		return s, nil
	}
	h := m.biLSTM(words, W)
	return s, m.spanScores(s, h, prompts)
}

// spanScores fills s.Logits from word states h[W, D] and label states prompts[C, D].
//
// Reference: span(i,k) = L2(ReLU(L1(ReLU([start_i ; end_{i+k}])))), logit = span · p_c with
// p_c = prompt_rep(label c). Factored here (same result up to float rounding):
//
//	a_i = L1_start · ReLU(start_i), b_j = L1_end · ReLU(end_j) + bias1   (once per word)
//	u_c = L2^T p_c,                 e_c = bias2 · p_c                     (once per label)
//	logit(i,k,c) = u_c · ReLU(a_i + b_{i+k}) + e_c
func (m *Model) spanScores(s *Scores, h, prompts []float32) error {
	W, K, C, D := s.W, s.K, s.C, m.D
	hid := m.outA.out
	st := m.start.apply(h, W)
	en := m.end.apply(h, W)
	relu(st)
	relu(en)
	a := make([]float32, W*hid)
	b := make([]float32, W*hid)
	linearT(a, st, W, m.outA)
	linearT(b, en, W, m.outB)
	p := m.prompt.apply(prompts, C)
	u := make([]float32, C*hid)
	linearT(u, p, C, lin{wp: m.outL2.wp, wt: m.outL2.wt, in: D, out: hid}) // u_c = L2^T p_c (no bias)
	e := make([]float32, C)
	for c := 0; c < C; c++ {
		e[c] = dot(m.outL2.b, p[c*D:(c+1)*D])
	}
	ninf := float32(math.Inf(-1))
	par.Default().For(W, 4, func(i0, i1 int) {
		z := make([]float32, hid)
		for i := i0; i < i1; i++ {
			ai := a[i*hid : (i+1)*hid]
			for k := 0; k < K; k++ {
				out := s.Logits[(i*K+k)*C : (i*K+k+1)*C]
				j := i + k
				if j >= W {
					for c := range out {
						out[c] = ninf
					}
					continue
				}
				bj := b[j*hid : (j+1)*hid]
				for x := range z {
					v := ai[x] + bj[x]
					if v < 0 {
						v = 0
					}
					z[x] = v
				}
				for c := 0; c < C; c++ {
					out[c] = dot(u[c*hid:(c+1)*hid], z) + e[c]
				}
			}
		}
	})
	return nil
}

// Entity is one recognised span. Start and End are byte offsets into the text.
type Entity struct {
	Text       string
	Label      string
	Score      float32
	Start, End int
	// Word indices (inclusive) of the span.
	FirstWord, LastWord int
}

// Decode turns logits into non-overlapping entities (GLiNER's flat_ner greedy search):
// spans with probability > threshold, best first, skipping any that overlap one kept.
func Decode(text string, in *Input, s *Scores, threshold float32) []Entity {
	type cand struct {
		i, j, c int
		p       float32
	}
	var cs []cand
	for i := 0; i < s.W; i++ {
		for k := 0; k < s.K && i+k < s.W; k++ {
			for c := 0; c < s.C; c++ {
				if p := sigmoid(s.Logits[(i*s.K+k)*s.C+c]); p > threshold {
					cs = append(cs, cand{i, i + k, c, p})
				}
			}
		}
	}
	sort.SliceStable(cs, func(x, y int) bool { return cs[x].p > cs[y].p })
	var kept []cand
	for _, c := range cs {
		ok := true
		for _, k := range kept {
			if !(c.i > k.j || k.i > c.j) {
				ok = false
				break
			}
		}
		if ok {
			kept = append(kept, c)
		}
	}
	sort.SliceStable(kept, func(x, y int) bool { return kept[x].i < kept[y].i })
	out := make([]Entity, len(kept))
	for n, c := range kept {
		st, en := in.Words[c.i].Start, in.Words[c.j].End
		out[n] = Entity{Text: text[st:en], Label: in.Labels[c.c], Score: c.p, Start: st, End: en, FirstWord: c.i, LastWord: c.j}
	}
	return out
}

// Predict finds entities of the given labels in text.
func (m *Model) Predict(text string, labels []string, threshold float32) ([]Entity, error) {
	in, err := m.BuildInput(text, labels)
	if err != nil {
		return nil, err
	}
	s, err := m.Forward(in)
	if err != nil {
		return nil, err
	}
	return Decode(text, in, s, threshold), nil
}
