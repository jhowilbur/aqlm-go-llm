// Package gliner runs GLiNER (generalist named-entity recognition with label prompts) in
// pure Go: a DeBERTa-v3 encoder, a BiLSTM over words, the markerV0 span head and greedy
// decoding, reproducing urchade/gliner_*-v2.1. The weights come from
// scripts/gliner_export.py (safetensors, float32).
//
// The span head is computed in factored form, which gives the same numbers with far less
// work than the reference: the first layer of the span MLP is split into a start half and
// an end half applied once per word, and the last layer is folded into each label vector,
// so a span costs one 2048-wide add+ReLU and one dot product per label instead of two
// matrix-vector products (see spanScores).
package gliner

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"unsafe"
)

// Config is the subset of config.json the engine needs.
type Config struct {
	Gliner struct {
		MaxWidth        int    `json:"max_width"`
		HiddenSize      int    `json:"hidden_size"`
		SpanMode        string `json:"span_mode"`
		SubtokenPooling string `json:"subtoken_pooling"`
		MaxLen          int    `json:"max_len"`
		EntToken        string `json:"ent_token"`
		SepToken        string `json:"sep_token"`
		ClassTokenIndex int32  `json:"class_token_index"`
		EmbedEntToken   bool   `json:"embed_ent_token"`
		NumRNNLayers    int    `json:"num_rnn_layers"`
	} `json:"gliner"`
	Encoder struct {
		Hidden       int      `json:"hidden_size"`
		Layers       int      `json:"num_hidden_layers"`
		Heads        int      `json:"num_attention_heads"`
		Intermediate int      `json:"intermediate_size"`
		Eps          float64  `json:"layer_norm_eps"`
		Buckets      int      `json:"position_buckets"`
		MaxRelPos    int      `json:"max_relative_positions"`
		MaxPosEmb    int      `json:"max_position_embeddings"`
		ShareAttKey  bool     `json:"share_att_key"`
		PosAttType   []string `json:"pos_att_type"`
		NormRelEbd   string   `json:"norm_rel_ebd"`
		HiddenAct    string   `json:"hidden_act"`
	} `json:"encoder"`
	Special struct {
		CLS, SEP, PAD, UNK int32
		Ent                int32 `json:"ent"`
		EntSep             int32 `json:"ent_sep"`
	} `json:"special"`
}

type lin struct {
	wt, b   []float32 // weight transposed to [in, out], bias [out]
	wp      []float32 // wt packed into [out/32][in][32] panels (see pack), nil if out%32 != 0
	in, out int
}

// packed returns l with its weight packed for gemmPacked (when the shape allows it).
func (l lin) packed() lin {
	if l.out%tileN == 0 && l.wt != nil {
		l.wp, l.wt = pack(l.wt, l.in, l.out), nil
	}
	return l
}

type mlp struct{ l1, l2 lin } // Linear -> ReLU -> Linear (dropout is a no-op at inference)

type layer struct {
	q, k, v, o   lin
	ln1g, ln1b   []float32
	ff1, ff2     lin
	ln2g, ln2b   []float32
	posK, posQ   []float32 // [2*buckets, hidden]: key_proj/query_proj of the normalised rel. embeddings
	posKT, posQT []float32 // the same per head and transposed: [heads, head_dim, 2*buckets]
}

type lstmDir struct {
	wih lin       // W_ih transposed [in, 4h] with bias b_ih+b_hh
	whh []float32 // W_hh [4h, h]
}

// Model is a loaded GLiNER uni-encoder span model.
type Model struct {
	Cfg Config
	Tok *Tokenizer

	emb             []float32 // [vocab, H]
	embLNg          []float32
	embLNb          []float32
	layers          []layer
	proj            lin // H -> D
	fwd, bwd        lstmDir
	start, end      mlp
	outA, outB      lin // out_project.0 split: [2048, D] for the start half and for the end half
	outL2           lin // out_project.3 weight as [D, 4D] (not transposed) and its bias [D]
	prompt          mlp
	H, D, heads, hd int
	span            int // 2*position buckets
}

// Load reads model.safetensors, config.json and tokenizer.json from dir.
func Load(dir string) (*Model, error) {
	m := &Model{}
	cb, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return nil, err
	}
	if err := json.Unmarshal(cb, &m.Cfg); err != nil {
		return nil, fmt.Errorf("config.json: %w", err)
	}
	c := &m.Cfg
	if c.Gliner.SpanMode != "markerV0" || c.Gliner.SubtokenPooling != "first" || !c.Gliner.EmbedEntToken || c.Gliner.NumRNNLayers != 1 {
		return nil, fmt.Errorf("unsupported GLiNER variant: span_mode=%s pooling=%s embed_ent=%v rnn=%d",
			c.Gliner.SpanMode, c.Gliner.SubtokenPooling, c.Gliner.EmbedEntToken, c.Gliner.NumRNNLayers)
	}
	if !c.Encoder.ShareAttKey || c.Encoder.Buckets <= 0 || c.Encoder.NormRelEbd != "layer_norm" || c.Encoder.HiddenAct != "gelu" {
		return nil, fmt.Errorf("unsupported DeBERTa variant")
	}
	if m.Tok, err = LoadTokenizer(filepath.Join(dir, "tokenizer.json")); err != nil {
		return nil, err
	}
	t, err := readSafetensors(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return nil, err
	}
	get := func(name string, shape ...int) []float32 {
		if err != nil {
			return nil
		}
		v, ok := t[name]
		if !ok {
			err = fmt.Errorf("missing tensor %s", name)
			return nil
		}
		n := 1
		for _, s := range shape {
			n *= s
		}
		if len(v) != n {
			err = fmt.Errorf("%s: %d values, want %v", name, len(v), shape)
		}
		return v
	}
	linear := func(name string, out, in int) lin {
		w := get(name+".weight", out, in)
		if err != nil {
			return lin{}
		}
		return lin{wt: transpose(w, out, in), b: get(name+".bias", out), in: in, out: out}
	}
	H, D := c.Encoder.Hidden, c.Gliner.HiddenSize
	m.H, m.D, m.heads = H, D, c.Encoder.Heads
	m.hd = H / m.heads
	m.span = 2 * c.Encoder.Buckets
	const pre = "token_rep_layer.bert_layer.model."
	vocab := len(t[pre+"embeddings.word_embeddings.weight"]) / H
	m.emb = get(pre+"embeddings.word_embeddings.weight", vocab, H)
	m.embLNg = get(pre+"embeddings.LayerNorm.weight", H)
	m.embLNb = get(pre+"embeddings.LayerNorm.bias", H)
	rel := get(pre+"encoder.rel_embeddings.weight", c.Encoder.MaxPosEmb, H)
	relG, relB := get(pre+"encoder.LayerNorm.weight", H), get(pre+"encoder.LayerNorm.bias", H)
	if err != nil {
		return nil, err
	}
	if len(rel)/H < m.span {
		return nil, fmt.Errorf("rel_embeddings has %d rows, need %d", len(rel)/H, m.span)
	}
	relN := append([]float32(nil), rel[:m.span*H]...)
	layerNorm(relN, m.span, H, relG, relB, float32(c.Encoder.Eps))
	for i := 0; i < c.Encoder.Layers; i++ {
		p := fmt.Sprintf("%sencoder.layer.%d.", pre, i)
		L := layer{
			q:    linear(p+"attention.self.query_proj", H, H),
			k:    linear(p+"attention.self.key_proj", H, H),
			v:    linear(p+"attention.self.value_proj", H, H),
			o:    linear(p+"attention.output.dense", H, H),
			ln1g: get(p+"attention.output.LayerNorm.weight", H),
			ln1b: get(p+"attention.output.LayerNorm.bias", H),
			ff1:  linear(p+"intermediate.dense", c.Encoder.Intermediate, H),
			ff2:  linear(p+"output.dense", H, c.Encoder.Intermediate),
			ln2g: get(p+"output.LayerNorm.weight", H),
			ln2b: get(p+"output.LayerNorm.bias", H),
		}
		if err != nil {
			return nil, err
		}
		// The relative-position keys and queries do not depend on the input: compute once.
		L.posK = make([]float32, m.span*H)
		L.posQ = make([]float32, m.span*H)
		linearT(L.posK, relN, m.span, L.k)
		linearT(L.posQ, relN, m.span, L.q)
		L.posKT = make([]float32, m.span*H) // per head, transposed: [head][hd][span]
		L.posQT = make([]float32, m.span*H)
		for h := 0; h < m.heads; h++ {
			for r := 0; r < m.span; r++ {
				for d := 0; d < m.hd; d++ {
					L.posKT[(h*m.hd+d)*m.span+r] = L.posK[r*H+h*m.hd+d]
					L.posQT[(h*m.hd+d)*m.span+r] = L.posQ[r*H+h*m.hd+d]
				}
			}
		}
		L.posK, L.posQ = nil, nil
		m.layers = append(m.layers, L)
	}
	m.proj = linear("token_rep_layer.projection", D, H)
	h := D / 2
	lstm := func(suffix string) lstmDir {
		bih, bhh := get("rnn.lstm.bias_ih_l0"+suffix, 4*h), get("rnn.lstm.bias_hh_l0"+suffix, 4*h)
		d := lstmDir{whh: get("rnn.lstm.weight_hh_l0"+suffix, 4*h, h)}
		wih := get("rnn.lstm.weight_ih_l0"+suffix, 4*h, D)
		if err == nil {
			b := make([]float32, 4*h)
			for i := range b {
				b[i] = bih[i] + bhh[i]
			}
			d.wih = lin{wt: transpose(wih, 4*h, D), b: b, in: D, out: 4 * h}
		}
		return d
	}
	m.fwd, m.bwd = lstm(""), lstm("_reverse")
	mk := func(p string, in, hid, out int) mlp { return mlp{linear(p+".0", hid, in), linear(p+".3", out, hid)} }
	const sp = "span_rep_layer.span_rep_layer."
	m.start = mk(sp+"project_start", D, 4*D, D)
	m.end = mk(sp+"project_end", D, 4*D, D)
	m.prompt = mk("prompt_rep_layer", D, 4*D, D)
	w1 := get(sp+"out_project.0.weight", 4*D, 2*D)
	b1 := get(sp+"out_project.0.bias", 4*D)
	w2 := get(sp+"out_project.3.weight", D, 4*D)
	b2 := get(sp+"out_project.3.bias", D)
	if err != nil {
		return nil, err
	}
	// out_project.0 is [4D, 2D]: split it into the columns that see the start half and the
	// end half of [start ; end], each transposed to [D, 4D].
	hid := 4 * D
	m.outA = lin{wt: make([]float32, D*hid), in: D, out: hid}
	m.outB = lin{wt: make([]float32, D*hid), b: b1, in: D, out: hid}
	for r := 0; r < hid; r++ {
		for c := 0; c < D; c++ {
			m.outA.wt[c*hid+r] = w1[r*2*D+c]
			m.outB.wt[c*hid+r] = w1[r*2*D+D+c]
		}
	}
	// out_project.3 is kept as is ([D, 4D] = [in, out] of the product u = p · W2).
	m.outL2 = lin{wt: w2, b: b2, in: D, out: hid}
	m.packAll()
	return m, nil
}

// packAll packs every weight matrix used through linearT.
func (m *Model) packAll() {
	for i := range m.layers {
		L := &m.layers[i]
		L.q, L.k, L.v, L.o = L.q.packed(), L.k.packed(), L.v.packed(), L.o.packed()
		L.ff1, L.ff2 = L.ff1.packed(), L.ff2.packed()
	}
	m.proj = m.proj.packed()
	m.fwd.wih, m.bwd.wih = m.fwd.wih.packed(), m.bwd.wih.packed()
	for _, f := range []*mlp{&m.start, &m.end, &m.prompt} {
		f.l1, f.l2 = f.l1.packed(), f.l2.packed()
	}
	m.outA, m.outB, m.outL2 = m.outA.packed(), m.outB.packed(), m.outL2.packed()
}

// linearT applies l to x[m, l.in].
func linearT(out, x []float32, m int, l lin) {
	if l.wp != nil {
		gemmPacked(out, x, m, l.in, l.wp, l.out, l.b)
		return
	}
	gemm(out, x, m, l.in, l.wt, l.out, l.b)
}

func (f mlp) apply(x []float32, m int) []float32 {
	h := make([]float32, m*f.l1.out)
	linearT(h, x, m, f.l1)
	relu(h)
	y := make([]float32, m*f.l2.out)
	linearT(y, h, m, f.l2)
	return y
}

// readSafetensors loads every float32 tensor of a safetensors file.
func readSafetensors(path string) (map[string][]float32, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	if len(data) < 8 {
		return nil, fmt.Errorf("%s: too short", path)
	}
	hl := binary.LittleEndian.Uint64(data)
	if 8+hl > uint64(len(data)) {
		return nil, fmt.Errorf("%s: bad header", path)
	}
	var hdr map[string]json.RawMessage
	if err := json.Unmarshal(data[8:8+hl], &hdr); err != nil {
		return nil, err
	}
	body := data[8+hl:]
	out := make(map[string][]float32, len(hdr))
	for name, raw := range hdr {
		if name == "__metadata__" {
			continue
		}
		var info struct {
			Dtype   string   `json:"dtype"`
			Offsets [2]int64 `json:"data_offsets"`
		}
		if err := json.Unmarshal(raw, &info); err != nil {
			return nil, err
		}
		if info.Dtype != "F32" {
			return nil, fmt.Errorf("%s: dtype %s, want F32 (re-export with scripts/gliner_export.py)", name, info.Dtype)
		}
		b := body[info.Offsets[0]:info.Offsets[1]]
		v := make([]float32, len(b)/4)
		if len(v) > 0 {
			copy(unsafe.Slice((*byte)(unsafe.Pointer(&v[0])), len(b)), b)
		}
		out[name] = v
	}
	return out, nil
}

// logBucket maps a relative distance to DeBERTa's log-bucketed position (float32 math,
// as in transformers' make_log_bucket_position).
func logBucket(rel, buckets, maxPos int) int {
	mid := buckets / 2
	if rel < mid && rel > -mid {
		return rel
	}
	abs := rel
	sign := 1
	if rel < 0 {
		abs, sign = -rel, -1
	}
	if abs <= mid {
		return rel
	}
	a := float32(abs) / float32(mid)
	la := float32(math.Log(float64(a)))
	lb := float32(math.Log(float64(float32(float64(maxPos-1) / float64(mid)))))
	v := float32(math.Ceil(float64(la / lb * float32(mid-1))))
	return sign * (int(v) + mid)
}
