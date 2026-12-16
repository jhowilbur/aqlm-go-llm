package qwen4

import (
	"fmt"

	"aqlm-inference/gguf"
	"aqlm-inference/quant"
)

// Mat is a quantized weight matrix: Rows outputs, each a row of Cols inputs.
type Mat struct {
	Name string
	Type quant.Type
	Rows int
	Cols int
	Data []byte
}

// Row returns the bytes of output row r.
func (m *Mat) Row(r int) []byte {
	rb := quant.RowBytes(m.Type, m.Cols)
	return m.Data[r*rb : (r+1)*rb]
}

// Experts is a stack of NExpert matrices of the same shape.
type Experts struct {
	Name    string
	Type    quant.Type
	Rows    int
	Cols    int
	N       int
	perExpt int
	Data    []byte
}

// Expert returns expert e as a matrix.
func (x *Experts) Expert(e int) Mat {
	return Mat{Name: x.Name, Type: x.Type, Rows: x.Rows, Cols: x.Cols, Data: x.Data[e*x.perExpt : (e+1)*x.perExpt]}
}

type layerWeights struct {
	// hyper-connection mixers
	hcAttnNorm       []float32
	hcAttnDownInject *Mat
	hcAttnUp         *Mat
	hcFFNNorm        []float32
	hcFFNDownInject  *Mat
	hcFFNUp          *Mat

	// full attention
	wq, wk, wv, wo *Mat
	qNorm, kNorm   []float32

	// linear attention
	wqkvz     *Mat
	wBetaAlph *Mat
	ssmConv   []float32 // [channels][kernel]
	ssmDt     []float32
	ssmA      []float32
	ssmNorm   []float32
	ssmOut    *Mat

	// PLE
	pleKey, pleValue         *Mat
	pleNormKey, pleNormQuery []float32
	pleNormConv              []float32
	pleConv                  []float32 // [channels][kernel]

	// MoE
	gateInp          *Mat
	gateExps, upExps *Experts
	downExps         *Experts
	gateInpShexp     []float32
	gateShexp        *Mat
	upShexp          *Mat
	downShexp        *Mat
}

type weights struct {
	tokEmbd    *Mat
	output     *Mat
	pleTable   *Mat // per_layer_token_embd: one row of PLEHeadDim per hashed id
	hcHeadNorm []float32
	hcHeadDown *Mat
	hcHeadUp   *Mat
	layers     []layerWeights
}

type loader struct {
	f   *gguf.File
	err error
}

func (l *loader) tensor(name string) *gguf.Tensor {
	if l.err != nil {
		return nil
	}
	t, ok := l.f.Tensors[name]
	if !ok {
		l.err = fmt.Errorf("qwen4: tensor %s not found", name)
		return nil
	}
	return t
}

func (l *loader) mat(name string, cols, rows int) *Mat {
	t := l.tensor(name)
	if t == nil {
		return nil
	}
	if len(t.Dims) < 2 || t.Dims[0] != cols || t.Dims[1] != rows {
		l.err = fmt.Errorf("qwen4: %s has dims %v, want [%d %d]", name, t.Dims, cols, rows)
		return nil
	}
	return &Mat{Name: name, Type: t.Type, Rows: rows, Cols: cols, Data: t.Data}
}

func (l *loader) optMat(name string, cols, rows int) *Mat {
	if _, ok := l.f.Tensors[name]; !ok {
		return nil
	}
	return l.mat(name, cols, rows)
}

func (l *loader) experts(name string, cols, rows, n int) *Experts {
	t := l.tensor(name)
	if t == nil {
		return nil
	}
	if len(t.Dims) != 3 || t.Dims[0] != cols || t.Dims[1] != rows || t.Dims[2] != n {
		l.err = fmt.Errorf("qwen4: %s has dims %v, want [%d %d %d]", name, t.Dims, cols, rows, n)
		return nil
	}
	per := quant.RowBytes(t.Type, cols) * rows
	return &Experts{Name: name, Type: t.Type, Rows: rows, Cols: cols, N: n, perExpt: per, Data: t.Data}
}

// vec dequantizes a small tensor (norm weights, biases) to float32.
func (l *loader) vec(name string, n int) []float32 {
	t := l.tensor(name)
	if t == nil {
		return nil
	}
	total := 1
	for _, d := range t.Dims {
		total *= d
	}
	if total != n {
		l.err = fmt.Errorf("qwen4: %s has %d elements, want %d", name, total, n)
		return nil
	}
	out := make([]float32, n)
	quant.DequantRow(t.Type, t.Data, out)
	return out
}

func loadWeights(f *gguf.File, c Config) (*weights, error) {
	l := &loader{f: f}
	w := &weights{}
	hcDim := c.HC * c.NEmbd

	if t := l.tensor("token_embd.weight"); t != nil {
		if len(t.Dims) != 2 {
			return nil, fmt.Errorf("qwen4: token_embd.weight has dims %v", t.Dims)
		}
		w.tokEmbd = l.mat("token_embd.weight", c.NEmbd, t.Dims[1])
	}
	if w.tokEmbd != nil {
		w.output = l.optMat("output.weight", c.NEmbd, w.tokEmbd.Rows)
		if w.output == nil && l.err == nil {
			w.output = w.tokEmbd
		}
	}
	w.hcHeadNorm = l.vec("output_hc_norm.weight", hcDim)
	w.hcHeadDown = l.mat("output_hc_down.weight", hcDim, c.HCLowRank)
	w.hcHeadUp = l.mat("output_hc_up.weight", c.HCLowRank, hcDim)

	if c.PLELayer >= 0 {
		if t := l.tensor("per_layer_token_embd.weight"); t != nil {
			w.pleTable = &Mat{Name: t.Name, Type: t.Type, Rows: t.Dims[1], Cols: t.Dims[0], Data: t.Data}
			_ = t.AdviseRandom() // ~11 GB read a few rows per token: no read-ahead
			if t.Dims[0] != c.PLEHeadDim {
				l.err = fmt.Errorf("qwen4: per_layer_token_embd row length %d, want %d", t.Dims[0], c.PLEHeadDim)
			}
		}
	}

	keyDim := c.SSMState * c.SSMGroups
	valDim := c.SSMState * c.SSMDtRank
	convCh := 2*keyDim + valDim

	w.layers = make([]layerWeights, c.NLayer)
	for il := 0; il < c.NLayer && l.err == nil; il++ {
		lw := &w.layers[il]
		p := func(s string) string { return fmt.Sprintf("blk.%d.%s", il, s) }
		lw.hcAttnNorm = l.vec(p("hc_attn_norm.weight"), hcDim)
		lw.hcAttnDownInject = l.mat(p("hc_attn_down_inject.weight"), hcDim, c.HCLowRank+c.HC)
		lw.hcAttnUp = l.mat(p("hc_attn_up.weight"), c.HCLowRank, hcDim)
		lw.hcFFNNorm = l.vec(p("hc_ffn_norm.weight"), hcDim)
		lw.hcFFNDownInject = l.mat(p("hc_ffn_down_inject.weight"), hcDim, c.HCLowRank+c.HC)
		lw.hcFFNUp = l.mat(p("hc_ffn_up.weight"), c.HCLowRank, hcDim)

		if c.Recurrent[il] {
			lw.wqkvz = l.mat(p("attn_qkv_gate.weight"), c.NEmbd, convCh+valDim)
			lw.wBetaAlph = l.mat(p("ssm_beta_alpha.weight"), c.NEmbd, 2*c.SSMDtRank)
			lw.ssmConv = l.vec(p("ssm_conv1d.weight"), c.SSMConv*convCh)
			lw.ssmDt = l.vec(p("ssm_dt.bias"), c.SSMDtRank)
			lw.ssmA = l.vec(p("ssm_a"), c.SSMDtRank)
			lw.ssmNorm = l.vec(p("ssm_norm.weight"), c.SSMState)
			lw.ssmOut = l.mat(p("ssm_out.weight"), valDim, c.NEmbd)
		} else {
			lw.wq = l.mat(p("attn_q.weight"), c.NEmbd, 2*c.NHead*c.HeadDim)
			lw.wk = l.mat(p("attn_k.weight"), c.NEmbd, c.NHeadKV*c.HeadDim)
			lw.wv = l.mat(p("attn_v.weight"), c.NEmbd, c.NHeadKV*c.HeadDim)
			lw.wo = l.mat(p("attn_output.weight"), c.NHead*c.HeadDim, c.NEmbd)
			lw.qNorm = l.vec(p("attn_q_norm.weight"), c.HeadDim)
			lw.kNorm = l.vec(p("attn_k_norm.weight"), c.HeadDim)
		}

		if il == c.PLELayer {
			lw.pleKey = l.mat(p("ple_key.weight"), c.NEmbd, hcDim)
			lw.pleValue = l.mat(p("ple_value.weight"), c.NEmbd, c.NEmbd)
			lw.pleNormKey = l.vec(p("ple_norm_key.weight"), hcDim)
			lw.pleNormQuery = l.vec(p("ple_norm_query.weight"), hcDim)
			lw.pleNormConv = l.vec(p("ple_norm_conv.weight"), hcDim)
			lw.pleConv = l.vec(p("ple_conv1d.weight"), c.PLEConv*hcDim)
		}

		lw.gateInp = l.mat(p("ffn_gate_inp.weight"), c.NEmbd, c.NExpert)
		lw.gateExps = l.experts(p("ffn_gate_exps.weight"), c.NEmbd, c.NFFExp, c.NExpert)
		lw.upExps = l.experts(p("ffn_up_exps.weight"), c.NEmbd, c.NFFExp, c.NExpert)
		lw.downExps = l.experts(p("ffn_down_exps.weight"), c.NFFExp, c.NEmbd, c.NExpert)
		lw.gateInpShexp = l.vec(p("ffn_gate_inp_shexp.weight"), c.NEmbd)
		lw.gateShexp = l.mat(p("ffn_gate_shexp.weight"), c.NEmbd, c.NFFShexp)
		lw.upShexp = l.mat(p("ffn_up_shexp.weight"), c.NEmbd, c.NFFShexp)
		lw.downShexp = l.mat(p("ffn_down_shexp.weight"), c.NFFShexp, c.NEmbd)
	}
	if l.err != nil {
		return nil, l.err
	}
	return w, nil
}
