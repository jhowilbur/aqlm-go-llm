package gguf

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand"
	"os"
	"path/filepath"
	"testing"

	"aqlm-inference/quant"
)

// The oracle was produced by llama.cpp b13171 gguf-py (GGUFReader +
// gguf.quants.dequantize) reading a few rows of one or two tensors of every
// type in each model file. Override the directory with QUANT_ORACLE_DIR.
func oracleDir() string {
	if d := os.Getenv("QUANT_ORACLE_DIR"); d != "" {
		return d
	}
	return "testdata/quant-oracle"
}

type oracleCase struct {
	File       string `json:"file"`
	Tensor     string `json:"tensor"`
	Type       string `json:"type"`
	TypeID     uint32 `json:"type_id"`
	Dims       []int  `json:"dims"`
	DataOffset int64  `json:"data_offset"`
	Rows       []int  `json:"rows"`
	Bin        string `json:"bin"`
}

func TestModelOracle(t *testing.T) {
	if testing.Short() {
		t.Skip("model oracle skipped in -short mode")
	}
	dir := oracleDir()
	mb, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Skipf("no oracle manifest: %v", err)
	}
	var cases []oracleCase
	if err := json.Unmarshal(mb, &cases); err != nil {
		t.Fatal(err)
	}
	opened := map[string]*File{}
	defer func() {
		for _, f := range opened {
			f.Close()
		}
	}()
	open := func(path string) *File {
		key := path
		if m := splitRe.FindStringSubmatch(path); m != nil {
			key = m[1] // all parts share one File
		}
		if f, ok := opened[key]; ok {
			return f
		}
		f, err := Open(path)
		if err != nil {
			t.Fatalf("Open(%s): %v", path, err)
		}
		opened[key] = f
		return f
	}
	rng := rand.New(rand.NewSource(7))
	worst := map[string]float64{}
	for _, c := range cases {
		if _, err := os.Stat(c.File); err != nil {
			t.Logf("skip %s: %v", c.File, err)
			continue
		}
		f := open(c.File)
		tn, ok := f.Tensors[c.Tensor]
		if !ok {
			t.Fatalf("%s: tensor %s missing", c.File, c.Tensor)
		}
		if f.Paths[tn.Split] != c.File || tn.Offset != c.DataOffset {
			t.Fatalf("%s: located in %s@%d, gguf-py says %s@%d", c.Tensor, f.Paths[tn.Split], tn.Offset, c.File, c.DataOffset)
		}
		if uint32(tn.Type) != c.TypeID || tn.Type.String() != c.Type {
			t.Fatalf("%s: type %v, gguf-py says %s(%d)", c.Tensor, tn.Type, c.Type, c.TypeID)
		}
		if len(tn.Dims) != len(c.Dims) {
			t.Fatalf("%s: dims %v want %v", c.Tensor, tn.Dims, c.Dims)
		}
		for i := range c.Dims {
			if tn.Dims[i] != c.Dims[i] {
				t.Fatalf("%s: dims %v want %v", c.Tensor, tn.Dims, c.Dims)
			}
		}
		want := readF32(t, filepath.Join(dir, c.Bin))
		cols := tn.Cols()
		got := make([]float32, cols)
		for i, r := range c.Rows {
			w := want[i*cols : (i+1)*cols]
			quant.DequantRow(tn.Type, tn.Row(r), got)
			e := maxRelErr(got, w)
			if e > 1e-6 {
				t.Fatalf("%s row %d: max rel err %g", c.Tensor, r, e)
			}
			worst[c.Type] = math.Max(worst[c.Type], e)
			if !quant.Supported(tn.Type) {
				continue
			}
			x := make([]float32, cols)
			for j := range x {
				x[j] = float32(rng.NormFloat64())
			}
			var ref, mag float64
			for j := range x {
				ref += float64(w[j]) * float64(x[j])
				mag += math.Abs(float64(w[j]) * float64(x[j]))
			}
			d := float64(quant.Dot(tn.Type, tn.Row(r), x))
			if math.Abs(d-ref) > 1e-5*mag+1e-30 {
				t.Fatalf("%s row %d: Dot=%g oracle=%g", c.Tensor, r, d, ref)
			}
			if len(tn.Dims) == 3 {
				// The same row through Expert(): MatVec over the expert
				// slice must reproduce Dot for that row.
				rowsPer := tn.Dims[1]
				e, k := r/rowsPer, r%rowsPer
				data, rows, ecols := tn.Expert(e)
				if rows != rowsPer || ecols != cols {
					t.Fatalf("Expert dims %dx%d", rows, ecols)
				}
				rb := tn.RowBytes()
				quant.DequantRow(tn.Type, data[k*rb:(k+1)*rb], got)
				if maxRelErr(got, w) > 1e-6 {
					t.Fatalf("%s expert %d row %d mismatch", c.Tensor, e, k)
				}
				out := make([]float32, rows)
				quant.MatVec(tn.Type, data, rows, cols, x, out)
				if out[k] != float32(d) {
					t.Fatalf("%s expert %d row %d: MatVec %g Dot %g", c.Tensor, e, k, out[k], d)
				}
			}
		}
	}
	for typ, e := range worst {
		t.Logf("%-8s max rel err vs gguf-py: %.2e", typ, e)
	}
}

func readF32(t *testing.T, path string) []float32 {
	b, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	out := make([]float32, len(b)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return out
}

func maxRelErr(got, want []float32) float64 {
	var maxAbs float64
	for _, w := range want {
		maxAbs = math.Max(maxAbs, math.Abs(float64(w)))
	}
	var worst float64
	for i := range want {
		g, w := float64(got[i]), float64(want[i])
		if math.IsNaN(g) || math.IsNaN(w) {
			if math.IsNaN(g) != math.IsNaN(w) {
				return math.Inf(1)
			}
			continue
		}
		den := math.Max(math.Abs(w), maxAbs*1e-6)
		if den == 0 {
			den = 1
		}
		worst = math.Max(worst, math.Abs(g-w)/den)
	}
	return worst
}

// TestModelMetadata checks the tokenizer arrays and a few typed getters on
// the real split model.
func TestModelMetadata(t *testing.T) {
	if testing.Short() {
		t.Skip("skipped in -short mode")
	}
	path := os.Getenv("QWEN4_MODEL")
	if path == "" {
		path = "../models/qwen4/Qwen4-35B-A3B-UD-IQ2_XXS-00001-of-00002.gguf"
	}
	if _, err := os.Stat(path); err != nil {
		t.Skip(err)
	}
	f, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	if len(f.Paths) != 2 || len(f.Tensors) != 912 {
		t.Fatalf("paths=%d tensors=%d", len(f.Paths), len(f.Tensors))
	}
	if n := len(f.Strings("tokenizer.ggml.tokens")); n != 248320 {
		t.Errorf("tokens: %d", n)
	}
	if n := len(f.Strings("tokenizer.ggml.merges")); n != 247587 {
		t.Errorf("merges: %d", n)
	}
	if n := len(f.Int32s("tokenizer.ggml.token_type")); n != 248320 {
		t.Errorf("token_type: %d", n)
	}
	arch, _ := f.String("general.architecture")
	if n, ok := f.Uint(arch + ".expert_count"); !ok || n != 256 {
		t.Errorf("expert_count %v %v", n, ok)
	}
	if v, ok := f.Float(arch + ".attention.layer_norm_rms_epsilon"); !ok || math.Abs(v-1e-6) > 1e-12 {
		t.Errorf("eps %v %v", v, ok)
	}
	if b := f.Uints(arch + ".attention.recurrent_layers"); len(b) != 41 || b[0] != 1 || b[3] != 0 {
		t.Errorf("recurrent_layers %v", b)
	}
	tn := f.Tensors["per_layer_token_embd.weight"]
	if tn == nil || tn.Split != 1 {
		t.Fatalf("per_layer_token_embd in split %v", tn)
	}
}
