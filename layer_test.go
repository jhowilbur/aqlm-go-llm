package main

import (
	"encoding/binary"
	"encoding/json"
	"math"
	"math/rand"
	"testing"

	"github.com/nlpodyssey/safetensors"
)

// randomLayer builds a small AQLM 2x8 layer with random codebooks, codes and scales.
func randomLayer(r *rand.Rand, rows, inDim int) *Layer {
	l := &Layer{M: 2, Entries: 256, VectorLength: 8}
	l.Codebooks = make([]float32, l.M*l.Entries*l.VectorLength)
	for i := range l.Codebooks {
		l.Codebooks[i] = r.Float32()*2 - 1
	}
	l.Scales = make([]float32, rows)
	for i := range l.Scales {
		l.Scales[i] = r.Float32() + 0.5
	}
	l.Codes = make([]uint8, rows*(inDim/l.VectorLength)*l.M)
	for i := range l.Codes {
		l.Codes[i] = uint8(r.Intn(256))
	}
	return l
}

// naiveMatVec dequantizes every weight with GetWeight and multiplies directly.
func naiveMatVec(l *Layer, in []float32, rows int) []float32 {
	out := make([]float32, rows)
	for row := 0; row < rows; row++ {
		var s float64
		for c := range in {
			s += float64(l.GetWeight(row, c, len(in))) * float64(in[c])
		}
		out[row] = float32(s)
	}
	return out
}

func checkClose(t *testing.T, name string, got, want []float32) {
	t.Helper()
	for i := range want {
		tol := 1e-3 * math.Max(1, math.Abs(float64(want[i])))
		if math.Abs(float64(got[i]-want[i])) > tol {
			t.Fatalf("%s row %d: got %v want %v", name, i, got[i], want[i])
		}
	}
}

func TestMatVecMatchesNaiveDequantization(t *testing.T) {
	r := rand.New(rand.NewSource(42))
	// Odd row counts check the work split; 2048 matches the real hidden size.
	for _, tc := range []struct{ rows, in int }{{37, 64}, {512, 2048}, {3, 8}} {
		l := randomLayer(r, tc.rows, tc.in)
		in := make([]float32, tc.in)
		for i := range in {
			in[i] = r.Float32()*2 - 1
		}
		want := naiveMatVec(l, in, tc.rows)

		gotBuf := make([]float32, tc.rows)
		l.ParallelMatVecBuffered(in, gotBuf, make([]float32, 1024*2*256))
		checkClose(t, "buffered", gotBuf, want)

		// A too-small LUT buffer must fall back to allocating, not corrupt results.
		gotSmall := make([]float32, tc.rows)
		l.ParallelMatVecBuffered(in, gotSmall, make([]float32, 1))
		checkClose(t, "buffered-small-lut", gotSmall, want)

		gotPar := make([]float32, tc.rows)
		l.ParallelMatVec(in, gotPar)
		checkClose(t, "parallel", gotPar, want)
	}
}

func TestBytesToFloat32(t *testing.T) {
	vals := []float32{1.5, -2, 0, 65504}

	f32 := make([]byte, 4*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint32(f32[i*4:], math.Float32bits(v))
	}
	bf16 := make([]byte, 2*len(vals))
	for i, v := range vals {
		binary.LittleEndian.PutUint16(bf16[i*2:], uint16(math.Float32bits(v)>>16))
	}
	// IEEE half: 1.5=0x3E00, -2=0xC000, 0=0x0000, 65504=0x7BFF
	f16 := make([]byte, 2*len(vals))
	for i, h := range []uint16{0x3E00, 0xC000, 0x0000, 0x7BFF} {
		binary.LittleEndian.PutUint16(f16[i*2:], h)
	}

	for name, got := range map[string][]float32{
		"F32":  BytesToFloat32(f32, len(vals), safetensors.F32),
		"BF16": BytesToFloat32(bf16, len(vals), safetensors.BF16),
		"F16":  BytesToFloat32(f16, len(vals), safetensors.F16),
	} {
		if name == "BF16" {
			if got[3] != 65280 {
				t.Errorf("BF16 65504 truncates to %v, want 65280", got[3])
			}
			for i := 0; i < 3; i++ {
				if got[i] != vals[i] {
					t.Errorf("BF16[%d] = %v, want %v", i, got[i], vals[i])
				}
			}
			continue
		}
		for i := range vals {
			if got[i] != vals[i] {
				t.Errorf("%s[%d] = %v, want %v", name, i, got[i], vals[i])
			}
		}
	}

	// Smallest positive F16 subnormal is 2^-24.
	sub := BytesToFloat32([]byte{0x01, 0x00}, 1, safetensors.F16)[0]
	if sub != float32(math.Pow(2, -24)) {
		t.Errorf("F16 subnormal = %v", sub)
	}
}

// buildSafetensors writes a safetensors file in memory.
type tensorSpec struct {
	name  string
	dtype string
	shape []int
	data  []byte
}

func buildSafetensors(t *testing.T, specs []tensorSpec) safetensors.SafeTensors {
	t.Helper()
	header := map[string]any{}
	var blob []byte
	for _, s := range specs {
		header[s.name] = map[string]any{
			"dtype": s.dtype, "shape": s.shape,
			"data_offsets": []int{len(blob), len(blob) + len(s.data)},
		}
		blob = append(blob, s.data...)
	}
	h, err := json.Marshal(header)
	if err != nil {
		t.Fatal(err)
	}
	buf := make([]byte, 8)
	binary.LittleEndian.PutUint64(buf, uint64(len(h)))
	buf = append(append(buf, h...), blob...)
	st, err := safetensors.Deserialize(buf)
	if err != nil {
		t.Fatalf("deserialize: %v", err)
	}
	return st
}

func f32Bytes(v []float32) []byte {
	b := make([]byte, 4*len(v))
	for i, x := range v {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(x))
	}
	return b
}

func TestLoadAQLMRoundTrip(t *testing.T) {
	r := rand.New(rand.NewSource(7))
	const rows, in = 16, 32
	src := randomLayer(r, rows, in)
	shapeCodes := []int{rows, in / 8, 2}

	u16 := make([]byte, 2*len(src.Codes))
	for i, c := range src.Codes {
		binary.LittleEndian.PutUint16(u16[i*2:], uint16(c))
	}

	for name, codes := range map[string]tensorSpec{
		"uint8": {"p.codes", "U8", shapeCodes, append([]byte(nil), src.Codes...)},
		"int16": {"p.codes", "I16", shapeCodes, u16},
	} {
		st := buildSafetensors(t, []tensorSpec{
			{"p.codebooks", "F32", []int{2, 256, 1, 8}, f32Bytes(src.Codebooks)},
			{"p.scales", "F32", []int{rows, 1, 1, 1}, f32Bytes(src.Scales)},
			codes,
		})
		got, err := LoadAQLM(st, "p")
		if err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if string(got.Codes) != string(src.Codes) {
			t.Fatalf("%s: codes differ", name)
		}
		for i := range src.Scales {
			if got.Scales[i] != src.Scales[i] {
				t.Fatalf("%s: scale %d differs", name, i)
			}
		}
		for i := range src.Codebooks {
			if got.Codebooks[i] != src.Codebooks[i] {
				t.Fatalf("%s: codebook %d differs", name, i)
			}
		}
	}

	if _, err := LoadAQLM(buildSafetensors(t, nil), "missing"); err == nil {
		t.Fatal("expected an error for a missing layer")
	}
}

func TestProjectLogitsMatchesNaive(t *testing.T) {
	r := rand.New(rand.NewSource(3))
	const vocab, dim = 101, 16
	state := make([]float32, dim)
	head := make([]float32, vocab*dim)
	for i := range state {
		state[i] = r.Float32()
	}
	for i := range head {
		head[i] = r.Float32() - 0.5
	}
	got := projectLogits(state, head, vocab, dim)
	for v := 0; v < vocab; v++ {
		want := DotProduct(state, head[v*dim:(v+1)*dim])
		if math.Abs(float64(got[v]-want)) > 1e-5 {
			t.Fatalf("logit %d = %v, want %v", v, got[v], want)
		}
	}
}

func TestQuickSortDescending(t *testing.T) {
	r := rand.New(rand.NewSource(9))
	probs := make([]float32, 500)
	idx := make([]int, len(probs))
	for i := range probs {
		probs[i] = r.Float32()
		idx[i] = i
	}
	quickSort(idx, probs, 0, len(idx)-1)
	for i := 1; i < len(idx); i++ {
		if probs[idx[i-1]] < probs[idx[i]] {
			t.Fatalf("not descending at %d", i)
		}
	}
}

func TestSampleTopPPicksDominantToken(t *testing.T) {
	for i := 0; i < 50; i++ {
		logits := []float32{0, 1, 25, 0.5, -3}
		if got := SampleTopP(logits, 0.9, 0.7); got != 2 {
			t.Fatalf("sampled %d, want 2", got)
		}
	}
}

func TestSampleTopPStaysInNucleus(t *testing.T) {
	// Tokens 0 and 1 hold ~99.99% of the mass; with top-p 0.5 only token 0 is allowed.
	for i := 0; i < 200; i++ {
		logits := []float32{10, 9.9, -10, -10}
		if got := SampleTopP(logits, 0.5, 1); got != 0 {
			t.Fatalf("sampled %d outside the 0.5 nucleus", got)
		}
	}
}
