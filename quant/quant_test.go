package quant

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"
)

var allSupported = []Type{F32, F16, BF16, Q4_0, Q4_1, Q5_0, Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K,
	IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS}

// halfOffsets lists the fp16 fields inside one block of each type.
var halfOffsets = map[Type][]int{
	Q4_0: {0}, Q4_1: {0, 2}, Q5_0: {0}, Q5_1: {0, 2}, Q8_0: {0},
	Q2_K: {80, 82}, Q3_K: {108}, Q4_K: {0, 2}, Q5_K: {0, 2}, Q6_K: {208},
	IQ2_XXS: {0}, IQ2_XS: {0}, IQ2_S: {0}, IQ3_XXS: {0}, IQ3_S: {0}, IQ4_NL: {0}, IQ4_XS: {0},
}

// f32ToF16 converts normal-range values (truncating the mantissa).
func f32ToF16(f float32) uint16 {
	b := math.Float32bits(f)
	sign := uint16(b>>16) & 0x8000
	exp := int((b>>23)&0xff) - 127 + 15
	if f == 0 || exp <= 0 {
		return sign // flush tiny values to zero
	}
	if exp <= 0 || exp >= 31 {
		panic("f32ToF16: out of range")
	}
	return sign | uint16(exp)<<10 | uint16((b>>13)&0x3ff)
}

func randRow(rng *rand.Rand, t Type, n int) []byte {
	row := make([]byte, RowBytes(t, n))
	switch t {
	case F32:
		for i := 0; i < n; i++ {
			binary.LittleEndian.PutUint32(row[4*i:], math.Float32bits(float32(rng.NormFloat64())))
		}
		return row
	case F16:
		for i := 0; i < n; i++ {
			binary.LittleEndian.PutUint16(row[2*i:], f32ToF16(float32(rng.NormFloat64())))
		}
		return row
	case BF16:
		for i := 0; i < n; i++ {
			binary.LittleEndian.PutUint16(row[2*i:], uint16(math.Float32bits(float32(rng.NormFloat64()))>>16))
		}
		return row
	}
	rng.Read(row)
	bs := TypeSize(t)
	for blk := 0; blk < len(row)/bs; blk++ {
		for _, off := range halfOffsets[t] {
			v := float32(0.001 + 0.05*rng.Float64())
			if rng.Intn(4) == 0 {
				v = -v
			}
			binary.LittleEndian.PutUint16(row[blk*bs+off:], f32ToF16(v))
		}
	}
	return row
}

func randVec(rng *rand.Rand, n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	return x
}

func refDot(t Type, row []byte, x []float32) (float64, float64) {
	y := make([]float32, len(x))
	DequantRow(t, row, y)
	var s, a float64
	for i := range x {
		s += float64(y[i]) * float64(x[i])
		a += math.Abs(float64(y[i]) * float64(x[i]))
	}
	return s, a
}

func TestDotMatchesDequant(t *testing.T) {
	rng := rand.New(rand.NewSource(1))
	for _, typ := range allSupported {
		for _, nb := range []int{1, 3, 8} {
			n := nb * QK_K
			for trial := 0; trial < 20; trial++ {
				row := randRow(rng, typ, n)
				x := randVec(rng, n)
				want, mag := refDot(typ, row, x)
				got := Dot(typ, row, x)
				// float32 accumulation error bound relative to sum |y*x|.
				tol := 1e-5*mag + 1e-30
				if math.IsNaN(float64(got)) || math.Abs(float64(got)-want) > tol {
					t.Fatalf("%v n=%d trial=%d: Dot=%g want %g (tol %g)", typ, n, trial, got, want, tol)
				}
			}
		}
	}
}

func TestSizes(t *testing.T) {
	cases := map[Type][2]int{F32: {1, 4}, F16: {1, 2}, BF16: {1, 2}, Q8_0: {32, 34}, Q4_K: {256, 144},
		Q5_K: {256, 176}, Q6_K: {256, 210}, IQ2_XXS: {256, 66}, IQ2_XS: {256, 74}, IQ2_S: {256, 82},
		IQ3_XXS: {256, 98}, IQ3_S: {256, 110}, IQ4_NL: {32, 18}, IQ4_XS: {256, 136}, Q2_K: {256, 84}, Q3_K: {256, 110}}
	for typ, c := range cases {
		if BlockSize(typ) != c[0] || TypeSize(typ) != c[1] {
			t.Errorf("%v: got %d/%d want %d/%d", typ, BlockSize(typ), TypeSize(typ), c[0], c[1])
		}
	}
	if RowBytes(IQ2_XXS, 2048) != 8*66 {
		t.Error("RowBytes")
	}
	if IQ2_XXS.String() != "IQ2_XXS" || Type(99).String() != "Type(99)" {
		t.Error("String")
	}
	if len(iq2xxs_grid) != 256 || iq2xxs_grid[0] != 0x0808080808080808 || iq2s_grid[1023] == 0 {
		t.Error("grid tables")
	}
}

func TestHandBuiltBlocks(t *testing.T) {
	one := f32ToF16(1)
	// Q8_0: d=1, q=-16..15
	b := make([]byte, 34)
	binary.LittleEndian.PutUint16(b, one)
	for j := 0; j < 32; j++ {
		b[2+j] = byte(int8(j - 16))
	}
	y := make([]float32, 32)
	DequantRow(Q8_0, b, y)
	for j := range y {
		if y[j] != float32(j-16) {
			t.Fatalf("Q8_0[%d]=%v", j, y[j])
		}
	}
	// IQ4_NL: d=1, nibble j (low) and 15-j (high)
	b = make([]byte, 18)
	binary.LittleEndian.PutUint16(b, one)
	for j := 0; j < 16; j++ {
		b[2+j] = byte(j | (15-j)<<4)
	}
	DequantRow(IQ4_NL, b, y)
	for j := 0; j < 16; j++ {
		if y[j] != float32(kvalues_iq4nl[j]) || y[16+j] != float32(kvalues_iq4nl[15-j]) {
			t.Fatalf("IQ4_NL[%d]=%v,%v", j, y[j], y[16+j])
		}
	}
	// IQ2_XXS: d=1, grid 0 (all 8), no signs, scale nibble 0 -> 1*0.5*0.25*8 = 1.
	b = make([]byte, 66)
	binary.LittleEndian.PutUint16(b, one)
	y = make([]float32, 256)
	DequantRow(IQ2_XXS, b, y)
	for j := range y {
		if y[j] != 1 {
			t.Fatalf("IQ2_XXS[%d]=%v", j, y[j])
		}
	}
	// sign index 1 -> ksigns_iq2xs[1]=129 -> elements 0 and 7 negative in group 0
	binary.LittleEndian.PutUint32(b[2+4:], 1)
	DequantRow(IQ2_XXS, b, y)
	if y[0] != -1 || y[7] != -1 || y[1] != 1 || y[8] != 1 {
		t.Fatalf("IQ2_XXS signs: %v", y[:9])
	}
	// Q4_K: d=1, dmin=1, all scales=1 mins=0 except... use j<4 encoding: sc=q[j]&63, m=q[j+4]&63
	b = make([]byte, 144)
	binary.LittleEndian.PutUint16(b, one)
	binary.LittleEndian.PutUint16(b[2:], one)
	for j := 0; j < 4; j++ {
		b[4+j] = 2  // scale 2 for sub-blocks 0..3
		b[8+j] = 1  // min 1 for sub-blocks 0..3
		b[12+j] = 3 // sub-blocks 4..7: scale 3, min 0
	}
	for j := 0; j < 128; j++ {
		b[16+j] = 0x51 // low nibble 1, high nibble 5
	}
	DequantRow(Q4_K, b, y)
	// sub-block 0: 2*1-1 = 1; sub-block 1: 2*5-1 = 9; sub-blocks 4,5 (j=2): 3*1-0=3, 3*5=15
	if y[0] != 1 || y[32] != 9 || y[128] != 3 || y[160] != 15 {
		t.Fatalf("Q4_K: %v %v %v %v", y[0], y[32], y[128], y[160])
	}
	x := make([]float32, 256)
	for i := range x {
		x[i] = 1
	}
	want := float32(32 * (1 + 9 + 1 + 9 + 3 + 15 + 3 + 15))
	if got := Dot(Q4_K, b, x); got != want {
		t.Fatalf("Q4_K dot %v want %v", got, want)
	}
}

func TestFP16(t *testing.T) {
	cases := map[uint16]float32{0x3C00: 1, 0xC000: -2, 0x0001: 5.960464477539063e-08, 0x7BFF: 65504, 0x0000: 0}
	for h, want := range cases {
		if got := FP16ToF32(h); got != want {
			t.Errorf("FP16ToF32(%#x)=%v want %v", h, got, want)
		}
	}
	if !math.IsInf(float64(FP16ToF32(0x7C00)), 1) || !math.IsNaN(float64(FP16ToF32(0x7E00))) {
		t.Error("inf/nan")
	}
}

func TestMatVec(t *testing.T) {
	rng := rand.New(rand.NewSource(2))
	for _, typ := range []Type{IQ2_XXS, Q4_K, Q8_0, F32} {
		rows, cols := 77, 512
		w := randRow(rng, typ, rows*cols)
		x := randVec(rng, cols)
		out := make([]float32, rows)
		MatVec(typ, w, rows, cols, x, out)
		rb := RowBytes(typ, cols)
		for r := 0; r < rows; r++ {
			if want := Dot(typ, w[r*rb:(r+1)*rb], x); out[r] != want {
				t.Fatalf("%v row %d: %v want %v", typ, r, out[r], want)
			}
		}
	}
}
