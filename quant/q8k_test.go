package quant

import (
	"math"
	"math/rand"
	"testing"
)

// TestDotQ8K checks the integer kernels against the dequantized row times the dequantized
// q8_K vector (exact up to float rounding), and against the float Dot (within q8 noise).
func TestDotQ8K(t *testing.T) {
	rng := rand.New(rand.NewSource(7))
	for _, typ := range []Type{IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS} {
		for _, n := range []int{256, 512, 2048} {
			for trial := 0; trial < 20; trial++ {
				row := randRow(rng, typ, n)
				x := randVec(rng, n)
				var v Q8K
				QuantizeQ8K(x, &v)
				w := make([]float32, n)
				DequantRow(typ, row, w)
				var ref, flt float64
				for i := range w {
					ref += float64(w[i]) * float64(v.Q[i]) * float64(v.D[i/QK_K])
					flt += float64(w[i]) * float64(x[i])
				}
				got := float64(DotQ8K(typ, row, v.Q, v.D))
				scale := 0.0
				for i := range w {
					scale += math.Abs(float64(w[i]) * float64(x[i]))
				}
				if math.Abs(got-ref) > 1e-4*scale+1e-6 {
					t.Fatalf("%v n=%d: DotQ8K=%g, exact q8 ref=%g", typ, n, got, ref)
				}
				if math.Abs(got-flt) > 0.03*scale {
					t.Fatalf("%v n=%d: DotQ8K=%g, float=%g (scale %g)", typ, n, got, flt, scale)
				}
			}
		}
	}
	t.Logf("SIMD kernels: %v", SIMDQ8K)
}

func BenchmarkDotQ8K(b *testing.B) {
	rng := rand.New(rand.NewSource(1))
	for _, typ := range []Type{IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS} {
		row := randRow(rng, typ, 2048)
		x := randVec(rng, 2048)
		var v Q8K
		QuantizeQ8K(x, &v)
		b.Run(typ.String()+"/int", func(b *testing.B) {
			b.SetBytes(int64(len(row)))
			for i := 0; i < b.N; i++ {
				DotQ8K(typ, row, v.Q, v.D)
			}
		})
		b.Run(typ.String()+"/float", func(b *testing.B) {
			b.SetBytes(int64(len(row)))
			for i := 0; i < b.N; i++ {
				Dot(typ, row, x)
			}
		})
	}
}
