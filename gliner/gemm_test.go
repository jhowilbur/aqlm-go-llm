package gliner

import (
	"math/rand"
	"testing"
)

func TestGemmMatchesNaive(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	for _, sz := range [][3]int{{1, 7, 5}, {5, 33, 70}, {4, 64, 32}, {13, 768, 100}, {204, 64, 407}, {7, 96, 64}, {205, 768, 3072}} {
		m, k, n := sz[0], sz[1], sz[2]
		x, wt, b := make([]float32, m*k), make([]float32, k*n), make([]float32, n)
		for i := range x {
			x[i] = r.Float32() - 0.5
		}
		for i := range wt {
			wt[i] = r.Float32() - 0.5
		}
		for i := range b {
			b[i] = r.Float32()
		}
		got := make([]float32, m*n)
		gemm(got, x, m, k, wt, n, b)
		if n%tileN == 0 { // also check the packed path, which must agree exactly
			gp := make([]float32, m*n)
			gemmPacked(gp, x, m, k, pack(wt, k, n), n, b)
			for i := range gp {
				if gp[i] != got[i] {
					t.Fatalf("%v: packed out[%d] = %v, unpacked %v", sz, i, gp[i], got[i])
				}
			}
		}
		for i := 0; i < m; i++ {
			for j := 0; j < n; j++ {
				var s float64
				for p := 0; p < k; p++ {
					s += float64(x[i*k+p]) * float64(wt[p*n+j])
				}
				s += float64(b[j])
				if d := float64(got[i*n+j]) - s; d > 1e-4 || d < -1e-4 {
					t.Fatalf("%v: out[%d,%d] = %v, want %v", sz, i, j, got[i*n+j], s)
				}
			}
		}
	}
}

func benchGemm(b *testing.B, m, k, n int, parallel bool) {
	x, wt, out := make([]float32, m*k), make([]float32, k*n), make([]float32, m*n)
	b.SetBytes(int64(2 * m * k * n)) // reported "MB/s" = MFLOP/s
	for i := 0; i < b.N; i++ {
		if parallel {
			gemm(out, x, m, k, wt, n, nil)
		} else {
			gemmCols(out, x, m, k, wt, n, nil, 0, n)
		}
	}
}

func BenchmarkGemm1Core(b *testing.B)  { benchGemm(b, 204, 768, 768, false) }
func BenchmarkGemmPool(b *testing.B)   { benchGemm(b, 204, 768, 768, true) }
func BenchmarkGemmFFPool(b *testing.B) { benchGemm(b, 204, 768, 3072, true) }
