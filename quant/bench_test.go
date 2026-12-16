package quant

import (
	"fmt"
	"math/rand"
	"runtime"
	"testing"
)

// Benchmarks report MB/s of quantized weight bytes read (b.SetBytes).

func benchMatVec(b *testing.B, t Type, rows, cols, procs int) {
	rng := rand.New(rand.NewSource(1))
	w := randRow(rng, t, rows*cols)
	x := randVec(rng, cols)
	out := make([]float32, rows)
	if procs > 0 {
		defer runtime.GOMAXPROCS(runtime.GOMAXPROCS(procs))
	}
	b.SetBytes(int64(len(w)))
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		MatVec(t, w, rows, cols, x, out)
	}
	b.ReportMetric(float64(rows*cols)*float64(b.N)/b.Elapsed().Seconds()/1e9, "Gweights/s")
}

// 2048x512 expert slice: ffn_gate_exps / ffn_up_exps of one expert
// (512 rows of 2048 columns).
func BenchmarkMatVecIQ2_XXS_Expert(b *testing.B) { benchMatVec(b, IQ2_XXS, 512, 2048, 0) }
func BenchmarkMatVecIQ2_XXS_Expert_1P(b *testing.B) {
	benchMatVec(b, IQ2_XXS, 512, 2048, 1)
}

// 2048x12288 Q4_K: attn_qkv_gate (12288 rows of 2048 columns).
func BenchmarkMatVecQ4_K_QKV(b *testing.B)    { benchMatVec(b, Q4_K, 12288, 2048, 0) }
func BenchmarkMatVecQ4_K_QKV_1P(b *testing.B) { benchMatVec(b, Q4_K, 12288, 2048, 1) }

// Single-row Dot for every supported type, 2048 columns, single thread.
func BenchmarkDot(b *testing.B) {
	for _, t := range allSupported {
		b.Run(t.String(), func(b *testing.B) {
			const cols, rows = 2048, 64
			rng := rand.New(rand.NewSource(1))
			w := randRow(rng, t, rows*cols)
			x := randVec(rng, cols)
			rb := RowBytes(t, cols)
			b.SetBytes(int64(rb))
			b.ResetTimer()
			var s float32
			for i := 0; i < b.N; i++ {
				r := i % rows
				s += Dot(t, w[r*rb:(r+1)*rb], x)
			}
			sink = s
			b.ReportMetric(float64(cols)*float64(b.N)/b.Elapsed().Seconds()/1e9, "Gweights/s")
		})
	}
}

var sink float32

func ExampleMatVec() {
	// One expert of a 3-D expert tensor [cols=2048, rows=512, n_expert]
	// is a plain row-major matrix: rows*RowBytes(t, cols) bytes.
	cols, rows := 256, 2
	w := make([]byte, rows*RowBytes(Q8_0, cols))
	x := make([]float32, cols)
	out := make([]float32, rows)
	MatVec(Q8_0, w, rows, cols, x, out)
	fmt.Println(out)
	// Output: [0 0]
}
