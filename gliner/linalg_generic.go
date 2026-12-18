//go:build !(goexperiment.simd && amd64)

package gliner

// SIMD reports which vector kernel the encoder uses.
const SIMD = "none"

func dot(a, b []float32) float32 { return dotGeneric(a, b) }

func kernel(out, x []float32, k int, w []float32, ws, n int, b []float32, i, rows, j int) {
	tileGeneric(out, x, k, w, ws, n, b, i, rows, j, tileN)
}

func geluSlice(x []float32) { geluGeneric(x) }

func expSub(x []float32, m float32) float32 { return expSubGeneric(x, m) }
