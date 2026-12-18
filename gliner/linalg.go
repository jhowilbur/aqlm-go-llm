package gliner

import (
	"math"

	"aqlm-inference/par"
)

// Dense float32 building blocks. Every product is out[m, n] = x[m, k] · wt[k, n] (+ bias):
// weights are stored transposed ([in, out]) at load time, so the inner kernel broadcasts one
// x value and multiplies it into a row of 32 outputs held in vector registers. That needs
// 8 accumulators for a 4x32 tile, which fits the 16 vector registers Go's compiler uses
// (a dot-product formulation with 16 accumulators spilled to the stack and ran ~3x slower).

const (
	tileM = 4
	tileN = 32
)

// gemm computes out[m, n] = x[m, k] · wt[k, n] + b (b may be nil), in parallel over
// column blocks.
func gemm(out, x []float32, m, k int, wt []float32, n int, b []float32) {
	const block = 2 * tileN
	nb := (n + block - 1) / block
	grain := 1
	if m*n*k < 1<<17 {
		grain = nb // too small to be worth splitting
	}
	par.Default().For(nb, grain, func(lo, hi int) {
		gemmCols(out, x, m, k, wt, n, b, lo*block, min(hi*block, n))
	})
}

// pack lays wt[k, n] (n a multiple of 32) out as n/32 contiguous panels of [k, 32], so the
// kernel streams each panel sequentially instead of striding n floats (one memory page
// for every k step of a wide matrix) between rows.
func pack(wt []float32, k, n int) []float32 {
	p := make([]float32, len(wt))
	for jb := 0; jb < n/tileN; jb++ {
		for r := 0; r < k; r++ {
			copy(p[(jb*k+r)*tileN:], wt[r*n+jb*tileN:r*n+jb*tileN+tileN])
		}
	}
	return p
}

// gemmPacked is gemm for weights packed by pack.
func gemmPacked(out, x []float32, m, k int, wp []float32, n int, b []float32) {
	np := n / tileN
	grain := 1
	if m*n*k < 1<<17 {
		grain = np
	}
	par.Default().For(np, grain, func(lo, hi int) {
		for jb := lo; jb < hi; jb++ {
			w := wp[jb*k*tileN : (jb+1)*k*tileN]
			for i := 0; i < m; i += tileM {
				kernel(out, x, k, w, tileN, n, b, i, min(tileM, m-i), jb*tileN)
			}
		}
	})
}

// gemmCols fills out[:, j0:j1] on the calling goroutine.
func gemmCols(out, x []float32, m, k int, wt []float32, n int, b []float32, j0, j1 int) {
	for i := 0; i < m; i += tileM {
		rows := min(tileM, m-i)
		j := j0
		for ; j+tileN <= j1; j += tileN {
			kernel(out, x, k, wt[j:], n, n, b, i, rows, j)
		}
		if j < j1 {
			tileGeneric(out, x, k, wt[j:], n, n, b, i, rows, j, j1-j)
		}
	}
}

// tileGeneric computes out[i:i+rows, j:j+cols] with plain loops; row p of the weight
// tile is w[p*ws : p*ws+cols].
func tileGeneric(out, x []float32, k int, w []float32, ws, n int, b []float32, i, rows, j, cols int) {
	for r := 0; r < rows; r++ {
		o := out[(i+r)*n+j : (i+r)*n+j+cols]
		if b != nil {
			copy(o, b[j:j+cols])
		} else {
			clear(o)
		}
		xr := x[(i+r)*k : (i+r+1)*k]
		for p, xv := range xr {
			wr := w[p*ws : p*ws+cols]
			for c := range o {
				o[c] += xv * wr[c]
			}
		}
	}
}

// transpose returns w[rows, cols] as [cols, rows].
func transpose(w []float32, rows, cols int) []float32 {
	t := make([]float32, len(w))
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			t[c*rows+r] = w[r*cols+c]
		}
	}
	return t
}

func dotGeneric(a, b []float32) float32 {
	var s0, s1, s2, s3 float32
	n := len(a)
	b = b[:n]
	i := 0
	for ; i+4 <= n; i += 4 {
		s0 += a[i] * b[i]
		s1 += a[i+1] * b[i+1]
		s2 += a[i+2] * b[i+2]
		s3 += a[i+3] * b[i+3]
	}
	for ; i < n; i++ {
		s0 += a[i] * b[i]
	}
	return (s0 + s1) + (s2 + s3)
}

// layerNorm normalises each row of x[m, d] in place: (x-mean)/sqrt(var+eps)*g + b.
func layerNorm(x []float32, m, d int, g, b []float32, eps float32) {
	for i := 0; i < m; i++ {
		row := x[i*d : (i+1)*d]
		var mean float64
		for _, v := range row {
			mean += float64(v)
		}
		mean /= float64(d)
		var vr float64
		for _, v := range row {
			e := float64(v) - mean
			vr += e * e
		}
		vr /= float64(d)
		inv := 1 / math.Sqrt(vr+float64(eps))
		for j, v := range row {
			row[j] = float32((float64(v)-mean)*inv)*g[j] + b[j]
		}
	}
}

// gelu is DeBERTa's erf GELU, x·(1+erf(x/√2))/2, with a float32 erf.
func gelu(x []float32) {
	par.Default().For(len(x), 1<<14, func(lo, hi int) { geluSlice(x[lo:hi]) })
}

func relu(x []float32) {
	for i, v := range x {
		if v < 0 {
			x[i] = 0
		}
	}
}

func sigmoid(x float32) float32 { return float32(1 / (1 + math.Exp(-float64(x)))) }

// softmaxRow normalises x in place.
func softmaxRow(x []float32) {
	mx := x[0]
	for _, v := range x {
		mx = max(mx, v)
	}
	inv := 1 / expSub(x, mx)
	for i := range x {
		x[i] *= inv
	}
}
