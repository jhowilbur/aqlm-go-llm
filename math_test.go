package main

import (
	"math"
	"math/rand"
	"testing"
)

func approx(a, b, tol float64) bool { return math.Abs(a-b) <= tol }

func TestDotProduct(t *testing.T) {
	got := DotProduct([]float32{1, 2, 3}, []float32{4, -5, 6})
	if got != 12 {
		t.Fatalf("DotProduct = %v, want 12", got)
	}
}

func TestSoftmaxSumsToOneAndKeepsOrder(t *testing.T) {
	big := []float32{1, 1000} // a large logit must not overflow to NaN/Inf
	Softmax(big)
	if !approx(float64(big[1]), 1, 1e-6) {
		t.Fatalf("large-logit softmax = %v", big)
	}

	x := []float32{1, 2, 3, 4}
	Softmax(x)
	var sum float64
	for _, v := range x {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			t.Fatalf("softmax produced %v", v)
		}
		sum += float64(v)
	}
	if !approx(sum, 1, 1e-5) {
		t.Fatalf("sum = %v, want 1", sum)
	}
	if !(x[3] > x[2] && x[2] > x[1] && x[1] > x[0]) {
		t.Fatalf("order not kept: %v", x)
	}

	y := []float32{0, 0}
	Softmax(y)
	if !approx(float64(y[0]), 0.5, 1e-6) {
		t.Fatalf("uniform softmax = %v", y)
	}
}

func TestSoftmaxAllocMatchesInPlace(t *testing.T) {
	x := []float32{-1, 0.5, 2, 7}
	a := softmax(x) // main.go version returns a new slice
	b := append([]float32(nil), x...)
	Softmax(b)
	for i := range a {
		if !approx(float64(a[i]), float64(b[i]), 1e-6) {
			t.Fatalf("softmax mismatch at %d: %v vs %v", i, a[i], b[i])
		}
	}
	if x[0] != -1 {
		t.Fatal("softmax() must not modify its input")
	}
}

func TestRMSNorm(t *testing.T) {
	x := []float32{3, 4}
	w := []float32{1, 2}
	dest := make([]float32, 2)
	RMSNorm(x, w, dest)
	rms := math.Sqrt((9.0+16.0)/2 + 1e-5)
	if !approx(float64(dest[0]), 3/rms, 1e-5) || !approx(float64(dest[1]), 2*4/rms, 1e-5) {
		t.Fatalf("RMSNorm = %v", dest)
	}
}

func TestSiLU(t *testing.T) {
	if SiLU(0) != 0 {
		t.Fatal("SiLU(0) != 0")
	}
	want := 2 / (1 + math.Exp(-2))
	if !approx(float64(SiLU(2)), want, 1e-6) {
		t.Fatalf("SiLU(2) = %v, want %v", SiLU(2), want)
	}
}

func TestRoPEPositionZeroIsIdentity(t *testing.T) {
	x := make([]float32, HeadDim)
	for i := range x {
		x[i] = float32(i) - 10
	}
	orig := append([]float32(nil), x...)
	applyRoPE(x, 0, HeadDim)
	for i := range x {
		if !approx(float64(x[i]), float64(orig[i]), 1e-6) {
			t.Fatalf("pos 0 changed x[%d]: %v -> %v", i, orig[i], x[i])
		}
	}
}

// RoPE is a rotation of each (i, i+half) pair, so it must keep each pair's length.
func TestRoPEPreservesPairNorms(t *testing.T) {
	r := rand.New(rand.NewSource(1))
	x := make([]float32, HeadDim)
	for i := range x {
		x[i] = r.Float32()*2 - 1
	}
	orig := append([]float32(nil), x...)
	applyRoPE(x, 1234, HeadDim)
	half := HeadDim / 2
	changed := false
	for i := 0; i < half; i++ {
		before := math.Hypot(float64(orig[i]), float64(orig[i+half]))
		after := math.Hypot(float64(x[i]), float64(x[i+half]))
		if !approx(before, after, 1e-5) {
			t.Fatalf("pair %d length %v -> %v", i, before, after)
		}
		if x[i] != orig[i] {
			changed = true
		}
	}
	if !changed {
		t.Fatal("RoPE at pos 1234 did not rotate anything")
	}
}
