package gliner

import (
	"math"
	"testing"
)

// TestVectorMath checks the float32 erf/exp used by GELU and softmax
// against float64 math on a dense grid, through the same entry points
// the encoder calls (SIMD when built with it).
func TestVectorMath(t *testing.T) {
	const n = 20001
	x := make([]float32, n)
	for i := range x {
		x[i] = -12 + 24*float32(i)/(n-1)
	}
	g := append([]float32(nil), x...)
	geluSlice(g)
	var worst float64
	for i, v := range x {
		want := 0.5 * float64(v) * (1 + math.Erf(float64(v)/math.Sqrt2))
		worst = max(worst, math.Abs(float64(g[i])-want)/max(1, math.Abs(want)))
	}
	if worst > 2e-6 {
		t.Errorf("gelu max rel err %.3g", worst)
	}

	e := make([]float32, n)
	for i := range e {
		e[i] = -80 + 80*float32(i)/(n-1)
	}
	sum := expSub(e, 0)
	var want, worstE float64
	for i := range e {
		x := -80 + 80*float64(float32(i)/(n-1))
		w := math.Exp(float64(float32(x)))
		want += w
		worstE = max(worstE, math.Abs(float64(e[i])-w)/w)
	}
	if worstE > 1e-5 || math.Abs(float64(sum)-want)/want > 1e-5 {
		t.Errorf("exp max rel err %.3g, sum %v want %v", worstE, sum, want)
	}
}
