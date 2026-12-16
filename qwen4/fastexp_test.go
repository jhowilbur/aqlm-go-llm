package qwen4

import (
	"math"
	"testing"
)

func TestExpf(t *testing.T) {
	worst := 0.0
	for x := float32(-87); x < 88; x += 0.0007 {
		want := math.Exp(float64(x))
		got := float64(expf(x))
		if rel := math.Abs(got-want) / want; rel > worst {
			worst = rel
		}
	}
	if worst > 4e-7 {
		t.Fatalf("expf worst relative error %g", worst)
	}
	t.Logf("worst relative error %.3g", worst)
}

func BenchmarkSigmoid(b *testing.B) {
	x := make([]float32, 8192)
	for i := range x {
		x[i] = float32(i%200)/20 - 5
	}
	var s float32
	for i := 0; i < b.N; i++ {
		for _, v := range x {
			s += sigmoid(v)
		}
	}
	_ = s
}
