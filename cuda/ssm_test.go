package cuda

import (
	"math"
	"math/rand"
	"testing"
)

func sig(x float64) float64 { return 1 / (1 + math.Exp(-x)) }

// TestSSMKernels checks ssm_conv and ssm_delta against a direct CPU implementation over a few
// steps (the state carries over between steps).
func TestSSMKernels(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(SSMPTX)
	if err != nil {
		t.Fatal(err)
	}
	conv, _ := mod.Function("ssm_conv")
	delta, _ := mod.Function("ssm_delta")
	const S, nK, nV, K = 128, 16, 32, 4
	keyDim, valDim := S*nK, S*nV
	ch := 2*keyDim + valDim
	eps := float32(1e-6)
	scale := float32(1 / math.Sqrt(S))
	rng := rand.New(rand.NewSource(9))
	rnd := func(n int, s float64) []float32 {
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * s)
		}
		return v
	}
	w := rnd(ch*K, 0.5)
	dt := rnd(nV, 1)
	A := make([]float32, nV)
	for i := range A {
		A[i] = -float32(rng.Float64()*2 + 0.1)
	}
	nw := rnd(S, 1)
	hist := make([]float32, (K-1)*ch)
	st := make([]float32, nV*S*S)

	bufs := map[string]*Buffer{}
	alloc := func(name string, n int) *Buffer { b, _ := d.Alloc(4 * n); bufs[name] = b; return b }
	qkvB, histB, wB, coB := alloc("qkv", ch), alloc("hist", len(hist)), alloc("w", len(w)), alloc("co", ch)
	zB, baB, stB, dtB := alloc("z", valDim), alloc("ba", 2*nV), alloc("st", len(st)), alloc("dt", nV)
	AB, nwB, oB := alloc("A", nV), alloc("nw", S), alloc("o", valDim)
	Upload(d, histB, 0, hist)
	Upload(d, wB, 0, w)
	Upload(d, stB, 0, st)
	Upload(d, dtB, 0, dt)
	Upload(d, AB, 0, A)
	Upload(d, nwB, 0, nw)

	for step := 0; step < 3; step++ {
		qkv := rnd(ch, 1)
		z := rnd(valDim, 1)
		ba := rnd(2*nV, 1)
		Upload(d, qkvB, 0, qkv)
		Upload(d, zB, 0, z)
		Upload(d, baB, 0, ba)
		must(t, conv.Launch([3]uint32{uint32((ch + 255) / 256), 1, 1}, [3]uint32{256, 1, 1}, 0, qkvB.Ptr, histB.Ptr, wB.Ptr, coB.Ptr, uint32(ch)))
		must(t, delta.Launch([3]uint32{nV, 1, 1}, [3]uint32{512, 1, 1}, 0, coB.Ptr, zB.Ptr, baB.Ptr, stB.Ptr, dtB.Ptr, AB.Ptr, nwB.Ptr, oB.Ptr, uint32(nK), uint32(nV), eps, scale))
		got := make([]float32, valDim)
		must(t, Download(d, oB, 0, got))

		// CPU reference
		co := make([]float64, ch)
		for c := 0; c < ch; c++ {
			acc := 0.0
			for k := 0; k < K-1; k++ {
				acc += float64(w[c*K+k]) * float64(hist[k*ch+c])
			}
			acc += float64(w[c*K+K-1]) * float64(qkv[c])
			co[c] = acc * sig(acc)
		}
		copy(hist, hist[ch:])
		copy(hist[(K-2)*ch:], qkv)
		norm := func(v []float64) {
			ss := 0.0
			for _, x := range v {
				ss += x * x
			}
			s := 1 / math.Sqrt(ss+float64(eps))
			for i := range v {
				v[i] *= s
			}
		}
		q, k, v := co[:keyDim], co[keyDim:2*keyDim], co[2*keyDim:]
		for h := 0; h < nK; h++ {
			norm(q[h*S : (h+1)*S])
			norm(k[h*S : (h+1)*S])
		}
		want := make([]float64, valDim)
		for h := 0; h < nV; h++ {
			kh := h % nK
			a := float64(ba[nV+h] + dt[h])
			sp := math.Log1p(math.Exp(a))
			if a > 20 {
				sp = a
			}
			decay := math.Exp(sp * float64(A[h]))
			b := sig(float64(ba[h]))
			o := make([]float64, S)
			for j := 0; j < S; j++ {
				row := st[(h*S+j)*S : (h*S+j+1)*S]
				var d1 float64
				for i := range row {
					row[i] = float32(float64(row[i]) * decay)
					d1 += float64(row[i]) * k[kh*S+i]
				}
				dl := (v[h*S+j] - d1) * b
				var d2 float64
				for i := range row {
					row[i] = float32(float64(row[i]) + dl*k[kh*S+i])
					d2 += float64(row[i]) * q[kh*S+i]
				}
				o[j] = d2 * float64(scale)
			}
			ss := 0.0
			for _, x := range o {
				ss += x * x
			}
			inv := 1 / math.Sqrt(ss/S+float64(eps))
			for j := range o {
				want[h*S+j] = o[j] * inv * float64(nw[j]) * sig(float64(z[h*S+j]))
			}
		}
		var worst float64
		for i := range want {
			if e := math.Abs(float64(got[i])-want[i]) / (1e-3 + math.Abs(want[i])); e > worst {
				worst = e
			}
		}
		t.Logf("step %d: worst relative error %.2g", step, worst)
		if worst > 1e-3 {
			t.Fatalf("step %d: mismatch (worst %g)", step, worst)
		}
	}
	for _, b := range bufs {
		d.Free(b)
	}
}
