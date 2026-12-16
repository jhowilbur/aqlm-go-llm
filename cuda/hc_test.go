package cuda

import (
	"math"
	"math/rand"
	"testing"
)

func TestHCKernels(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(HCPTX)
	if err != nil {
		t.Fatal(err)
	}
	act, _ := mod.Function("hc_act")
	gm, _ := mod.Function("hc_gmean")
	const n, hc, lr = 2048, 4, 60
	rng := rand.New(rand.NewSource(3))
	v := make([]float32, lr+hc)
	xn := make([]float32, n*hc)
	g := make([]float32, n*hc)
	for i := range v {
		v[i] = float32(rng.NormFloat64() * 3)
	}
	for i := range xn {
		xn[i], g[i] = float32(rng.NormFloat64()), float32(rng.NormFloat64()*2)
	}
	vb, _ := d.Alloc(4 * len(v))
	xb, _ := d.Alloc(4 * len(xn))
	gb, _ := d.Alloc(4 * len(g))
	ob, _ := d.Alloc(4 * n)
	defer func() { d.Free(vb); d.Free(xb); d.Free(gb); d.Free(ob) }()
	must(t, Upload(d, vb, 0, v))
	must(t, Upload(d, xb, 0, xn))
	must(t, Upload(d, gb, 0, g))
	must(t, act.Launch([3]uint32{1, 1, 1}, [3]uint32{256, 1, 1}, 0, vb.Ptr, uint32(len(v)), uint32(lr), float32(0.25)))
	must(t, gm.Launch([3]uint32{n / 256, 1, 1}, [3]uint32{256, 1, 1}, 0, xb.Ptr, gb.Ptr, ob.Ptr, uint32(n), uint32(hc)))
	gv := make([]float32, len(v))
	gotO := make([]float32, n)
	must(t, Download(d, vb, 0, gv))
	must(t, Download(d, ob, 0, gotO))
	sig := func(x float64) float64 { return 1 / (1 + math.Exp(-x)) }
	for i, x := range v {
		w := float64(x) * 0.25
		if i < lr {
			w *= sig(w)
		}
		if math.Abs(float64(gv[i])-w) > 1e-5*(1+math.Abs(w)) {
			t.Fatalf("hc_act[%d] = %g, want %g", i, gv[i], w)
		}
	}
	for i := 0; i < n; i++ {
		var s float64
		for h := 0; h < hc; h++ {
			s += float64(xn[h*n+i]) * sig(float64(g[h*n+i]))
		}
		s /= hc
		if math.Abs(float64(gotO[i])-s) > 1e-5*(1+math.Abs(s)) {
			t.Fatalf("hc_gmean[%d] = %g, want %g", i, gotO[i], s)
		}
	}
}
