package cuda

import (
	"math"
	"math/rand"
	"testing"
)

// hostExpf is qwen4's expf (copied: the kernels must match it bit for bit).
func hostExpf(x float32) float32 {
	if x > 88.37 {
		return float32(math.Inf(1))
	}
	if x < -87.33 {
		return 0
	}
	const log2e = 1.44269504088896341
	n := float32(math.Floor(float64(x*log2e + 0.5)))
	r := x - n*0.693359375
	r -= n * -2.12194440e-4
	p := float32(1.9875691500e-4)
	p = p*r + 1.3981999507e-3
	p = p*r + 8.3334519073e-3
	p = p*r + 4.1665795894e-2
	p = p*r + 1.6666665459e-1
	p = p*r + 5.0000001201e-1
	e := p*r*r + r + 1
	return e * math.Float32frombits(uint32(int32(n)+127)<<23)
}

func hostSigmoid(x float32) float32 { return 1 / (1 + hostExpf(-x)) }

// TestChainKernels checks that hc_norm, hc_combine and ffn_combine give exactly the host's bits.
func TestChainKernels(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(ChainPTX)
	if err != nil {
		t.Fatal(err)
	}
	fnNorm, err := mod.Function("hc_norm")
	if err != nil {
		t.Fatal(err)
	}
	fnComb, err := mod.Function("hc_combine")
	if err != nil {
		t.Fatal(err)
	}
	fnFFN, err := mod.Function("ffn_combine")
	if err != nil {
		t.Fatal(err)
	}
	const n, hc = 2048, 4
	rng := rand.New(rand.NewSource(3))
	vec := func(k int, sc float64) []float32 {
		v := make([]float32, k)
		for i := range v {
			v[i] = float32(rng.NormFloat64() * sc)
		}
		return v
	}
	buf := func(v []float32) *Buffer {
		b, err := d.Alloc(4 * len(v))
		if err != nil {
			t.Fatal(err)
		}
		if err := Upload(d, b, 0, v); err != nil {
			t.Fatal(err)
		}
		return b
	}
	same := func(name string, got, want []float32) {
		t.Helper()
		bad := 0
		for i := range want {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				if bad == 0 {
					t.Errorf("%s: element %d is %v, host %v", name, i, got[i], want[i])
				}
				bad++
			}
		}
		if bad > 0 {
			t.Fatalf("%s: %d of %d elements differ from the host", name, bad, len(want))
		}
	}
	got := make([]float32, hc*n)
	want := make([]float32, hc*n)
	for trial := 0; trial < 20; trial++ {
		// hc_norm, as qwen4's groupedRMSNorm
		x, w := vec(hc*n, 3), vec(hc*n, 1)
		const eps = float32(1e-6)
		bx, bw, bo := buf(x), buf(w), buf(make([]float32, hc*n))
		if err := fnNorm.Launch([3]uint32{hc, 1, 1}, [3]uint32{256, 1, 1}, 0, bx.Ptr, bw.Ptr, bo.Ptr, uint32(n), eps); err != nil {
			t.Fatal(err)
		}
		Download(d, bo, 0, got)
		for g := 0; g < hc; g++ {
			var ss float64
			for i := 0; i < n; i++ {
				ss += float64(x[g*n+i]) * float64(x[g*n+i])
			}
			sc := float32(1 / math.Sqrt(ss/float64(n)+float64(eps)))
			for i := 0; i < n; i++ {
				want[g*n+i] = x[g*n+i] * sc * w[g*n+i]
			}
		}
		same("hc_norm", got, want)

		// hc_combine, as qwen4's hcCombine (inj spans exp's range and its cut-offs)
		res, out, inj := vec(hc*n, 1), vec(n, 1), vec(hc, 30)
		if trial == 0 {
			inj = []float32{-100, 100, 0, -87.5}
		}
		br, bout, binj := buf(res), buf(out), buf(inj)
		if err := fnComb.Launch([3]uint32{hc * n / 256, 1, 1}, [3]uint32{256, 1, 1}, 0, br.Ptr, bout.Ptr, binj.Ptr, uint32(n), uint32(hc)); err != nil {
			t.Fatal(err)
		}
		Download(d, br, 0, got)
		copy(want, res)
		for h, v := range inj {
			wgt := 2 * hostSigmoid(v)
			for i, o := range out {
				want[h*n+i] += wgt * o
			}
		}
		same("hc_combine", got, want)

		// ffn_combine, as qwen4's ffn + hcCombine: rows permuted, one weight zero
		res = vec(hc*n, 1)
		dd := vec(9*n, 1)
		sg := float32(rng.Float64())
		ws := []float32{0.3, 0.2, 0.1, 0.15, 0.05, 0.2, 0.07, 0}
		perm := rng.Perm(8)
		var rows uint32
		for k, r := range perm {
			rows |= uint32(r) << (4 * k)
		}
		br, bd := buf(res), buf(dd)
		args := []any{br.Ptr, bd.Ptr, binj.Ptr, uint32(n), uint32(hc), rows, sg}
		for _, v := range ws {
			args = append(args, v)
		}
		if err := fnFFN.Launch([3]uint32{n / 256, 1, 1}, [3]uint32{256, 1, 1}, 0, args...); err != nil {
			t.Fatal(err)
		}
		Download(d, br, 0, got)
		o := make([]float32, n)
		for i := range o {
			o[i] = sg*dd[8*n+i] + 0
		}
		for k, wk := range ws {
			if wk == 0 {
				continue
			}
			for i := range o {
				o[i] += wk * dd[perm[k]*n+i]
			}
		}
		copy(want, res)
		for h, v := range inj {
			wgt := 2 * hostSigmoid(v)
			for i := range o {
				want[h*n+i] += wgt * o[i]
			}
		}
		same("ffn_combine", got, want)
		for _, b := range []*Buffer{bx, bw, bo, br, bout, binj, bd} {
			d.Free(b)
		}
	}
	t.Log("20 random trials: all three kernels equal the host bit for bit")
}
