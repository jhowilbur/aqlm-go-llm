package cuda

import (
	"math"
	"math/rand"
	"testing"
)

// TestAttn checks attn_gqa against a float64 reference of gated grouped-query attention.
func TestAttn(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(AttnPTX)
	must(t, err)
	fn, err := mod.Function("attn_gqa")
	must(t, err)
	const D = AttnHeadDim
	nHead, nKV := 16, 2
	grp, kvs, qstr, ostr := nHead/nKV, nKV*D, nHead*2*D, nHead*D
	rng := rand.New(rand.NewSource(3))
	for _, c := range [][2]int{{0, 1}, {5, 3}, {1000, 1}, {4093, 16}} {
		n0, nq := c[0], c[1]
		rows := n0 + nq
		maxn := rows + 7
		k := make([]float32, rows*kvs)
		v := make([]float32, rows*kvs)
		for i := range k {
			k[i], v[i] = float32(rng.NormFloat64()), float32(rng.NormFloat64())
		}
		q := make([]float32, nq*qstr)
		for i := range q {
			q[i] = float32(rng.NormFloat64())
		}
		scale := float32(1 / math.Sqrt(D))
		bq, _ := d.Alloc(4 * len(q))
		bk, _ := d.Alloc(4 * len(k))
		bv, _ := d.Alloc(4 * len(v))
		bo, _ := d.Alloc(4 * nq * ostr)
		bs, _ := d.Alloc(4 * nq * nHead * maxn)
		must(t, Upload(d, bq, 0, q))
		must(t, Upload(d, bk, 0, k))
		must(t, Upload(d, bv, 0, v))
		must(t, fn.Launch([3]uint32{uint32(nHead), uint32(nq), 1}, [3]uint32{256, 1, 1}, 0,
			bq.Ptr, bk.Ptr, bv.Ptr, bo.Ptr, bs.Ptr, uint32(n0), uint32(kvs), uint32(grp), uint32(qstr), uint32(ostr), uint32(maxn), scale))
		got := make([]float32, nq*ostr)
		must(t, Download(d, bo, 0, got))
		var worst float64
		for j := 0; j < nq; j++ {
			n := n0 + j + 1
			for h := 0; h < nHead; h++ {
				kh := h / grp
				qh := q[j*qstr+h*2*D:]
				sc := make([]float64, n)
				mx := math.Inf(-1)
				for r := 0; r < n; r++ {
					var s float64
					for i := 0; i < D; i++ {
						s += float64(qh[i]) * float64(k[r*kvs+kh*D+i])
					}
					sc[r] = s * float64(scale)
					mx = math.Max(mx, sc[r])
				}
				var sum float64
				for r := range sc {
					sc[r] = math.Exp(sc[r] - mx)
					sum += sc[r]
				}
				for i := 0; i < D; i++ {
					var o float64
					for r := 0; r < n; r++ {
						o += sc[r] * float64(v[r*kvs+kh*D+i])
					}
					o /= sum
					o /= 1 + math.Exp(-float64(qh[D+i]))
					g := float64(got[j*ostr+h*D+i])
					worst = math.Max(worst, math.Abs(g-o))
				}
			}
		}
		t.Logf("n0 %d nq %d: max abs error %.2e", n0, nq, worst)
		if worst > 1e-4 {
			t.Fatalf("n0 %d nq %d: max abs error %.2e", n0, nq, worst)
		}
		for _, b := range []*Buffer{bq, bk, bv, bo, bs} {
			d.Free(b)
		}
	}
}
