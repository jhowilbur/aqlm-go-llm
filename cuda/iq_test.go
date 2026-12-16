package cuda

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"aqlm-inference/quant"
)

var iqTypes = []struct {
	g IQType
	q quant.Type
}{{IQ2XXS, quant.IQ2_XXS}, {IQ2XS, quant.IQ2_XS}, {IQ2S, quant.IQ2_S}, {IQ3XXS, quant.IQ3_XXS}}

// randIQ fills n blocks with random bytes and a sane fp16 scale in each block's first 2 bytes.
func randIQ(rng *rand.Rand, bb, nblocks int) []byte {
	b := make([]byte, bb*nblocks)
	rng.Read(b)
	for i := 0; i < nblocks; i++ {
		binary.LittleEndian.PutUint16(b[i*bb:], 0x2000+uint16(rng.Intn(0x800))) // ~0.008..0.03
	}
	return b
}

// TestIQKernels runs each batched i-quant kernel over 8 slots picked from 16 experts and
// compares every output with quant.Dot on the CPU.
func TestIQKernels(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(IQKernelsPTX)
	if err != nil {
		t.Fatal(err)
	}
	sgn, _ := d.Alloc(128)
	if err := Upload(d, sgn, 0, quant.KSigns()); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(3))
	for _, it := range iqTypes {
		fn, err := mod.Function(IQKernelName(it.g))
		if err != nil {
			t.Fatal(err)
		}
		grid := quant.GridTable(it.q)
		tab, _ := d.Alloc(len(grid))
		Upload(d, tab, 0, grid)
		for _, sh := range [][2]int{{512, 2048}, {2048, 512}, {13, 256}} {
			rows, cols := sh[0], sh[1]
			const nexp = 16
			bb := IQBlockBytes(it.g)
			rowBytes := cols / 256 * bb
			estr := rows * rowBytes
			w := randIQ(rng, bb, nexp*rows*cols/256)
			ids := []int{3, 0, 15, 7, 7, 9, 1, 12}
			// per-slot inputs (xstr = cols)
			x := make([]float32, 8*cols)
			for i := range x {
				x[i] = float32(rng.NormFloat64())
			}
			wb, _ := d.Alloc(len(w))
			xb, _ := d.Alloc(4 * len(x))
			yb, _ := d.Alloc(4 * 8 * rows)
			Upload(d, wb, 0, w)
			Upload(d, xb, 0, x)
			var ids0, ids1 uint32
			for s := 0; s < 4; s++ {
				ids0 |= uint32(ids[s]) << (8 * s)
				ids1 |= uint32(ids[s+4]) << (8 * s)
			}
			err := fn.Launch([3]uint32{uint32((rows + 7) / 8), 8, 1}, [3]uint32{256, 1, 1}, 0,
				wb.Ptr, xb.Ptr, yb.Ptr, tab.Ptr, sgn.Ptr, uint32(rows), uint32(cols), uint64(estr), uint32(cols), ids0, ids1)
			if err != nil {
				t.Fatal(err)
			}
			y := make([]float32, 8*rows)
			if err := Download(d, yb, 0, y); err != nil {
				t.Fatal(err)
			}
			for s := 0; s < 8; s++ {
				for r := 0; r < rows; r++ {
					off := ids[s]*estr + r*rowBytes
					want := quant.Dot(it.q, w[off:off+rowBytes], x[s*cols:(s+1)*cols])
					got := y[s*rows+r]
					if math.Abs(float64(got-want)) > 1e-3*(1+math.Abs(float64(want))) {
						t.Fatalf("%s %dx%d slot %d row %d: gpu %g cpu %g", IQKernelName(it.g), rows, cols, s, r, got, want)
					}
				}
			}
			d.Free(wb)
			d.Free(xb)
			d.Free(yb)
		}
		d.Free(tab)
	}
}

func TestSiluMulWsum(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(IQKernelsPTX)
	if err != nil {
		t.Fatal(err)
	}
	sm, _ := mod.Function("silu_mul")
	ws, _ := mod.Function("wsum8")
	rng := rand.New(rand.NewSource(5))
	n := 8 * 512
	g := make([]float32, n)
	u := make([]float32, n)
	for i := range g {
		g[i], u[i] = float32(rng.NormFloat64()*3), float32(rng.NormFloat64())
	}
	gb, _ := d.Alloc(4 * n)
	ub, _ := d.Alloc(4 * n)
	Upload(d, gb, 0, g)
	Upload(d, ub, 0, u)
	if err := sm.Launch([3]uint32{uint32(n / 256), 1, 1}, [3]uint32{256, 1, 1}, 0, gb.Ptr, ub.Ptr, uint32(n)); err != nil {
		t.Fatal(err)
	}
	got := make([]float32, n)
	Download(d, gb, 0, got)
	for i := range g {
		want := g[i] / (1 + float32(math.Exp(float64(-g[i])))) * u[i]
		if math.Abs(float64(got[i]-want)) > 1e-5*(1+math.Abs(float64(want))) {
			t.Fatalf("silu_mul[%d]: %g want %g", i, got[i], want)
		}
	}
	// wsum8 over rows=512 with out preloaded
	rows := 512
	out := make([]float32, rows)
	for i := range out {
		out[i] = float32(i)
	}
	ob, _ := d.Alloc(4 * rows)
	Upload(d, ob, 0, out)
	wts := []float32{0.1, 0.2, 0, 0.3, 0.05, 0.05, 0.2, 0.1}
	args := []any{ub.Ptr, ob.Ptr, uint32(rows)}
	for _, w := range wts {
		args = append(args, w)
	}
	if err := ws.Launch([3]uint32{2, 1, 1}, [3]uint32{256, 1, 1}, 0, args...); err != nil {
		t.Fatal(err)
	}
	Download(d, ob, 0, got[:rows])
	for r := 0; r < rows; r++ {
		want := float32(r)
		for s, w := range wts {
			want += w * u[s*rows+r]
		}
		if math.Abs(float64(got[r]-want)) > 1e-4*(1+math.Abs(float64(want))) {
			t.Fatalf("wsum8[%d]: %g want %g", r, got[r], want)
		}
	}
}
