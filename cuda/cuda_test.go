package cuda

import (
	"math"
	"math/rand"
	"testing"
	"time"
)

func openOrSkip(t testing.TB) *Device {
	d, err := Open(0)
	if err != nil {
		t.Skipf("no CUDA device: %v", err)
	}
	return d
}

func TestMatVecQ8(t *testing.T) {
	d := openOrSkip(t)
	t.Logf("device: %s", d.Name)
	mod, err := d.LoadPTX(MatVecQ8PTX)
	if err != nil {
		t.Fatal(err)
	}
	fn, err := mod.Function("matvec_q8")
	if err != nil {
		t.Fatal(err)
	}
	for _, sh := range [][2]int{{260, 8192}, {8192, 256}, {12288, 2048}, {1000, 4096}, {3, 32}} {
		rows, cols := sh[0], sh[1]
		rng := rand.New(rand.NewSource(1))
		w := make([]float32, rows*cols)
		for i := range w {
			w[i] = float32(rng.NormFloat64())
		}
		x := make([]float32, cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		q := make([]int8, rows*cols)
		s := make([]float32, rows*cols/32)
		for r := 0; r < rows; r++ {
			QuantizeQ8(w[r*cols:(r+1)*cols], q[r*cols:(r+1)*cols], s[r*cols/32:(r+1)*cols/32])
		}
		want := make([]float64, rows)
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				want[r] += float64(q[r*cols+c]) * float64(s[r*cols/32+c/32]) * float64(x[c])
			}
		}
		qb, _ := d.Alloc(len(q))
		sb, _ := d.Alloc(len(s) * 4)
		xb, _ := d.Alloc(cols * 4)
		yb, _ := d.Alloc(rows * 4)
		must(t, Upload(d, qb, 0, q))
		must(t, Upload(d, sb, 0, s))
		must(t, Upload(d, xb, 0, x))
		must(t, fn.Launch([3]uint32{uint32((rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}, 0, qb.Ptr, sb.Ptr, xb.Ptr, yb.Ptr, rows, cols))
		y := make([]float32, rows)
		must(t, Download(d, yb, 0, y))
		var maxErr float64
		for r := range y {
			maxErr = math.Max(maxErr, math.Abs(float64(y[r])-want[r])/(1+math.Abs(want[r])))
		}
		if maxErr > 1e-4 {
			t.Errorf("%dx%d: max rel err %g", rows, cols, maxErr)
		}
		if rows == 12288 {
			start := time.Now()
			const n = 200
			for i := 0; i < n; i++ {
				must(t, fn.Launch([3]uint32{uint32((rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}, 0, qb.Ptr, sb.Ptr, xb.Ptr, yb.Ptr, rows, cols))
			}
			must(t, d.Sync())
			el := time.Since(start) / n
			t.Logf("%dx%d: %v per matvec, %.0f GB/s", rows, cols, el, float64(rows*cols*9/8)/el.Seconds()/1e9)
		}
		for _, b := range []*Buffer{qb, sb, xb, yb} {
			d.Free(b)
		}
	}
}

func must(t testing.TB, err error) {
	t.Helper()
	if err != nil {
		t.Fatal(err)
	}
}

func TestMatVecF32(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(MatVecF32PTX)
	if err != nil {
		t.Fatal(err)
	}
	fn, _ := mod.Function("matvec_f32")
	rows, cols := 256, 2048
	rng := rand.New(rand.NewSource(2))
	w := make([]float32, rows*cols)
	x := make([]float32, cols)
	for i := range w {
		w[i] = float32(rng.NormFloat64())
	}
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	wb, _ := d.Alloc(4 * len(w))
	xb, _ := d.Alloc(4 * cols)
	yb, _ := d.Alloc(4 * rows)
	Upload(d, wb, 0, w)
	Upload(d, xb, 0, x)
	if err := fn.Launch([3]uint32{uint32(rows / 8), 1, 1}, [3]uint32{256, 1, 1}, 0, wb.Ptr, xb.Ptr, yb.Ptr, uint32(rows), uint32(cols)); err != nil {
		t.Fatal(err)
	}
	y := make([]float32, rows)
	Download(d, yb, 0, y)
	for r := 0; r < rows; r++ {
		var want float64
		for c := 0; c < cols; c++ {
			want += float64(w[r*cols+c]) * float64(x[c])
		}
		if math.Abs(float64(y[r])-want) > 1e-3 {
			t.Fatalf("row %d: %g want %g", r, y[r], want)
		}
	}
}

func TestMatVecQ8Q8(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(MatVecQ8Q8PTX)
	if err != nil {
		t.Fatal(err)
	}
	fn, err := mod.Function("matvec_q8q8")
	if err != nil {
		t.Fatal(err)
	}
	for _, sh := range [][2]int{{260, 8192}, {8192, 256}, {12288, 2048}, {1000, 4096}, {3, 32}, {248320, 2048}} {
		rows, cols := sh[0], sh[1]
		rng := rand.New(rand.NewSource(1))
		w := make([]float32, rows*cols)
		for i := range w {
			w[i] = float32(rng.NormFloat64())
		}
		x := make([]float32, cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		q := make([]int8, rows*cols)
		s := make([]float32, rows*cols/32)
		for r := 0; r < rows; r++ {
			QuantizeQ8(w[r*cols:(r+1)*cols], q[r*cols:(r+1)*cols], s[r*cols/32:(r+1)*cols/32])
		}
		xq := make([]int8, cols)
		xs := make([]float32, cols/32)
		QuantizeQ8(x, xq, xs)
		want := make([]float64, rows)
		for r := 0; r < rows; r++ {
			for c := 0; c < cols; c++ {
				want[r] += float64(q[r*cols+c]) * float64(s[r*cols/32+c/32]) * float64(xq[c]) * float64(xs[c/32])
			}
		}
		qb, _ := d.Alloc(len(q))
		sb, _ := d.Alloc(len(s) * 4)
		xqb, _ := d.Alloc(cols)
		xsb, _ := d.Alloc(cols / 32 * 4)
		yb, _ := d.Alloc(rows * 4)
		must(t, Upload(d, qb, 0, q))
		must(t, Upload(d, sb, 0, s))
		must(t, Upload(d, xqb, 0, xq))
		must(t, Upload(d, xsb, 0, xs))
		launch := func() {
			must(t, fn.Launch([3]uint32{uint32((rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}, 0, qb.Ptr, sb.Ptr, xqb.Ptr, xsb.Ptr, yb.Ptr, rows, cols))
		}
		launch()
		y := make([]float32, rows)
		must(t, Download(d, yb, 0, y))
		var maxErr float64
		for r := range y {
			maxErr = math.Max(maxErr, math.Abs(float64(y[r])-want[r])/(1+math.Abs(want[r])))
		}
		if maxErr > 1e-4 {
			t.Errorf("%dx%d: max rel err %g", rows, cols, maxErr)
		}
		if rows >= 12288 {
			start := time.Now()
			const n = 100
			for i := 0; i < n; i++ {
				launch()
			}
			must(t, d.Sync())
			el := time.Since(start) / n
			t.Logf("%dx%d: %v per matvec, %.0f GB/s", rows, cols, el, float64(rows*cols*9/8)/el.Seconds()/1e9)
		}
		for _, b := range []*Buffer{qb, sb, xqb, xsb, yb} {
			d.Free(b)
		}
	}
}
