package cuda

import (
	"math/rand"
	"testing"
	"time"
)

// The batched kernel must give exactly matvec_q8's results for each token.
func TestMatVecQ8Batch(t *testing.T) {
	d := openOrSkip(t)
	m1, err := d.LoadPTX(MatVecQ8PTX)
	must(t, err)
	one, err := m1.Function("matvec_q8")
	must(t, err)
	mb, err := d.LoadPTX(MatVecQ8BatchPTX)
	must(t, err)
	for _, sh := range [][2]int{{260, 8192}, {8192, 256}, {12288, 2048}, {3, 32}} {
		rows, cols := sh[0], sh[1]
		xstr, ystr := cols+4, rows+8 // padded strides
		rng := rand.New(rand.NewSource(2))
		q := make([]int8, rows*cols)
		for i := range q {
			q[i] = int8(rng.Intn(255) - 127)
		}
		s := make([]float32, rows*cols/32)
		for i := range s {
			s[i] = rng.Float32() / 100
		}
		x := make([]float32, MaxMatVecBatch*xstr)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		qb, _ := d.Alloc(len(q))
		sb, _ := d.Alloc(len(s) * 4)
		xb, _ := d.Alloc(len(x) * 4)
		yb, _ := d.Alloc(MaxMatVecBatch * ystr * 4)
		must(t, Upload(d, qb, 0, q))
		must(t, Upload(d, sb, 0, s))
		must(t, Upload(d, xb, 0, x))
		grid, blk := [3]uint32{uint32((rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}
		want := make([][]float32, MaxMatVecBatch)
		for tk := 0; tk < MaxMatVecBatch; tk++ {
			must(t, one.Launch(grid, blk, 0, qb.Ptr, sb.Ptr, xb.Ptr+uintptr(4*tk*xstr), yb.Ptr, rows, cols))
			want[tk] = make([]float32, rows)
			must(t, Download(d, yb, 0, want[tk]))
		}
		for nb := 2; nb <= MaxMatVecBatch; nb++ {
			fn, err := mb.Function(MatVecQ8BatchName(nb))
			must(t, err)
			must(t, fn.Launch(grid, blk, 0, qb.Ptr, sb.Ptr, xb.Ptr, yb.Ptr, rows, cols, xstr, ystr))
			y := make([]float32, MaxMatVecBatch*ystr)
			must(t, Download(d, yb, 0, y))
			for tk := 0; tk < nb; tk++ {
				for r := 0; r < rows; r++ {
					if y[tk*ystr+r] != want[tk][r] {
						t.Fatalf("%dx%d b%d: token %d row %d: %g, matvec_q8 %g", rows, cols, nb, tk, r, y[tk*ystr+r], want[tk][r])
					}
				}
			}
			if rows == 12288 {
				const n = 200
				start := time.Now()
				for i := 0; i < n; i++ {
					must(t, fn.Launch(grid, blk, 0, qb.Ptr, sb.Ptr, xb.Ptr, yb.Ptr, rows, cols, xstr, ystr))
				}
				must(t, d.Sync())
				el := time.Since(start) / n
				t.Logf("%dx%d b%d: %v per call (%.0f GB/s of weights)", rows, cols, nb, el, float64(rows*cols*9/8)/el.Seconds()/1e9)
			}
		}
		for _, b := range []*Buffer{qb, sb, xb, yb} {
			d.Free(b)
		}
	}
}
