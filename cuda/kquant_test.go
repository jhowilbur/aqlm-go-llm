package cuda

import (
	"math"
	"math/rand"
	"testing"
	"time"

	"aqlm-inference/quant"
)

// randQ4K makes rows x cols of random Q4_K blocks (random bytes, sane f16 scales).
func randQ4K(rng *rand.Rand, rows, cols int) []byte {
	nb := rows * cols / 256
	w := make([]byte, nb*144)
	rng.Read(w)
	for i := 0; i < nb; i++ {
		blk := w[i*144:]
		d := math.Float32bits(float32(rng.Float64()*0.01 + 0.001))
		m := math.Float32bits(float32(rng.Float64()*0.01 + 0.001))
		// float32 -> f16 for small positive normals
		f16 := func(b uint32) uint16 {
			exp := int((b>>23)&0xff) - 127 + 15
			return uint16(exp<<10) | uint16((b>>13)&0x3ff)
		}
		hd, hm := f16(d), f16(m)
		blk[0], blk[1] = byte(hd), byte(hd>>8)
		blk[2], blk[3] = byte(hm), byte(hm>>8)
	}
	return w
}

func TestMatVecQ4K(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(KQuantPTX)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(7))
	for _, sh := range [][2]int{{8, 256}, {37, 2048}, {512, 4096}} {
		rows, cols := sh[0], sh[1]
		wq := randQ4K(rng, rows, cols)
		const nb = 5
		xs := make([]float32, nb*cols)
		for i := range xs {
			xs[i] = float32(rng.NormFloat64())
		}
		bw, _ := d.Alloc(len(wq))
		Upload(d, bw, 0, wq)
		bx, _ := d.Alloc(4 * len(xs))
		Upload(d, bx, 0, xs)
		by, _ := d.Alloc(4 * nb * rows)
		grid, blk := [3]uint32{uint32((rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}
		// single-token kernel, token by token
		single := make([]float32, nb*rows)
		f1, err := mod.Function(MatVecQ4KName(1))
		if err != nil {
			t.Fatal(err)
		}
		for tk := 0; tk < nb; tk++ {
			if err := f1.Launch(grid, blk, 0, bw.Ptr, bx.Ptr+uintptr(4*tk*cols), by.Ptr+uintptr(4*tk*rows), uint32(rows), uint32(cols), uint32(0), uint32(0)); err != nil {
				t.Fatal(err)
			}
		}
		Download(d, by, 0, single)
		// reference: the CPU dequantizer, float64 sums
		row := make([]float32, cols)
		rb := cols / 256 * 144
		var md, ma float64
		for r := 0; r < rows; r++ {
			quant.DequantRow(quant.Q4_K, wq[r*rb:(r+1)*rb], row)
			for tk := 0; tk < nb; tk++ {
				var s float64
				for c := 0; c < cols; c++ {
					s += float64(row[c]) * float64(xs[tk*cols+c])
				}
				md = math.Max(md, math.Abs(s-float64(single[tk*rows+r])))
				ma = math.Max(ma, math.Abs(s))
			}
		}
		t.Logf("%4d x %4d: max diff %.3g (max |y| %.3g)", rows, cols, md, ma)
		if md > 1e-4*ma+1e-5 {
			t.Fatalf("q4k matvec off by %g", md)
		}
		// batched kernel: same bits as the single one
		fb, _ := mod.Function(MatVecQ4KName(nb))
		if err := fb.Launch(grid, blk, 0, bw.Ptr, bx.Ptr, by.Ptr, uint32(rows), uint32(cols), uint32(cols), uint32(rows)); err != nil {
			t.Fatal(err)
		}
		batched := make([]float32, nb*rows)
		Download(d, by, 0, batched)
		for i := range batched {
			if math.Float32bits(batched[i]) != math.Float32bits(single[i]) {
				t.Fatalf("batched result %d is %v, single %v", i, batched[i], single[i])
			}
		}
		d.Free(bw)
		d.Free(bx)
		d.Free(by)
	}
}

// TestQ4KSpeed compares the Q4_K kernel with matvec_q8 on an ssm-sized matrix.
func TestQ4KSpeed(t *testing.T) {
	d := openOrSkip(t)
	mod, _ := d.LoadPTX(KQuantPTX)
	f1, _ := mod.Function(MatVecQ4KName(1))
	rng := rand.New(rand.NewSource(1))
	for _, sh := range [][2]int{{12288, 2048}, {2048, 4096}, {8192, 256}} {
		rows, cols := sh[0], sh[1]
		const copies = 6
		var ws []*Buffer
		wq := randQ4K(rng, rows, cols)
		for i := 0; i < copies; i++ {
			b, _ := d.Alloc(len(wq))
			Upload(d, b, 0, wq)
			ws = append(ws, b)
		}
		x, _ := d.Alloc(4 * cols)
		y, _ := d.Alloc(4 * rows)
		const n = 300
		start := time.Now()
		d.Run(func() error {
			for i := 0; i < n; i++ {
				f1.LaunchLocked([3]uint32{uint32((rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}, 0, ws[i%copies].Ptr, x.Ptr, y.Ptr, uint32(rows), uint32(cols), uint32(0), uint32(0))
			}
			return SyncLocked()
		})
		el := time.Since(start).Seconds() / n
		t.Logf("q4k %5d x %4d: %6.1f µs, %4.0f GB/s (int8 would read %.1fx the bytes)", rows, cols, el*1e6, float64(len(wq))/el/1e9, float64(rows*cols)*9/8/float64(len(wq)))
		for _, b := range ws {
			d.Free(b)
		}
		d.Free(x)
		d.Free(y)
	}
}
