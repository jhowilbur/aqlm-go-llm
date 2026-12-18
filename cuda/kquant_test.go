package cuda

import (
	"math"
	"math/rand"
	"testing"
	"time"

	"aqlm-inference/quant"
)

var kqTypes = [NumKQ]quant.Type{quant.Q4_K, quant.Q5_K, quant.Q6_K}
var kqBlock = [NumKQ]int{144, 176, 210}

// f16 converts a small positive normal float32 to half precision (truncating).
func f16(v float32) uint16 {
	b := math.Float32bits(v)
	exp := int((b>>23)&0xff) - 127 + 15
	return uint16(exp<<10) | uint16((b>>13)&0x3ff)
}

// randKQ makes rows x cols of random GGUF blocks of kind (random bytes, sane f16 scales).
func randKQ(rng *rand.Rand, kind, rows, cols int) []byte {
	bs := kqBlock[kind]
	nb := rows * cols / 256
	w := make([]byte, nb*bs)
	rng.Read(w)
	for i := 0; i < nb; i++ {
		blk := w[i*bs:]
		put := func(o int, v float32) { h := f16(v); blk[o], blk[o+1] = byte(h), byte(h>>8) }
		if kind == KQ6 {
			put(208, float32(rng.Float64()*0.001+0.0001))
		} else {
			put(0, float32(rng.Float64()*0.01+0.001))
			put(2, float32(rng.Float64()*0.01+0.001))
		}
	}
	return w
}

// deviceKQ is the device layout of src.
func deviceKQ(kind int, src []byte, rows, cols int) []byte {
	if kind == KQ6 {
		return RepackQ6K(src, rows, cols)
	}
	return src
}

func TestMatVecKQuant(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(KQuantPTX)
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(7))
	for kind := 0; kind < NumKQ; kind++ {
		for _, sh := range [][2]int{{8, 256}, {37, 2048}, {512, 4096}} {
			rows, cols := sh[0], sh[1]
			wq := randKQ(rng, kind, rows, cols)
			const nb = 5
			xs := make([]float32, nb*cols)
			for i := range xs {
				xs[i] = float32(rng.NormFloat64())
			}
			dev := deviceKQ(kind, wq, rows, cols)
			bw, _ := d.Alloc(len(dev))
			Upload(d, bw, 0, dev)
			bx, _ := d.Alloc(4 * len(xs))
			Upload(d, bx, 0, xs)
			by, _ := d.Alloc(4 * nb * rows)
			grid, blk := [3]uint32{uint32((rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}
			single := make([]float32, nb*rows)
			f1, err := mod.Function(MatVecKName(kind, 1))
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
			rb := cols / 256 * kqBlock[kind]
			var md, ma float64
			for r := 0; r < rows; r++ {
				quant.DequantRow(kqTypes[kind], wq[r*rb:(r+1)*rb], row)
				for tk := 0; tk < nb; tk++ {
					var s float64
					for c := 0; c < cols; c++ {
						s += float64(row[c]) * float64(xs[tk*cols+c])
					}
					md = math.Max(md, math.Abs(s-float64(single[tk*rows+r])))
					ma = math.Max(ma, math.Abs(s))
				}
			}
			t.Logf("%s %4d x %4d: max diff %.3g (max |y| %.3g)", kqNames[kind], rows, cols, md, ma)
			if md > 1e-4*ma+1e-5 {
				t.Fatalf("%s matvec off by %g", kqNames[kind], md)
			}
			// batched kernel: same bits as the single one
			fb, _ := mod.Function(MatVecKName(kind, nb))
			if err := fb.Launch(grid, blk, 0, bw.Ptr, bx.Ptr, by.Ptr, uint32(rows), uint32(cols), uint32(cols), uint32(rows)); err != nil {
				t.Fatal(err)
			}
			batched := make([]float32, nb*rows)
			Download(d, by, 0, batched)
			for i := range batched {
				if math.Float32bits(batched[i]) != math.Float32bits(single[i]) {
					t.Fatalf("%s: batched result %d is %v, single %v", kqNames[kind], i, batched[i], single[i])
				}
			}
			d.Free(bw)
			d.Free(bx)
			d.Free(by)
		}
	}
}

// TestKQuantSpeed times the k-quant kernels on the model's dense shapes.
func TestKQuantSpeed(t *testing.T) {
	d := openOrSkip(t)
	mod, _ := d.LoadPTX(KQuantPTX)
	rng := rand.New(rand.NewSource(1))
	for kind := 0; kind < NumKQ; kind++ {
		f1, _ := mod.Function(MatVecKName(kind, 1))
		for _, sh := range [][2]int{{12288, 2048}, {2048, 4096}, {8192, 256}} {
			rows, cols := sh[0], sh[1]
			const copies = 6
			var ws []*Buffer
			wq := deviceKQ(kind, randKQ(rng, kind, rows, cols), rows, cols)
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
			t.Logf("%s %5d x %4d: %6.1f µs, %4.0f GB/s (int8 would read %.2fx the bytes)", kqNames[kind], rows, cols, el*1e6, float64(len(wq))/el/1e9, float64(rows*cols)*9/8/float64(len(wq)))
			for _, b := range ws {
				d.Free(b)
			}
			d.Free(x)
			d.Free(y)
		}
	}
}
