package cuda

import (
	"math/rand"
	"os"
	"testing"
	"time"

	"aqlm-inference/quant"
)

// TestIQSpeed times each i-quant kernel on 8 experts of the Qwen4 MoE shapes (set CUDA_BENCH).
func TestIQSpeed(t *testing.T) {
	if os.Getenv("CUDA_BENCH") == "" {
		t.Skip("set CUDA_BENCH to time the kernels")
	}
	d := openOrSkip(t)
	mod, err := d.LoadPTX(IQKernelsPTX)
	must(t, err)
	sgn, _ := d.Alloc(128)
	must(t, Upload(d, sgn, 0, quant.KSigns()))
	rng := rand.New(rand.NewSource(3))
	for _, it := range iqTypes {
		fn, err := mod.Function(IQKernelName(it.g))
		must(t, err)
		fq, err := mod.Function(IQKernelNameQ8(it.g))
		must(t, err)
		fh, err := mod.Function(IQKernelNameQ8H(it.g))
		must(t, err)
		grid := quant.GridTable(it.q)
		tab, _ := d.Alloc(len(grid))
		must(t, Upload(d, tab, 0, grid))
		for _, sh := range [][2]int{{512, 2048}, {2048, 512}} {
			rows, cols := sh[0], sh[1]
			bb := IQBlockBytes(it.g)
			estr := rows * cols / 256 * bb
			w := randIQ(rng, bb, 16*rows*cols/256)
			wb, _ := d.Alloc(len(w))
			xb, _ := d.Alloc(4 * 8 * cols)
			yb, _ := d.Alloc(4 * 8 * rows)
			must(t, Upload(d, wb, 0, w))
			const n = 500
			start := time.Now()
			for i := 0; i < n; i++ {
				must(t, fn.Launch([3]uint32{uint32((rows + 7) / 8), 8, 1}, [3]uint32{256, 1, 1}, 0,
					wb.Ptr, xb.Ptr, yb.Ptr, tab.Ptr, sgn.Ptr, uint32(rows), uint32(cols), uint64(estr), uint32(0), uint32(0x03020100), uint32(0x07060504)))
			}
			must(t, d.Sync())
			el := time.Since(start) / n
			t.Logf("%s %dx%d x8: %v (%.0f GB/s)", IQKernelName(it.g), rows, cols, el, float64(8*estr)/el.Seconds()/1e9)
			start = time.Now()
			for i := 0; i < n; i++ {
				must(t, fq.Launch([3]uint32{uint32((rows + 7) / 8), 8, 1}, [3]uint32{256, 1, 1}, 0,
					wb.Ptr, xb.Ptr, yb.Ptr, tab.Ptr, sgn.Ptr, uint32(rows), uint32(cols), uint64(estr), uint32(0), uint32(0x03020100), uint32(0x07060504)))
			}
			must(t, d.Sync())
			el = time.Since(start) / n
			t.Logf("%s %dx%d x8: %v (%.0f GB/s)", IQKernelNameQ8(it.g), rows, cols, el, float64(8*estr)/el.Seconds()/1e9)
			if cols <= 512 {
				start = time.Now()
				for i := 0; i < n; i++ {
					must(t, fh.Launch([3]uint32{uint32((rows + 15) / 16), 8, 1}, [3]uint32{256, 1, 1}, 0,
						wb.Ptr, xb.Ptr, yb.Ptr, tab.Ptr, sgn.Ptr, uint32(rows), uint32(cols), uint64(estr), uint32(0), uint32(0x03020100), uint32(0x07060504)))
				}
				must(t, d.Sync())
				el = time.Since(start) / n
				t.Logf("%s %dx%d x8: %v (%.0f GB/s)", IQKernelNameQ8H(it.g), rows, cols, el, float64(8*estr)/el.Seconds()/1e9)
			}
			d.Free(wb)
			d.Free(xb)
			d.Free(yb)
		}
		d.Free(tab)
	}
}
