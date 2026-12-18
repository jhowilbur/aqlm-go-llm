package cuda

import (
	"testing"
	"time"
)

// TestOverhead measures the fixed costs the decode loop pays: a kernel launch, and a host round
// trip (upload, one tiny kernel, download, sync).
func TestOverhead(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(IQKernelsPTX)
	if err != nil {
		t.Fatal(err)
	}
	fn, err := mod.Function("silu_mul")
	if err != nil {
		t.Fatal(err)
	}
	a, _ := d.Alloc(4 * 8192)
	b, _ := d.Alloc(4 * 8192)
	h, _ := d.AllocHost(4 * 8192)
	blk := [3]uint32{256, 1, 1}
	launch := func() error { return fn.LaunchLocked([3]uint32{8, 1, 1}, blk, 0, a.Ptr, b.Ptr, uint32(2048)) }
	const n = 2000
	// launches only, one sync at the end
	d.Run(func() error {
		for i := 0; i < 100; i++ {
			launch()
		}
		return SyncLocked()
	})
	start := time.Now()
	d.Run(func() error {
		for i := 0; i < n; i++ {
			if err := launch(); err != nil {
				return err
			}
		}
		return SyncLocked()
	})
	t.Logf("launch (queued back to back): %.2f µs", float64(time.Since(start).Nanoseconds())/n/1000)
	// one round trip each
	start = time.Now()
	for i := 0; i < n; i++ {
		err := d.Run(func() error {
			if err := CopyHtoDLocked(a, 0, h, 0, 4*2048); err != nil {
				return err
			}
			if err := launch(); err != nil {
				return err
			}
			if err := CopyDtoHLocked(h, 0, a, 0, 4*2048); err != nil {
				return err
			}
			return SyncLocked()
		})
		if err != nil {
			t.Fatal(err)
		}
	}
	t.Logf("round trip (upload 8 KiB, 1 kernel, download 8 KiB, sync): %.2f µs", float64(time.Since(start).Nanoseconds())/n/1000)
	start = time.Now()
	for i := 0; i < n; i++ {
		d.Run(func() error {
			for k := 0; k < 4; k++ {
				launch()
			}
			return SyncLocked()
		})
	}
	t.Logf("4 kernels + sync per Run: %.2f µs", float64(time.Since(start).Nanoseconds())/n/1000)
}

// TestMatVecShapes times matvec_q8 on the decode loop's shapes (back to back, so launch cost
// is hidden when the kernel is longer than a launch).
func TestMatVecShapes(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(MatVecQ8PTX)
	if err != nil {
		t.Fatal(err)
	}
	fn, _ := mod.Function("matvec_q8")
	for _, sh := range [][2]int{{260, 8192}, {8192, 256}, {12288, 2048}, {2048, 4096}, {4096, 2048}} {
		rows, cols := sh[0], sh[1]
		// distinct weight copies, so the L2 cache (24 MiB) does not hold them between launches
		const copies = 8
		var qs, ss []*Buffer
		for i := 0; i < copies; i++ {
			q, _ := d.Alloc(rows * cols)
			s, _ := d.Alloc(rows * cols / 32 * 4)
			qs, ss = append(qs, q), append(ss, s)
		}
		x, _ := d.Alloc(4 * cols)
		y, _ := d.Alloc(4 * rows)
		const n = 400
		start := time.Now()
		d.Run(func() error {
			for i := 0; i < n; i++ {
				fn.LaunchLocked([3]uint32{uint32((rows + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}, 0, qs[i%copies].Ptr, ss[i%copies].Ptr, x.Ptr, y.Ptr, rows, cols)
			}
			return SyncLocked()
		})
		el := time.Since(start).Seconds() / n
		bytes := float64(rows*cols + rows*cols/8)
		t.Logf("%5d x %5d: %6.1f µs, %5.0f GB/s", rows, cols, el*1e6, bytes/el/1e9)
		for i := range qs {
			d.Free(qs[i])
			d.Free(ss[i])
		}
		d.Free(x)
		d.Free(y)
	}
}
