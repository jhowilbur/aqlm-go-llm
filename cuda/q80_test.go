package cuda

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"aqlm-inference/quant"
)

// TestQ80Kernel checks mv_q8_0 against quant.Dot over 8 slots of 16 experts.
func TestQ80Kernel(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(IQKernelsPTX)
	must(t, err)
	fn, err := mod.Function(IQKernelName(Q80))
	must(t, err)
	rng := rand.New(rand.NewSource(4))
	for _, sh := range [][2]int{{512, 2048}, {2048, 512}, {13, 64}} {
		rows, cols := sh[0], sh[1]
		const nexp = 16
		rowBytes := cols / 32 * 34
		estr := rows * rowBytes
		w := make([]byte, nexp*estr)
		rng.Read(w)
		for b := 0; b < len(w)/34; b++ {
			binary.LittleEndian.PutUint16(w[b*34:], 0x2000+uint16(rng.Intn(0x800)))
		}
		ids := []int{3, 0, 15, 7, 7, 9, 1, 12}
		x := make([]float32, 8*cols)
		for i := range x {
			x[i] = float32(rng.NormFloat64())
		}
		wb, _ := d.Alloc(len(w))
		xb, _ := d.Alloc(4 * len(x))
		yb, _ := d.Alloc(4 * 8 * rows)
		must(t, Upload(d, wb, 0, w))
		must(t, Upload(d, xb, 0, x))
		var ids0, ids1 uint32
		for s := 0; s < 4; s++ {
			ids0 |= uint32(ids[s]) << (8 * s)
			ids1 |= uint32(ids[s+4]) << (8 * s)
		}
		must(t, fn.Launch([3]uint32{uint32((rows + 7) / 8), 8, 1}, [3]uint32{256, 1, 1}, 0,
			wb.Ptr, xb.Ptr, yb.Ptr, wb.Ptr, wb.Ptr, uint32(rows), uint32(cols), uint64(estr), uint32(cols), ids0, ids1))
		y := make([]float32, 8*rows)
		must(t, Download(d, yb, 0, y))
		for s := 0; s < 8; s++ {
			for r := 0; r < rows; r++ {
				off := ids[s]*estr + r*rowBytes
				want := quant.Dot(quant.Q8_0, w[off:off+rowBytes], x[s*cols:(s+1)*cols])
				if got := y[s*rows+r]; math.Abs(float64(got-want)) > 1e-3*(1+math.Abs(float64(want))) {
					t.Fatalf("%dx%d slot %d row %d: gpu %g cpu %g", rows, cols, s, r, got, want)
				}
			}
		}
		d.Free(wb)
		d.Free(xb)
		d.Free(yb)
	}
}
