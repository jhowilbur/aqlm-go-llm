package cuda

import (
	"encoding/binary"
	"math"
	"math/rand"
	"testing"

	"aqlm-inference/quant"
)

// quantQ8xCPU is quant_q8x on the CPU: n int8 per vector, then n/32 float32 scales.
func quantQ8xCPU(x []float32) []byte {
	n := len(x)
	out := make([]byte, Q8xBytes(n))
	for j := 0; j < n/32; j++ {
		var m float32
		for _, v := range x[32*j : 32*j+32] {
			m = max(m, float32(math.Abs(float64(v))))
		}
		d := m / 127
		for i, v := range x[32*j : 32*j+32] {
			var q int8
			if m != 0 {
				q = int8(math.RoundToEven(float64(v / d)))
			}
			out[32*j+i] = byte(q)
		}
		binary.LittleEndian.PutUint32(out[n+4*j:], math.Float32bits(d))
	}
	return out
}

// dequantQ8x turns a quant_q8x vector of n floats back into floats.
func dequantQ8x(b []byte, n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		d := math.Float32frombits(binary.LittleEndian.Uint32(b[n+4*(i/32):]))
		x[i] = float32(int8(b[i])) * d
	}
	return x
}

// TestIQKernelsQ8 checks quant_q8x against the CPU bit for bit, then each integer i-quant kernel
// against quant.Dot of the weights with the dequantized inputs, for per-slot and shared inputs.
func TestIQKernelsQ8(t *testing.T) {
	d := openOrSkip(t)
	mod, err := d.LoadPTX(IQKernelsPTX)
	if err != nil {
		t.Fatal(err)
	}
	qfn, err := mod.Function("quant_q8x")
	if err != nil {
		t.Fatal(err)
	}
	sgn, _ := d.Alloc(128)
	if err := Upload(d, sgn, 0, quant.KSigns()); err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewSource(7))
	for _, it := range iqTypes {
		fn, err := mod.Function(IQKernelNameQ8(it.g))
		if err != nil {
			t.Fatal(err)
		}
		fh, err := mod.Function(IQKernelNameQ8H(it.g))
		if err != nil {
			t.Fatal(err)
		}
		grid := quant.GridTable(it.q)
		tab, _ := d.Alloc(len(grid))
		Upload(d, tab, 0, grid)
		for _, sh := range [][2]int{{512, 2048}, {2048, 512}, {13, 256}} {
			for _, shared := range []bool{false, true} {
				rows, cols := sh[0], sh[1]
				const nexp = 16
				bb := IQBlockBytes(it.g)
				rowBytes := cols / 256 * bb
				estr := rows * rowBytes
				w := randIQ(rng, bb, nexp*rows*cols/256)
				ids := []int{3, 0, 15, 7, 7, 9, 1, 12}
				nvec := 8
				if shared {
					nvec = 1
				}
				// inputs with a stride bigger than cols, an all-zero block and a wide range
				xstr := cols + 64
				x := make([]float32, nvec*xstr)
				for i := range x {
					x[i] = float32(rng.NormFloat64() * math.Exp(rng.NormFloat64()))
				}
				for i := 0; i < 32; i++ {
					x[32+i] = 0
				}
				vb := Q8xBytes(cols)
				wb, _ := d.Alloc(len(w))
				xb, _ := d.Alloc(4 * len(x))
				qb, _ := d.Alloc(nvec * vb)
				yb, _ := d.Alloc(4 * 8 * rows)
				Upload(d, wb, 0, w)
				Upload(d, xb, 0, x)
				nw := nvec * cols / 32
				if err := qfn.Launch([3]uint32{uint32((nw + 7) / 8), 1, 1}, [3]uint32{256, 1, 1}, 0,
					xb.Ptr, qb.Ptr, uint32(cols), uint32(nvec), uint32(xstr)); err != nil {
					t.Fatal(err)
				}
				qx := make([]byte, nvec*vb)
				if err := Download(d, qb, 0, qx); err != nil {
					t.Fatal(err)
				}
				xs := make([][]float32, nvec)
				for v := 0; v < nvec; v++ {
					want := quantQ8xCPU(x[v*xstr : v*xstr+cols])
					got := qx[v*vb : (v+1)*vb]
					for i := range want {
						if want[i] != got[i] {
							t.Fatalf("quant_q8x n=%d vector %d byte %d: gpu %d cpu %d", cols, v, i, got[i], want[i])
						}
					}
					xs[v] = dequantQ8x(want, cols)
				}
				var ids0, ids1 uint32
				for s := 0; s < 4; s++ {
					ids0 |= uint32(ids[s]) << (8 * s)
					ids1 |= uint32(ids[s+4]) << (8 * s)
				}
				kstr := vb
				if shared {
					kstr = 0
				}
				// the whole-warp kernel, and for rows of at most 512 the half-warp one
				kernels := []struct {
					name string
					fn   *Function
					rpb  int // rows per block
				}{{IQKernelNameQ8(it.g), fn, 8}}
				if cols <= 512 {
					kernels = append(kernels, struct {
						name string
						fn   *Function
						rpb  int
					}{IQKernelNameQ8H(it.g), fh, 16})
				}
				for _, k := range kernels {
					err := k.fn.Launch([3]uint32{uint32((rows + k.rpb - 1) / k.rpb), 8, 1}, [3]uint32{256, 1, 1}, 0,
						wb.Ptr, qb.Ptr, yb.Ptr, tab.Ptr, sgn.Ptr, uint32(rows), uint32(cols), uint64(estr), uint32(kstr), ids0, ids1)
					if err != nil {
						t.Fatal(err)
					}
					y := make([]float32, 8*rows)
					if err := Download(d, yb, 0, y); err != nil {
						t.Fatal(err)
					}
					for s := 0; s < 8; s++ {
						xv := xs[0]
						if !shared {
							xv = xs[s]
						}
						for r := 0; r < rows; r++ {
							off := ids[s]*estr + r*rowBytes
							want := quant.Dot(it.q, w[off:off+rowBytes], xv)
							got := y[s*rows+r]
							if math.Abs(float64(got-want)) > 1e-3*(1+math.Abs(float64(want))) {
								t.Fatalf("%s %dx%d shared=%v slot %d row %d: gpu %g cpu %g",
									k.name, rows, cols, shared, s, r, got, want)
							}
						}
					}
				}
				d.Free(wb)
				d.Free(xb)
				d.Free(qb)
				d.Free(yb)
			}
		}
		d.Free(tab)
	}
}
