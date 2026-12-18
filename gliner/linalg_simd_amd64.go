//go:build goexperiment.simd && amd64

package gliner

import (
	"math"
	"simd/archsimd"
	"unsafe"
)

// SIMD reports which vector kernel the encoder uses.
var SIMD = func() string {
	switch {
	case archsimd.X86.AVX512():
		return "avx512"
	case archsimd.X86.AVX2() && archsimd.X86.FMA():
		return "avx2"
	}
	return "none"
}()

var useAVX512, useAVX2 = SIMD == "avx512", SIMD == "avx2"

func dot(a, b []float32) float32 {
	n := len(a)
	if !useAVX2 && !useAVX512 || n < 32 {
		return dotGeneric(a, b)
	}
	b = b[:n]
	// Four independent accumulators hide the FMA latency.
	var a0, a1, a2, a3 archsimd.Float32x8
	i := 0
	for ; i+32 <= n; i += 32 {
		a0 = archsimd.LoadFloat32x8Slice(a[i:]).MulAdd(archsimd.LoadFloat32x8Slice(b[i:]), a0)
		a1 = archsimd.LoadFloat32x8Slice(a[i+8:]).MulAdd(archsimd.LoadFloat32x8Slice(b[i+8:]), a1)
		a2 = archsimd.LoadFloat32x8Slice(a[i+16:]).MulAdd(archsimd.LoadFloat32x8Slice(b[i+16:]), a2)
		a3 = archsimd.LoadFloat32x8Slice(a[i+24:]).MulAdd(archsimd.LoadFloat32x8Slice(b[i+24:]), a3)
	}
	var t [8]float32
	a0.Add(a1).Add(a2.Add(a3)).Store(&t)
	s := ((t[0] + t[4]) + (t[1] + t[5])) + ((t[2] + t[6]) + (t[3] + t[7]))
	for ; i < n; i++ {
		s += a[i] * b[i]
	}
	return s
}

func at(p unsafe.Pointer, i int) unsafe.Pointer { return unsafe.Add(p, 4*i) }

func ld16(p unsafe.Pointer) archsimd.Float32x16 { return archsimd.LoadFloat32x16((*[16]float32)(p)) }
func ld8(p unsafe.Pointer) archsimd.Float32x8   { return archsimd.LoadFloat32x8((*[8]float32)(p)) }

// kernel computes out[i:i+rows, j:j+32] = x[i:i+rows, :k] · w (+ b[j:j+32]), where row p of
// the weight tile is w[p*ws : p*ws+32]. Each kernel checks its bounds once, then uses
// unchecked pointer loads.
func kernel(out, x []float32, k int, w []float32, ws, n int, b []float32, i, rows, j int) {
	switch {
	case useAVX512 && rows == 4:
		k4x32(out, x, k, w, ws, n, b, i, j)
	case useAVX512:
		for r := 0; r < rows; r++ {
			k1x32(out, x, k, w, ws, n, b, i+r, j)
		}
	case useAVX2:
		for r := 0; r < rows; r++ {
			k1x32avx2(out, x, k, w, ws, n, b, i+r, j)
		}
	default:
		tileGeneric(out, x, k, w, ws, n, b, i, rows, j, tileN)
	}
}

func k4x32(out, x []float32, k int, w []float32, ws, n int, b []float32, i, j int) {
	_ = x[(i+4)*k-1]
	_ = w[(k-1)*ws+31]
	_ = out[(i+3)*n+j+31]
	px := unsafe.Pointer(&x[i*k])
	pw := unsafe.Pointer(&w[0])
	var c00, c01, c10, c11, c20, c21, c30, c31 archsimd.Float32x16
	if b != nil {
		c00, c01 = ld16(unsafe.Pointer(&b[j])), ld16(unsafe.Pointer(&b[j+16]))
		c10, c11, c20, c21, c30, c31 = c00, c01, c00, c01, c00, c01
	}
	for p := 0; p < k; p++ {
		q := at(pw, p*ws)
		w0, w1 := ld16(q), ld16(at(q, 16))
		v := archsimd.BroadcastFloat32x16(*(*float32)(at(px, p)))
		c00, c01 = w0.MulAdd(v, c00), w1.MulAdd(v, c01)
		v = archsimd.BroadcastFloat32x16(*(*float32)(at(px, k+p)))
		c10, c11 = w0.MulAdd(v, c10), w1.MulAdd(v, c11)
		v = archsimd.BroadcastFloat32x16(*(*float32)(at(px, 2*k+p)))
		c20, c21 = w0.MulAdd(v, c20), w1.MulAdd(v, c21)
		v = archsimd.BroadcastFloat32x16(*(*float32)(at(px, 3*k+p)))
		c30, c31 = w0.MulAdd(v, c30), w1.MulAdd(v, c31)
	}
	po := unsafe.Pointer(&out[i*n+j])
	c00.Store((*[16]float32)(po))
	c01.Store((*[16]float32)(at(po, 16)))
	po = at(po, n)
	c10.Store((*[16]float32)(po))
	c11.Store((*[16]float32)(at(po, 16)))
	po = at(po, n)
	c20.Store((*[16]float32)(po))
	c21.Store((*[16]float32)(at(po, 16)))
	po = at(po, n)
	c30.Store((*[16]float32)(po))
	c31.Store((*[16]float32)(at(po, 16)))
}

func k1x32(out, x []float32, k int, w []float32, ws, n int, b []float32, i, j int) {
	_ = x[(i+1)*k-1]
	_ = w[(k-1)*ws+31]
	_ = out[i*n+j+31]
	px := unsafe.Pointer(&x[i*k])
	pw := unsafe.Pointer(&w[0])
	var c0, c1 archsimd.Float32x16
	if b != nil {
		c0, c1 = ld16(unsafe.Pointer(&b[j])), ld16(unsafe.Pointer(&b[j+16]))
	}
	for p := 0; p < k; p++ {
		v := archsimd.BroadcastFloat32x16(*(*float32)(at(px, p)))
		q := at(pw, p*ws)
		c0, c1 = ld16(q).MulAdd(v, c0), ld16(at(q, 16)).MulAdd(v, c1)
	}
	po := unsafe.Pointer(&out[i*n+j])
	c0.Store((*[16]float32)(po))
	c1.Store((*[16]float32)(at(po, 16)))
}

func k1x32avx2(out, x []float32, k int, w []float32, ws, n int, b []float32, i, j int) {
	_ = x[(i+1)*k-1]
	_ = w[(k-1)*ws+31]
	_ = out[i*n+j+31]
	px := unsafe.Pointer(&x[i*k])
	pw := unsafe.Pointer(&w[0])
	var c0, c1, c2, c3 archsimd.Float32x8
	if b != nil {
		pb := unsafe.Pointer(&b[j])
		c0, c1, c2, c3 = ld8(pb), ld8(at(pb, 8)), ld8(at(pb, 16)), ld8(at(pb, 24))
	}
	for p := 0; p < k; p++ {
		v := archsimd.BroadcastFloat32x8(*(*float32)(at(px, p)))
		q := at(pw, p*ws)
		c0, c1 = ld8(q).MulAdd(v, c0), ld8(at(q, 8)).MulAdd(v, c1)
		c2, c3 = ld8(at(q, 16)).MulAdd(v, c2), ld8(at(q, 24)).MulAdd(v, c3)
	}
	po := unsafe.Pointer(&out[i*n+j])
	c0.Store((*[8]float32)(po))
	c1.Store((*[8]float32)(at(po, 8)))
	c2.Store((*[8]float32)(at(po, 16)))
	c3.Store((*[8]float32)(at(po, 24)))
}

func bc(v float32) archsimd.Float32x16 { return archsimd.BroadcastFloat32x16(v) }

func erf16(x archsimd.Float32x16) archsimd.Float32x16 {
	x = x.Max(bc(-4)).Min(bc(4))
	x2 := x.Mul(x)
	p := bc(erfA1).MulAdd(x2, bc(erfA3))
	p = p.MulAdd(x2, bc(erfA5))
	p = p.MulAdd(x2, bc(erfA7))
	p = p.MulAdd(x2, bc(erfA9))
	p = p.MulAdd(x2, bc(erfA11))
	p = p.MulAdd(x2, bc(erfA13))
	q := bc(erfB0).MulAdd(x2, bc(erfB2))
	q = q.MulAdd(x2, bc(erfB4))
	q = q.MulAdd(x2, bc(erfB6))
	q = q.MulAdd(x2, bc(erfB8))
	return x.Mul(p).Div(q)
}

func exp16(x archsimd.Float32x16) archsimd.Float32x16 {
	x = x.Max(bc(expLo)).Min(bc(expHi))
	n := x.Mul(bc(log2e)).RoundToEvenScaled(0)
	r := n.Mul(bc(-ln2Hi)).Add(x)
	r = n.Mul(bc(-ln2Lo)).Add(r)
	p := bc(expP0).MulAdd(r, bc(expP1))
	p = p.MulAdd(r, bc(expP2))
	p = p.MulAdd(r, bc(expP3))
	p = p.MulAdd(r, bc(expP4))
	p = p.MulAdd(r, bc(expP5))
	y := p.Mul(r).MulAdd(r, r).Add(bc(1))
	scale := n.ConvertToInt32().Add(archsimd.BroadcastInt32x16(127)).ShiftAllLeft(23).AsFloat32x16()
	return y.Mul(scale)
}

func geluSlice(x []float32) {
	if !useAVX512 {
		geluGeneric(x)
		return
	}
	i := 0
	for ; i+16 <= len(x); i += 16 {
		v := archsimd.LoadFloat32x16Slice(x[i:])
		e := erf16(v.Mul(bc(math.Sqrt2 / 2)))
		v.Mul(bc(0.5)).Mul(e.Add(bc(1))).StoreSlice(x[i:])
	}
	geluGeneric(x[i:])
}

func expSub(x []float32, m float32) float32 {
	if !useAVX512 {
		return expSubGeneric(x, m)
	}
	acc := archsimd.Float32x16{}
	mv := bc(m)
	i := 0
	for ; i+16 <= len(x); i += 16 {
		e := exp16(archsimd.LoadFloat32x16Slice(x[i:]).Sub(mv))
		e.StoreSlice(x[i:])
		acc = acc.Add(e)
	}
	var t [16]float32
	acc.Store(&t)
	var s float32
	for _, v := range t {
		s += v
	}
	return s + expSubGeneric(x[i:], m)
}
