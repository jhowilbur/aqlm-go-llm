//go:build goexperiment.simd && amd64

package quant

import "simd/archsimd"

// AVX2 inner loop for the q8_K integer dots. accZero/sub32/sub16x2/accSum are the only
// architecture-specific pieces; q8k_generic.go has the scalar equivalents.

type acc8 = archsimd.Int32x8

// SIMDQ8K reports whether the vectorized q8_K kernels are compiled in and usable.
var SIMDQ8K = archsimd.X86.AVX2()

func accZero() acc8 { return archsimd.Int32x8{} }

func accSum(a acc8) int32 {
	var s [8]int32
	a.Store(&s)
	return s[0] + s[1] + s[2] + s[3] + s[4] + s[5] + s[6] + s[7]
}

// vec4 builds a vector from four 64-bit values held in registers.
func vec4(a, b, c, d uint64) archsimd.Uint64x4 {
	lo := archsimd.Uint64x2{}.SetElem(0, a).SetElem(1, b)
	hi := archsimd.Uint64x2{}.SetElem(0, c).SetElem(1, d)
	return archsimd.Uint64x4{}.SetLo(lo).SetHi(hi)
}

func signedDot(g0, g1, g2, g3, m0, m1, m2, m3 uint64, q *[32]int8) archsimd.Int16x16 {
	gv := vec4(g0, g1, g2, g3).AsUint8x32()
	mv := vec4(m0, m1, m2, m3).AsInt8x32()
	xs := archsimd.LoadInt8x32(q).Xor(mv).Sub(mv)
	return gv.DotProductPairsSaturated(xs)
}

// sub32 adds ls * sum_j g[j]*sign[j]*q[j] over 32 values to acc (g and the 0/-1 sign bytes m
// come as four 64-bit words each).
func sub32(g0, g1, g2, g3, m0, m1, m2, m3 uint64, q *[32]int8, ls int16, acc acc8) acc8 {
	return acc.Add(signedDot(g0, g1, g2, g3, m0, m1, m2, m3, q).DotProductPairs(archsimd.BroadcastInt16x16(ls)))
}

// sub16x2 is sub32 with scale ls1 for the first 16 values and ls2 for the last 16.
func sub16x2(g0, g1, g2, g3, m0, m1, m2, m3 uint64, q *[32]int8, ls1, ls2 int16, acc acc8) acc8 {
	s := archsimd.Int16x16{}.SetLo(archsimd.BroadcastInt16x8(ls1)).SetHi(archsimd.BroadcastInt16x8(ls2))
	return acc.Add(signedDot(g0, g1, g2, g3, m0, m1, m2, m3, q).DotProductPairs(s))
}
