//go:build !(goexperiment.simd && amd64)

package quant

// Scalar version of the q8_K inner loop (same integer arithmetic as q8k_simd_amd64.go).

type acc8 = int32

// SIMDQ8K reports whether the vectorized q8_K kernels are compiled in and usable.
var SIMDQ8K = false

func accZero() acc8       { return 0 }
func accSum(a acc8) int32 { return a }

func dot32(g, m [4]uint64, q *[32]int8, lo, hi int) int32 {
	var s int32
	for j := lo; j < hi; j++ {
		w := int32(uint8(g[j>>3] >> (8 * uint(j&7))))
		x := int32(q[j])
		if uint8(m[j>>3]>>(8*uint(j&7))) != 0 {
			x = -x
		}
		s += w * x
	}
	return s
}

func sub32(g0, g1, g2, g3, m0, m1, m2, m3 uint64, q *[32]int8, ls int16, acc acc8) acc8 {
	g, m := [4]uint64{g0, g1, g2, g3}, [4]uint64{m0, m1, m2, m3}
	return acc + int32(ls)*dot32(g, m, q, 0, 32)
}

func sub16x2(g0, g1, g2, g3, m0, m1, m2, m3 uint64, q *[32]int8, ls1, ls2 int16, acc acc8) acc8 {
	g, m := [4]uint64{g0, g1, g2, g3}, [4]uint64{m0, m1, m2, m3}
	return acc + int32(ls1)*dot32(g, m, q, 0, 16) + int32(ls2)*dot32(g, m, q, 16, 32)
}
