package quant

import "math"

// Float views of the reference grids and sign tables, built once from the
// verbatim tables in tables.go. They let the dot kernels avoid byte->float
// conversions and branches in the hot loop.
var (
	iq2xxsGridF [256][8]float32
	iq2xsGridF  [512][8]float32
	iq2sGridF   [1024][8]float32
	iq3xxsGridF [256][4]float32
	iq3sGridF   [512][4]float32
	iq4nlF      [16]float32

	// signMask256[s][j] has the float32 sign bit set when bit j of s is set.
	signMask256 [256][8]uint32
	// signMask128[k] = signMask256[ksigns_iq2xs[k]].
	signMask128 [128][8]uint32
)

func init() {
	unpack8 := func(v uint64, dst *[8]float32) {
		for j := 0; j < 8; j++ {
			dst[j] = float32(uint8(v >> (8 * j)))
		}
	}
	unpack4 := func(v uint32, dst *[4]float32) {
		for j := 0; j < 4; j++ {
			dst[j] = float32(uint8(v >> (8 * j)))
		}
	}
	for i, v := range iq2xxs_grid {
		unpack8(v, &iq2xxsGridF[i])
	}
	for i, v := range iq2xs_grid {
		unpack8(v, &iq2xsGridF[i])
	}
	for i, v := range iq2s_grid {
		unpack8(v, &iq2sGridF[i])
	}
	for i, v := range iq3xxs_grid {
		unpack4(v, &iq3xxsGridF[i])
	}
	for i, v := range iq3s_grid {
		unpack4(v, &iq3sGridF[i])
	}
	for i, v := range kvalues_iq4nl {
		iq4nlF[i] = float32(v)
	}
	for s := 0; s < 256; s++ {
		for j := 0; j < 8; j++ {
			if uint8(s)&kmask_iq2xs[j] != 0 {
				signMask256[s][j] = 0x80000000
			}
		}
	}
	for k := 0; k < 128; k++ {
		signMask128[k] = signMask256[ksigns_iq2xs[k]]
	}
}

// flip returns x with its sign bit xor-ed with m (m is 0 or 0x80000000).
func flip(x float32, m uint32) float32 { return math.Float32frombits(math.Float32bits(x) ^ m) }

// dot8s returns sum_j g[j] * (±x[j]) with the signs given by m.
func dot8s(g *[8]float32, m *[8]uint32, x *[8]float32) float32 {
	return ((g[0]*flip(x[0], m[0]) + g[1]*flip(x[1], m[1])) + (g[2]*flip(x[2], m[2]) + g[3]*flip(x[3], m[3]))) +
		((g[4]*flip(x[4], m[4]) + g[5]*flip(x[5], m[5])) + (g[6]*flip(x[6], m[6]) + g[7]*flip(x[7], m[7])))
}

// dot44s is dot8s for two 4-wide grid entries (iq3 types).
func dot44s(g1, g2 *[4]float32, m *[8]uint32, x *[8]float32) float32 {
	return ((g1[0]*flip(x[0], m[0]) + g1[1]*flip(x[1], m[1])) + (g1[2]*flip(x[2], m[2]) + g1[3]*flip(x[3], m[3]))) +
		((g2[0]*flip(x[4], m[4]) + g2[1]*flip(x[5], m[5])) + (g2[2]*flip(x[6], m[6]) + g2[3]*flip(x[7], m[7])))
}

// getScaleMinK4 decodes the 6-bit scale and min j (0..7) of a Q4_K/Q5_K block.
func getScaleMinK4(j int, q *[12]byte) (sc, m uint8) {
	if j < 4 {
		return q[j&3] & 63, q[(j&3)+4] & 63
	}
	j &= 7
	return (q[j+4] & 0xF) | ((q[j-4] >> 6) << 4), (q[j+4] >> 4) | ((q[j] >> 6) << 4)
}

// q3kScales decodes the 16 signed 6-bit scales of a Q3_K block (already -32).
func q3kScales(s *[12]byte) [16]int8 {
	const kmask1 = 0x03030303
	const kmask2 = 0x0f0f0f0f
	a0 := le32(s[0:4])
	a1 := le32(s[4:8])
	tmp := le32(s[8:12])
	var aux [4]uint32
	aux[2] = ((a0 >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4)
	aux[3] = ((a1 >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4)
	aux[0] = (a0 & kmask2) | (((tmp >> 0) & kmask1) << 4)
	aux[1] = (a1 & kmask2) | (((tmp >> 2) & kmask1) << 4)
	var out [16]int8
	for i := 0; i < 16; i++ {
		out[i] = int8(uint8(aux[i/4]>>(8*(i%4)))) - 32
	}
	return out
}
