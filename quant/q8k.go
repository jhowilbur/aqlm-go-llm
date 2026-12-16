package quant

import "math"

// Integer dot products for the 2- and 3-bit expert formats, the way llama.cpp does them:
// the activation vector is quantized once to int8 with one float scale per 256 values
// (q8_K), and each weight row is then multiplied in integer arithmetic. On amd64 builds made
// with GOEXPERIMENT=simd the inner loop uses AVX2 (see q8k_simd_amd64.go); other builds use a
// scalar version of the same arithmetic (q8k_generic.go), so results are identical.

// Q8K holds an activation vector quantized to int8, one scale per QK_K values.
type Q8K struct {
	Q []int8
	D []float32
}

// QuantizeQ8K quantizes x (len a multiple of QK_K) into v, reusing v's storage.
func QuantizeQ8K(x []float32, v *Q8K) {
	n := len(x)
	if cap(v.Q) < n {
		v.Q = make([]int8, n)
	}
	if cap(v.D) < n/QK_K {
		v.D = make([]float32, n/QK_K)
	}
	v.Q, v.D = v.Q[:n], v.D[:n/QK_K]
	for b := 0; b < n/QK_K; b++ {
		xs := x[b*QK_K : (b+1)*QK_K]
		var amax float32
		for _, f := range xs {
			if a := float32(math.Abs(float64(f))); a > amax {
				amax = a
			}
		}
		if amax == 0 {
			v.D[b] = 0
			clear(v.Q[b*QK_K : (b+1)*QK_K])
			continue
		}
		id := 127 / amax
		v.D[b] = amax / 127
		q := v.Q[b*QK_K : (b+1)*QK_K]
		for i, f := range xs {
			q[i] = int8(math.Round(float64(f * id)))
		}
	}
}

// HasDotQ8K reports whether DotQ8K supports type t.
func HasDotQ8K(t Type) bool {
	switch t {
	case IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS:
		return true
	}
	return false
}

// DotQ8K returns the dot product of a weight row of type t with a quantized vector whose
// length equals the row length (q and d cover exactly that range).
func DotQ8K(t Type, row []byte, q []int8, d []float32) float32 {
	switch t {
	case IQ2_XXS:
		return dotQ8IQ2_XXS(row, q, d)
	case IQ2_XS:
		return dotQ8IQ2_XS(row, q, d)
	case IQ2_S:
		return dotQ8IQ2_S(row, q, d)
	case IQ3_XXS:
		return dotQ8IQ3_XXS(row, q, d)
	}
	panic("quant: DotQ8K: unsupported type " + t.String())
}

// signBytes128[k] has byte j = 0xff where the j-th of 8 weights is negative (ksigns index k);
// signBytes256 is the same for a raw 8-bit sign byte.
var signBytes128 [128]uint64
var signBytes256 [256]uint64

// iq3xxsPair[a|b<<8] packs two 4-value iq3xxs grid entries into 8 bytes.
func iq3pair(a, b uint8) uint64 { return uint64(iq3xxs_grid[a]) | uint64(iq3xxs_grid[b])<<32 }

func init() {
	for s := 0; s < 256; s++ {
		var m uint64
		for j := 0; j < 8; j++ {
			if uint8(s)&kmask_iq2xs[j] != 0 {
				m |= 0xff << (8 * j)
			}
		}
		signBytes256[s] = m
	}
	for k := 0; k < 128; k++ {
		signBytes128[k] = signBytes256[ksigns_iq2xs[k]]
	}
}

func dotQ8IQ2_XXS(row []byte, q []int8, d []float32) float32 {
	var sum float32
	for i := 0; i < len(d); i++ {
		b := (*[66]byte)(row[66*i : 66*i+66])
		acc := accZero()
		for ib := 0; ib < 8; ib++ {
			qs := (*[8]byte)(b[2+8*ib : 10+8*ib])
			a := le32(qs[4:8])
			off := QK_K*i + 32*ib
			acc = sub32(iq2xxs_grid[qs[0]], iq2xxs_grid[qs[1]], iq2xxs_grid[qs[2]], iq2xxs_grid[qs[3]],
				signBytes128[a&127], signBytes128[(a>>7)&127], signBytes128[(a>>14)&127], signBytes128[(a>>21)&127],
				(*[32]int8)(q[off:off+32]), int16(2*(a>>28)+1), acc)
		}
		sum += halfAt(b[0:2]) * d[i] * float32(accSum(acc))
	}
	return sum * 0.125
}

func dotQ8IQ2_XS(row []byte, q []int8, d []float32) float32 {
	var sum float32
	for i := 0; i < len(d); i++ {
		b := (*[74]byte)(row[74*i : 74*i+74])
		scales := (*[8]byte)(b[66:74])
		acc := accZero()
		for ib := 0; ib < 8; ib++ {
			qs := (*[8]byte)(b[2+8*ib : 10+8*ib])
			sc := scales[ib]
			v0, v1, v2, v3 := le16(qs[0:2]), le16(qs[2:4]), le16(qs[4:6]), le16(qs[6:8])
			off := QK_K*i + 32*ib
			acc = sub16x2(iq2xs_grid[v0&511], iq2xs_grid[v1&511], iq2xs_grid[v2&511], iq2xs_grid[v3&511],
				signBytes128[v0>>9], signBytes128[v1>>9], signBytes128[v2>>9], signBytes128[v3>>9],
				(*[32]int8)(q[off:off+32]), int16(2*(sc&0xf)+1), int16(2*(sc>>4)+1), acc)
		}
		sum += halfAt(b[0:2]) * d[i] * float32(accSum(acc))
	}
	return sum * 0.125
}

func dotQ8IQ2_S(row []byte, q []int8, d []float32) float32 {
	var sum float32
	for i := 0; i < len(d); i++ {
		b := (*[82]byte)(row[82*i : 82*i+82])
		qh := (*[8]byte)(b[66:74])
		scales := (*[8]byte)(b[74:82])
		acc := accZero()
		for ib := 0; ib < 8; ib++ {
			qs := (*[4]byte)(b[2+4*ib : 6+4*ib])
			sg := (*[4]byte)(b[34+4*ib : 38+4*ib])
			h := uint(qh[ib])
			sc := scales[ib]
			off := QK_K*i + 32*ib
			acc = sub16x2(iq2s_grid[(uint(qs[0])|(h<<8)&0x300)&1023], iq2s_grid[(uint(qs[1])|(h<<6)&0x300)&1023],
				iq2s_grid[(uint(qs[2])|(h<<4)&0x300)&1023], iq2s_grid[(uint(qs[3])|(h<<2)&0x300)&1023],
				signBytes256[sg[0]], signBytes256[sg[1]], signBytes256[sg[2]], signBytes256[sg[3]],
				(*[32]int8)(q[off:off+32]), int16(2*(sc&0xf)+1), int16(2*(sc>>4)+1), acc)
		}
		sum += halfAt(b[0:2]) * d[i] * float32(accSum(acc))
	}
	return sum * 0.125
}

func dotQ8IQ3_XXS(row []byte, q []int8, d []float32) float32 {
	var sum float32
	for i := 0; i < len(d); i++ {
		b := (*[98]byte)(row[98*i : 98*i+98])
		acc := accZero()
		for ib := 0; ib < 8; ib++ {
			qs := (*[8]byte)(b[2+8*ib : 10+8*ib])
			a := le32(b[66+4*ib : 70+4*ib])
			off := QK_K*i + 32*ib
			acc = sub32(iq3pair(qs[0], qs[1]), iq3pair(qs[2], qs[3]), iq3pair(qs[4], qs[5]), iq3pair(qs[6], qs[7]),
				signBytes128[a&127], signBytes128[(a>>7)&127], signBytes128[(a>>14)&127], signBytes128[(a>>21)&127],
				(*[32]int8)(q[off:off+32]), int16(2*(a>>28)+1), acc)
		}
		sum += halfAt(b[0:2]) * d[i] * float32(accSum(acc))
	}
	return sum * 0.25
}
