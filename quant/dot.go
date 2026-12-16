package quant

import (
	"fmt"
	"math"
)

// Dot returns the dot product of one quantized row of type t (len(x)
// elements, RowBytes(t, len(x)) bytes) with the float32 vector x, without
// materializing the dequantized row. It panics on unsupported types or
// short rows.
func Dot(t Type, row []byte, x []float32) float32 {
	n := len(x)
	need := RowBytes(t, n)
	if len(row) < need {
		panic(fmt.Sprintf("quant: Dot %v: row has %d bytes, need %d", t, len(row), need))
	}
	return dotKernel(t)(row[:need], x)
}

type dotFunc func(row []byte, x []float32) float32

func dotKernel(t Type) dotFunc {
	switch t {
	case F32:
		return dotF32
	case F16:
		return dotF16
	case BF16:
		return dotBF16
	case Q4_0:
		return dotQ4_0
	case Q4_1:
		return dotQ4_1
	case Q5_0:
		return dotQ5_0
	case Q5_1:
		return dotQ5_1
	case Q8_0:
		return dotQ8_0
	case Q2_K:
		return dotQ2_K
	case Q3_K:
		return dotQ3_K
	case Q4_K:
		return dotQ4_K
	case Q5_K:
		return dotQ5_K
	case Q6_K:
		return dotQ6_K
	case IQ2_XXS:
		return dotIQ2_XXS
	case IQ2_XS:
		return dotIQ2_XS
	case IQ2_S:
		return dotIQ2_S
	case IQ3_XXS:
		return dotIQ3_XXS
	case IQ3_S:
		return dotIQ3_S
	case IQ4_NL:
		return dotIQ4_NL
	case IQ4_XS:
		return dotIQ4_XS
	}
	panic(fmt.Sprintf("quant: Dot: unsupported type %v", t))
}

// ---- float types ----

func dotF32(row []byte, x []float32) float32 {
	var s0, s1, s2, s3 float32
	n := len(x)
	i := 0
	for ; i+4 <= n; i += 4 {
		b := (*[16]byte)(row[4*i : 4*i+16])
		xx := (*[4]float32)(x[i : i+4])
		s0 += math.Float32frombits(le32(b[0:4])) * xx[0]
		s1 += math.Float32frombits(le32(b[4:8])) * xx[1]
		s2 += math.Float32frombits(le32(b[8:12])) * xx[2]
		s3 += math.Float32frombits(le32(b[12:16])) * xx[3]
	}
	for ; i < n; i++ {
		s0 += math.Float32frombits(le32(row[4*i:])) * x[i]
	}
	return (s0 + s1) + (s2 + s3)
}

func dotF16(row []byte, x []float32) float32 {
	var s0, s1, s2, s3 float32
	n := len(x)
	i := 0
	for ; i+4 <= n; i += 4 {
		b := (*[8]byte)(row[2*i : 2*i+8])
		xx := (*[4]float32)(x[i : i+4])
		s0 += FP16ToF32(le16(b[0:2])) * xx[0]
		s1 += FP16ToF32(le16(b[2:4])) * xx[1]
		s2 += FP16ToF32(le16(b[4:6])) * xx[2]
		s3 += FP16ToF32(le16(b[6:8])) * xx[3]
	}
	for ; i < n; i++ {
		s0 += FP16ToF32(le16(row[2*i:])) * x[i]
	}
	return (s0 + s1) + (s2 + s3)
}

func dotBF16(row []byte, x []float32) float32 {
	var s0, s1, s2, s3 float32
	n := len(x)
	i := 0
	for ; i+4 <= n; i += 4 {
		b := (*[8]byte)(row[2*i : 2*i+8])
		xx := (*[4]float32)(x[i : i+4])
		s0 += BF16ToF32(le16(b[0:2])) * xx[0]
		s1 += BF16ToF32(le16(b[2:4])) * xx[1]
		s2 += BF16ToF32(le16(b[4:6])) * xx[2]
		s3 += BF16ToF32(le16(b[6:8])) * xx[3]
	}
	for ; i < n; i++ {
		s0 += BF16ToF32(le16(row[2*i:])) * x[i]
	}
	return (s0 + s1) + (s2 + s3)
}

// ---- 32-element block types ----

func dotQ8_0(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/32; i++ {
		b := (*[34]byte)(row[34*i : 34*i+34])
		xs := (*[32]float32)(x[32*i : 32*i+32])
		d := halfAt(b[0:2])
		q := (*[32]byte)(b[2:34])
		var a0, a1, a2, a3 float32
		for l := 0; l < 32; l += 4 {
			qq := (*[4]byte)(q[l : l+4])
			xx := (*[4]float32)(xs[l : l+4])
			a0 += i8F[qq[0]] * xx[0]
			a1 += i8F[qq[1]] * xx[1]
			a2 += i8F[qq[2]] * xx[2]
			a3 += i8F[qq[3]] * xx[3]
		}
		sum += d * ((a0 + a1) + (a2 + a3))
	}
	return sum
}

func dotQ4_0(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/32; i++ {
		b := (*[18]byte)(row[18*i : 18*i+18])
		xs := (*[32]float32)(x[32*i : 32*i+32])
		d := halfAt(b[0:2])
		q := (*[16]byte)(b[2:18])
		var a0, a1, a2, a3 float32
		for l := 0; l < 16; l += 2 {
			qq := (*[2]byte)(q[l : l+2])
			lo := (*[2]float32)(xs[l : l+2])
			hi := (*[2]float32)(xs[16+l : 18+l])
			a0 += float32(int(qq[0]&15)-8) * lo[0]
			a1 += float32(int(qq[1]&15)-8) * lo[1]
			a2 += float32(int(qq[0]>>4)-8) * hi[0]
			a3 += float32(int(qq[1]>>4)-8) * hi[1]
		}
		sum += d * ((a0 + a1) + (a2 + a3))
	}
	return sum
}

func dotQ4_1(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/32; i++ {
		b := (*[20]byte)(row[20*i : 20*i+20])
		xs := (*[32]float32)(x[32*i : 32*i+32])
		d := halfAt(b[0:2])
		m := halfAt(b[2:4])
		q := (*[16]byte)(b[4:20])
		var a0, a1, s0, s1 float32
		for l := 0; l < 16; l++ {
			a0 += float32(q[l]&15) * xs[l]
			a1 += float32(q[l]>>4) * xs[l+16]
			s0 += xs[l]
			s1 += xs[l+16]
		}
		sum += d*(a0+a1) + m*(s0+s1)
	}
	return sum
}

func dotQ5_0(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/32; i++ {
		b := (*[22]byte)(row[22*i : 22*i+22])
		xs := (*[32]float32)(x[32*i : 32*i+32])
		d := halfAt(b[0:2])
		qh := le32(b[2:6])
		q := (*[16]byte)(b[6:22])
		var a0, a1 float32
		for l := 0; l < 16; l++ {
			h0 := int((qh>>uint(l))&1) << 4
			h1 := int((qh>>uint(l+16))&1) << 4
			a0 += float32(int(q[l]&15)|h0-16) * xs[l]
			a1 += float32(int(q[l]>>4)|h1-16) * xs[l+16]
		}
		sum += d * (a0 + a1)
	}
	return sum
}

func dotQ5_1(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/32; i++ {
		b := (*[24]byte)(row[24*i : 24*i+24])
		xs := (*[32]float32)(x[32*i : 32*i+32])
		d := halfAt(b[0:2])
		m := halfAt(b[2:4])
		qh := le32(b[4:8])
		q := (*[16]byte)(b[8:24])
		var a0, a1, s0, s1 float32
		for l := 0; l < 16; l++ {
			h0 := int((qh>>uint(l))&1) << 4
			h1 := int((qh>>uint(l+16))&1) << 4
			a0 += float32(int(q[l]&15)|h0) * xs[l]
			a1 += float32(int(q[l]>>4)|h1) * xs[l+16]
			s0 += xs[l]
			s1 += xs[l+16]
		}
		sum += d*(a0+a1) + m*(s0+s1)
	}
	return sum
}

func dotIQ4_NL(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/32; i++ {
		b := (*[18]byte)(row[18*i : 18*i+18])
		xs := (*[32]float32)(x[32*i : 32*i+32])
		d := halfAt(b[0:2])
		q := (*[16]byte)(b[2:18])
		var a0, a1, a2, a3 float32
		for l := 0; l < 16; l += 2 {
			qq := (*[2]byte)(q[l : l+2])
			lo := (*[2]float32)(xs[l : l+2])
			hi := (*[2]float32)(xs[16+l : 18+l])
			a0 += iq4nlF[qq[0]&15] * lo[0]
			a1 += iq4nlF[qq[1]&15] * lo[1]
			a2 += iq4nlF[qq[0]>>4] * hi[0]
			a3 += iq4nlF[qq[1]>>4] * hi[1]
		}
		sum += d * ((a0 + a1) + (a2 + a3))
	}
	return sum
}

// ---- k-quants ----

// u8F[v] = float32(v): a table lookup is cheaper than int->float conversion.
var u8F = func() (t [256]float32) {
	for i := range t {
		t[i] = float32(i)
	}
	return
}()

// i8F[b] = float32(int8(b)).
var i8F = func() (t [256]float32) {
	for i := range t {
		t[i] = float32(int8(uint8(i)))
	}
	return
}()

// q6F[v] = float32(v - 32) for 6-bit Q6_K quants.
var q6F = func() (t [64]float32) {
	for i := range t {
		t[i] = float32(i - 32)
	}
	return
}()

// dot4bit32 returns sum(q[l]&15 * lo[l]) and sum(q[l]>>4 * hi[l]).
func dot4bit32(q *[32]byte, lo, hi *[32]float32) (dl, dh float32) {
	var a0, a1, b0, b1 float32
	for l := 0; l < 32; l += 2 {
		qq := (*[2]byte)(q[l : l+2])
		xl := (*[2]float32)(lo[l : l+2])
		xh := (*[2]float32)(hi[l : l+2])
		a0 += u8F[qq[0]&15] * xl[0]
		a1 += u8F[qq[1]&15] * xl[1]
		b0 += u8F[qq[0]>>4] * xh[0]
		b1 += u8F[qq[1]>>4] * xh[1]
	}
	return a0 + a1, b0 + b1
}

// sums32 writes the sum of each run of 32 elements of x into s.
func sums32(x []float32, s []float32) {
	for i := range s {
		xs := (*[32]float32)(x[32*i : 32*i+32])
		var a0, a1, a2, a3 float32
		for l := 0; l < 32; l += 4 {
			xx := (*[4]float32)(xs[l : l+4])
			a0 += xx[0]
			a1 += xx[1]
			a2 += xx[2]
			a3 += xx[3]
		}
		s[i] = (a0 + a1) + (a2 + a3)
	}
}

func dotQ4_K(row []byte, x []float32) float32 {
	var buf [64]float32
	var xsum []float32
	if n := len(x) / 32; n <= len(buf) {
		xsum = buf[:n]
	} else {
		xsum = make([]float32, n)
	}
	sums32(x, xsum)
	return dotQ4_KSums(row, x, xsum)
}

// dotQ4_KSums is dotQ4_K with the per-32 sums of x precomputed (MatVec
// computes them once for all rows).
func dotQ4_KSums(row []byte, x, xsum []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/QK_K; i++ {
		b := (*[144]byte)(row[144*i : 144*i+144])
		xb := (*[QK_K]float32)(x[QK_K*i : QK_K*i+QK_K])
		ss := (*[8]float32)(xsum[8*i : 8*i+8])
		d := halfAt(b[0:2])
		dmin := halfAt(b[2:4])
		sc12 := (*[12]byte)(b[4:16])
		var acc, accm float32
		for j := 0; j < 4; j++ {
			q := (*[32]byte)(b[16+32*j : 48+32*j])
			lo := (*[32]float32)(xb[64*j : 64*j+32])
			hi := (*[32]float32)(xb[64*j+32 : 64*j+64])
			dl, dh := dot4bit32(q, lo, hi)
			sc1, m1 := getScaleMinK4(2*j, sc12)
			sc2, m2 := getScaleMinK4(2*j+1, sc12)
			acc += float32(sc1)*dl + float32(sc2)*dh
			accm += float32(m1)*ss[(2*j)&7] + float32(m2)*ss[(2*j+1)&7]
		}
		sum += d*acc - dmin*accm
	}
	return sum
}

func dotQ5_K(row []byte, x []float32) float32 {
	var buf [64]float32
	var xsum []float32
	if n := len(x) / 32; n <= len(buf) {
		xsum = buf[:n]
	} else {
		xsum = make([]float32, n)
	}
	sums32(x, xsum)
	return dotQ5_KSums(row, x, xsum)
}

func dotQ5_KSums(row []byte, x, xsum []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/QK_K; i++ {
		b := (*[176]byte)(row[176*i : 176*i+176])
		xb := (*[QK_K]float32)(x[QK_K*i : QK_K*i+QK_K])
		ss := (*[8]float32)(xsum[8*i : 8*i+8])
		d := halfAt(b[0:2])
		dmin := halfAt(b[2:4])
		sc12 := (*[12]byte)(b[4:16])
		qh := (*[32]byte)(b[16:48])
		var acc, accm float32
		for j := 0; j < 4; j++ {
			q := (*[32]byte)(b[48+32*j : 80+32*j])
			lo := (*[32]float32)(xb[64*j : 64*j+32])
			hi := (*[32]float32)(xb[64*j+32 : 64*j+64])
			sh1, sh2 := uint(2*j), uint(2*j+1)
			var a0, a1, b0, b1 float32
			for l := 0; l < 32; l += 2 {
				qq := (*[2]byte)(q[l : l+2])
				hh := (*[2]byte)(qh[l : l+2])
				xl := (*[2]float32)(lo[l : l+2])
				xh := (*[2]float32)(hi[l : l+2])
				a0 += float32(qq[0]&15|(hh[0]>>sh1&1)<<4) * xl[0]
				a1 += float32(qq[1]&15|(hh[1]>>sh1&1)<<4) * xl[1]
				b0 += float32(qq[0]>>4|(hh[0]>>sh2&1)<<4) * xh[0]
				b1 += float32(qq[1]>>4|(hh[1]>>sh2&1)<<4) * xh[1]
			}
			sc1, m1 := getScaleMinK4(2*j, sc12)
			sc2, m2 := getScaleMinK4(2*j+1, sc12)
			acc += float32(sc1)*(a0+a1) + float32(sc2)*(b0+b1)
			accm += float32(m1)*ss[(2*j)&7] + float32(m2)*ss[(2*j+1)&7]
		}
		sum += d*acc - dmin*accm
	}
	return sum
}

func dotQ6_K(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/QK_K; i++ {
		b := (*[210]byte)(row[210*i : 210*i+210])
		xb := (*[QK_K]float32)(x[QK_K*i : QK_K*i+QK_K])
		d := halfAt(b[208:210])
		var acc float32
		for n := 0; n < 2; n++ {
			ql := (*[64]byte)(b[64*n : 64*n+64])
			qh := (*[32]byte)(b[128+32*n : 160+32*n])
			sc := (*[8]byte)(b[192+8*n : 200+8*n])
			xs := (*[128]float32)(xb[128*n : 128*n+128])
			for h := 0; h < 2; h++ { // l in [16h, 16h+16)
				var a1, a2, a3, a4 float32
				for l := 16 * h; l < 16*h+16; l++ {
					l0, l1, hb := ql[l&63], ql[(l+32)&63], qh[l&31]
					a1 += q6F[(l0&15|(hb&3)<<4)&63] * xs[l&127]
					a2 += q6F[(l1&15|(hb>>2&3)<<4)&63] * xs[(l+32)&127]
					a3 += q6F[(l0>>4|(hb>>4&3)<<4)&63] * xs[(l+64)&127]
					a4 += q6F[(l1>>4|(hb>>6&3)<<4)&63] * xs[(l+96)&127]
				}
				acc += float32(int8(sc[h]))*a1 + float32(int8(sc[h+2]))*a2 +
					float32(int8(sc[h+4]))*a3 + float32(int8(sc[h+6]))*a4
			}
		}
		sum += d * acc
	}
	return sum
}

func dotQ2_K(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/QK_K; i++ {
		b := (*[84]byte)(row[84*i : 84*i+84])
		xb := (*[QK_K]float32)(x[QK_K*i : QK_K*i+QK_K])
		scales := (*[16]byte)(b[0:16])
		d := halfAt(b[80:82])
		dmin := halfAt(b[82:84])
		var acc, accm float32
		is := 0
		for n := 0; n < 2; n++ {
			q := (*[32]byte)(b[16+32*n : 48+32*n])
			for j := 0; j < 4; j++ {
				shift := uint(2 * j)
				for h := 0; h < 2; h++ {
					xs := (*[16]float32)(xb[128*n+32*j+16*h : 128*n+32*j+16*h+16])
					qq := (*[16]byte)(q[16*h : 16*h+16])
					var a0, a1, s0, s1 float32
					for l := 0; l < 16; l += 2 {
						a0 += float32(qq[l]>>shift&3) * xs[l]
						a1 += float32(qq[l+1]>>shift&3) * xs[l+1]
						s0 += xs[l]
						s1 += xs[l+1]
					}
					sc := scales[is&15]
					is++
					acc += float32(sc&0xF) * (a0 + a1)
					accm += float32(sc>>4) * (s0 + s1)
				}
			}
		}
		sum += d*acc - dmin*accm
	}
	return sum
}

func dotQ3_K(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/QK_K; i++ {
		b := (*[110]byte)(row[110*i : 110*i+110])
		xb := (*[QK_K]float32)(x[QK_K*i : QK_K*i+QK_K])
		hm := (*[32]byte)(b[0:32])
		scales := q3kScales((*[12]byte)(b[96:108]))
		d := halfAt(b[108:110])
		var acc float32
		is := 0
		for n := 0; n < 2; n++ {
			q := (*[32]byte)(b[32+32*n : 64+32*n])
			for j := 0; j < 4; j++ {
				shift := uint(2 * j)
				hbit := uint(4*n + j)
				for h := 0; h < 2; h++ {
					xs := (*[16]float32)(xb[128*n+32*j+16*h : 128*n+32*j+16*h+16])
					qq := (*[16]byte)(q[16*h : 16*h+16])
					hh := (*[16]byte)(hm[16*h : 16*h+16])
					var a0, a1 float32
					for l := 0; l < 16; l += 2 {
						v0 := int(qq[l]>>shift&3) - int(4&^((hh[l]>>hbit&1)<<2))
						v1 := int(qq[l+1]>>shift&3) - int(4&^((hh[l+1]>>hbit&1)<<2))
						a0 += float32(v0) * xs[l]
						a1 += float32(v1) * xs[l+1]
					}
					acc += float32(scales[is&15]) * (a0 + a1)
					is++
				}
			}
		}
		sum += d * acc
	}
	return sum
}

func dotIQ4_XS(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/QK_K; i++ {
		b := (*[136]byte)(row[136*i : 136*i+136])
		xb := (*[QK_K]float32)(x[QK_K*i : QK_K*i+QK_K])
		d := halfAt(b[0:2])
		sh := le16(b[2:4])
		sl := (*[4]byte)(b[4:8])
		var acc float32
		for ib := 0; ib < 8; ib++ {
			ls := int((sl[ib>>1]>>(4*uint(ib&1)))&0xf) | int((sh>>(2*uint(ib)))&3)<<4
			q := (*[16]byte)(b[8+16*ib : 24+16*ib])
			xs := (*[32]float32)(xb[32*ib : 32*ib+32])
			var a0, a1, a2, a3 float32
			for l := 0; l < 16; l += 2 {
				qq := (*[2]byte)(q[l : l+2])
				lo := (*[2]float32)(xs[l : l+2])
				hi := (*[2]float32)(xs[16+l : 18+l])
				a0 += iq4nlF[qq[0]&15] * lo[0]
				a1 += iq4nlF[qq[1]&15] * lo[1]
				a2 += iq4nlF[qq[0]>>4] * hi[0]
				a3 += iq4nlF[qq[1]>>4] * hi[1]
			}
			acc += float32(ls-32) * ((a0 + a1) + (a2 + a3))
		}
		sum += d * acc
	}
	return sum
}

// ---- i-quants (grid based) ----

func dotIQ2_XXS(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/QK_K; i++ {
		b := (*[66]byte)(row[66*i : 66*i+66])
		xb := (*[QK_K]float32)(x[QK_K*i : QK_K*i+QK_K])
		d := halfAt(b[0:2])
		var acc float32
		for ib := 0; ib < 8; ib++ {
			q := (*[8]byte)(b[2+8*ib : 10+8*ib])
			aux1 := le32(q[4:8])
			xs := (*[32]float32)(xb[32*ib : 32*ib+32])
			var s0, s1 float32
			for l := 0; l < 4; l++ {
				g := &iq2xxsGridF[q[l&3]]
				m := &signMask128[(aux1>>(7*uint(l)))&127]
				xx := (*[8]float32)(xs[(8*l)&31 : (8*l)&31+8])
				s0 += (g[0]*flip(xx[0], m[0]) + g[1]*flip(xx[1], m[1])) + (g[2]*flip(xx[2], m[2]) + g[3]*flip(xx[3], m[3]))
				s1 += (g[4]*flip(xx[4], m[4]) + g[5]*flip(xx[5], m[5])) + (g[6]*flip(xx[6], m[6]) + g[7]*flip(xx[7], m[7]))
			}
			acc += (0.5 + float32(aux1>>28)) * (s0 + s1)
		}
		sum += d * 0.25 * acc
	}
	return sum
}

func dotIQ2_XS(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/QK_K; i++ {
		b := (*[74]byte)(row[74*i : 74*i+74])
		xb := (*[QK_K]float32)(x[QK_K*i : QK_K*i+QK_K])
		d := halfAt(b[0:2])
		scales := (*[8]byte)(b[66:74])
		var acc float32
		for ib := 0; ib < 8; ib++ {
			q := (*[8]byte)(b[2+8*ib : 10+8*ib])
			v0, v1 := le16(q[0:2]), le16(q[2:4])
			v2, v3 := le16(q[4:6]), le16(q[6:8])
			xs := (*[32]float32)(xb[32*ib : 32*ib+32])
			s0 := dot8s(&iq2xsGridF[v0&511], &signMask128[v0>>9&127], (*[8]float32)(xs[0:8])) +
				dot8s(&iq2xsGridF[v1&511], &signMask128[v1>>9&127], (*[8]float32)(xs[8:16]))
			s1 := dot8s(&iq2xsGridF[v2&511], &signMask128[v2>>9&127], (*[8]float32)(xs[16:24])) +
				dot8s(&iq2xsGridF[v3&511], &signMask128[v3>>9&127], (*[8]float32)(xs[24:32]))
			sc := scales[ib]
			acc += (0.5+float32(sc&0xf))*s0 + (0.5+float32(sc>>4))*s1
		}
		sum += d * 0.25 * acc
	}
	return sum
}

func dotIQ2_S(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/QK_K; i++ {
		b := (*[82]byte)(row[82*i : 82*i+82])
		xb := (*[QK_K]float32)(x[QK_K*i : QK_K*i+QK_K])
		d := halfAt(b[0:2])
		qh := (*[8]byte)(b[66:74])
		scales := (*[8]byte)(b[74:82])
		var acc float32
		for ib := 0; ib < 8; ib++ {
			q := (*[4]byte)(b[2+4*ib : 6+4*ib])
			sg := (*[4]byte)(b[34+4*ib : 38+4*ib])
			h := uint(qh[ib])
			xs := (*[32]float32)(xb[32*ib : 32*ib+32])
			s0 := dot8s(&iq2sGridF[(uint(q[0])|h<<8&0x300)&1023], &signMask256[sg[0]], (*[8]float32)(xs[0:8])) +
				dot8s(&iq2sGridF[(uint(q[1])|h<<6&0x300)&1023], &signMask256[sg[1]], (*[8]float32)(xs[8:16]))
			s1 := dot8s(&iq2sGridF[(uint(q[2])|h<<4&0x300)&1023], &signMask256[sg[2]], (*[8]float32)(xs[16:24])) +
				dot8s(&iq2sGridF[(uint(q[3])|h<<2&0x300)&1023], &signMask256[sg[3]], (*[8]float32)(xs[24:32]))
			sc := scales[ib]
			acc += (0.5+float32(sc&0xf))*s0 + (0.5+float32(sc>>4))*s1
		}
		sum += d * 0.25 * acc
	}
	return sum
}

func dotIQ3_XXS(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/QK_K; i++ {
		b := (*[98]byte)(row[98*i : 98*i+98])
		xb := (*[QK_K]float32)(x[QK_K*i : QK_K*i+QK_K])
		d := halfAt(b[0:2])
		var acc float32
		for ib := 0; ib < 8; ib++ {
			q := (*[8]byte)(b[2+8*ib : 10+8*ib])
			aux := le32(b[66+4*ib : 70+4*ib])
			xs := (*[32]float32)(xb[32*ib : 32*ib+32])
			s := (dot44s(&iq3xxsGridF[q[0]], &iq3xxsGridF[q[1]], &signMask128[aux&127], (*[8]float32)(xs[0:8])) +
				dot44s(&iq3xxsGridF[q[2]], &iq3xxsGridF[q[3]], &signMask128[(aux>>7)&127], (*[8]float32)(xs[8:16]))) +
				(dot44s(&iq3xxsGridF[q[4]], &iq3xxsGridF[q[5]], &signMask128[(aux>>14)&127], (*[8]float32)(xs[16:24])) +
					dot44s(&iq3xxsGridF[q[6]], &iq3xxsGridF[q[7]], &signMask128[(aux>>21)&127], (*[8]float32)(xs[24:32])))
			acc += (0.5 + float32(aux>>28)) * s
		}
		sum += d * 0.5 * acc
	}
	return sum
}

func dotIQ3_S(row []byte, x []float32) float32 {
	var sum float32
	for i := 0; i < len(x)/QK_K; i++ {
		b := (*[110]byte)(row[110*i : 110*i+110])
		xb := (*[QK_K]float32)(x[QK_K*i : QK_K*i+QK_K])
		d := halfAt(b[0:2])
		qh := (*[8]byte)(b[66:74])
		scales := (*[4]byte)(b[106:110])
		var acc float32
		for ib := 0; ib < 8; ib++ {
			q := (*[8]byte)(b[2+8*ib : 10+8*ib])
			sg := (*[4]byte)(b[74+4*ib : 78+4*ib])
			h := uint(qh[ib])
			xs := (*[32]float32)(xb[32*ib : 32*ib+32])
			var s float32
			for l := 0; l < 4; l++ {
				g1 := &iq3sGridF[(uint(q[2*l&7])|h<<(8-2*uint(l))&256)&511]
				g2 := &iq3sGridF[(uint(q[(2*l+1)&7])|h<<(7-2*uint(l))&256)&511]
				s += dot44s(g1, g2, &signMask256[sg[l&3]], (*[8]float32)(xs[8*l&31:8*l&31+8]))
			}
			sc := scales[ib>>1]
			var ls int
			if ib&1 == 0 {
				ls = int(sc & 0xf)
			} else {
				ls = int(sc >> 4)
			}
			acc += float32(1+2*ls) * s
		}
		sum += d * acc
	}
	return sum
}
