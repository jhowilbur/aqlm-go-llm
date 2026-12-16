package quant

import (
	"fmt"
	"math"
)

// DequantRow dequantizes len(dst) elements of type t from src into dst.
// len(dst) must be a multiple of BlockSize(t) and src must hold at least
// RowBytes(t, len(dst)) bytes. It panics on unsupported types.
func DequantRow(t Type, src []byte, dst []float32) {
	n := len(dst)
	need := RowBytes(t, n)
	if len(src) < need {
		panic(fmt.Sprintf("quant: DequantRow %v: src has %d bytes, need %d", t, len(src), need))
	}
	src = src[:need]
	switch t {
	case F32:
		for i := range dst {
			dst[i] = math.Float32frombits(le32(src[4*i:]))
		}
	case F16:
		for i := range dst {
			dst[i] = FP16ToF32(le16(src[2*i:]))
		}
	case BF16:
		for i := range dst {
			dst[i] = BF16ToF32(le16(src[2*i:]))
		}
	case Q4_0:
		forBlocks(src, dst, 18, 32, dqQ4_0)
	case Q4_1:
		forBlocks(src, dst, 20, 32, dqQ4_1)
	case Q5_0:
		forBlocks(src, dst, 22, 32, dqQ5_0)
	case Q5_1:
		forBlocks(src, dst, 24, 32, dqQ5_1)
	case Q8_0:
		forBlocks(src, dst, 34, 32, dqQ8_0)
	case Q2_K:
		forBlocks(src, dst, 84, QK_K, dqQ2_K)
	case Q3_K:
		forBlocks(src, dst, 110, QK_K, dqQ3_K)
	case Q4_K:
		forBlocks(src, dst, 144, QK_K, dqQ4_K)
	case Q5_K:
		forBlocks(src, dst, 176, QK_K, dqQ5_K)
	case Q6_K:
		forBlocks(src, dst, 210, QK_K, dqQ6_K)
	case IQ2_XXS:
		forBlocks(src, dst, 66, QK_K, dqIQ2_XXS)
	case IQ2_XS:
		forBlocks(src, dst, 74, QK_K, dqIQ2_XS)
	case IQ2_S:
		forBlocks(src, dst, 82, QK_K, dqIQ2_S)
	case IQ3_XXS:
		forBlocks(src, dst, 98, QK_K, dqIQ3_XXS)
	case IQ3_S:
		forBlocks(src, dst, 110, QK_K, dqIQ3_S)
	case IQ4_NL:
		forBlocks(src, dst, 18, 32, dqIQ4_NL)
	case IQ4_XS:
		forBlocks(src, dst, 136, QK_K, dqIQ4_XS)
	default:
		panic(fmt.Sprintf("quant: DequantRow: unsupported type %v", t))
	}
}

func forBlocks(src []byte, dst []float32, bs, qk int, f func(b []byte, y []float32)) {
	for i := 0; i < len(dst)/qk; i++ {
		f(src[i*bs:(i+1)*bs], dst[i*qk:(i+1)*qk])
	}
}

func dqQ4_0(b []byte, y []float32) {
	d := halfAt(b)
	qs := b[2:18]
	for j := 0; j < 16; j++ {
		y[j] = float32(int(qs[j]&0x0F)-8) * d
		y[j+16] = float32(int(qs[j]>>4)-8) * d
	}
}

func dqQ4_1(b []byte, y []float32) {
	d := halfAt(b)
	m := halfAt(b[2:])
	qs := b[4:20]
	for j := 0; j < 16; j++ {
		y[j] = float32(qs[j]&0x0F)*d + m
		y[j+16] = float32(qs[j]>>4)*d + m
	}
}

func dqQ5_0(b []byte, y []float32) {
	d := halfAt(b)
	qh := le32(b[2:6])
	qs := b[6:22]
	for j := 0; j < 16; j++ {
		xh0 := uint8((qh>>uint(j))<<4) & 0x10
		xh1 := uint8(qh>>uint(j+12)) & 0x10
		y[j] = float32(int32(qs[j]&0x0F|xh0)-16) * d
		y[j+16] = float32(int32(qs[j]>>4|xh1)-16) * d
	}
}

func dqQ5_1(b []byte, y []float32) {
	d := halfAt(b)
	m := halfAt(b[2:])
	qh := le32(b[4:8])
	qs := b[8:24]
	for j := 0; j < 16; j++ {
		xh0 := uint8((qh>>uint(j))<<4) & 0x10
		xh1 := uint8(qh>>uint(j+12)) & 0x10
		y[j] = float32(qs[j]&0x0F|xh0)*d + m
		y[j+16] = float32(qs[j]>>4|xh1)*d + m
	}
}

func dqQ8_0(b []byte, y []float32) {
	d := halfAt(b)
	for j := 0; j < 32; j++ {
		y[j] = float32(int8(b[2+j])) * d
	}
}

func dqQ2_K(b []byte, y []float32) {
	scales := b[0:16]
	q := b[16:80]
	d := halfAt(b[80:])
	dmin := halfAt(b[82:])
	is := 0
	o := 0
	for n := 0; n < QK_K; n += 128 {
		shift := uint(0)
		for j := 0; j < 4; j++ {
			sc := scales[is]
			is++
			dl, ml := d*float32(sc&0xF), dmin*float32(sc>>4)
			for l := 0; l < 16; l++ {
				y[o] = dl*float32((q[l]>>shift)&3) - ml
				o++
			}
			sc = scales[is]
			is++
			dl, ml = d*float32(sc&0xF), dmin*float32(sc>>4)
			for l := 0; l < 16; l++ {
				y[o] = dl*float32((q[l+16]>>shift)&3) - ml
				o++
			}
			shift += 2
		}
		q = q[32:]
	}
}

func dqQ3_K(b []byte, y []float32) {
	hm := b[0:32]
	q := b[32:96]
	scales := q3kScales((*[12]byte)(b[96:108]))
	dAll := halfAt(b[108:])
	m := uint8(1)
	is := 0
	o := 0
	for n := 0; n < QK_K; n += 128 {
		shift := uint(0)
		for j := 0; j < 4; j++ {
			for h := 0; h < 2; h++ {
				dl := dAll * float32(scales[is])
				is++
				for l := 16 * h; l < 16*h+16; l++ {
					v := int((q[l] >> shift) & 3)
					if hm[l]&m == 0 {
						v -= 4
					}
					y[o] = dl * float32(v)
					o++
				}
			}
			shift += 2
			m <<= 1
		}
		q = q[32:]
	}
}

func dqQ4_K(b []byte, y []float32) {
	d := halfAt(b)
	dmin := halfAt(b[2:])
	sc12 := (*[12]byte)(b[4:16])
	q := b[16:144]
	o := 0
	for j := 0; j < 4; j++ {
		sc, m := getScaleMinK4(2*j, sc12)
		d1, m1 := d*float32(sc), dmin*float32(m)
		sc, m = getScaleMinK4(2*j+1, sc12)
		d2, m2 := d*float32(sc), dmin*float32(m)
		for l := 0; l < 32; l++ {
			y[o+l] = d1*float32(q[l]&0xF) - m1
			y[o+32+l] = d2*float32(q[l]>>4) - m2
		}
		q = q[32:]
		o += 64
	}
}

func dqQ5_K(b []byte, y []float32) {
	d := halfAt(b)
	dmin := halfAt(b[2:])
	sc12 := (*[12]byte)(b[4:16])
	qh := b[16:48]
	ql := b[48:176]
	u1, u2 := uint8(1), uint8(2)
	o := 0
	for j := 0; j < 4; j++ {
		sc, m := getScaleMinK4(2*j, sc12)
		d1, m1 := d*float32(sc), dmin*float32(m)
		sc, m = getScaleMinK4(2*j+1, sc12)
		d2, m2 := d*float32(sc), dmin*float32(m)
		for l := 0; l < 32; l++ {
			v1 := ql[l] & 0xF
			if qh[l]&u1 != 0 {
				v1 += 16
			}
			v2 := ql[l] >> 4
			if qh[l]&u2 != 0 {
				v2 += 16
			}
			y[o+l] = d1*float32(v1) - m1
			y[o+32+l] = d2*float32(v2) - m2
		}
		ql = ql[32:]
		u1 <<= 2
		u2 <<= 2
		o += 64
	}
}

func dqQ6_K(b []byte, y []float32) {
	ql := b[0:128]
	qh := b[128:192]
	sc := b[192:208]
	d := halfAt(b[208:])
	o := 0
	for n := 0; n < QK_K; n += 128 {
		for l := 0; l < 32; l++ {
			is := l / 16
			q1 := int8((ql[l]&0xF)|((qh[l]>>0)&3)<<4) - 32
			q2 := int8((ql[l+32]&0xF)|((qh[l]>>2)&3)<<4) - 32
			q3 := int8((ql[l]>>4)|((qh[l]>>4)&3)<<4) - 32
			q4 := int8((ql[l+32]>>4)|((qh[l]>>6)&3)<<4) - 32
			y[o+l] = d * float32(int8(sc[is+0])) * float32(q1)
			y[o+l+32] = d * float32(int8(sc[is+2])) * float32(q2)
			y[o+l+64] = d * float32(int8(sc[is+4])) * float32(q3)
			y[o+l+96] = d * float32(int8(sc[is+6])) * float32(q4)
		}
		o += 128
		ql = ql[64:]
		qh = qh[32:]
		sc = sc[8:]
	}
}

func signed(v float32, signs uint8, j int) float32 {
	if signs&kmask_iq2xs[j] != 0 {
		return -v
	}
	return v
}

func dqIQ2_XXS(b []byte, y []float32) {
	d := halfAt(b)
	qs := b[2:66]
	o := 0
	for ib := 0; ib < 8; ib++ {
		aux0 := le32(qs[8*ib:])
		aux1 := le32(qs[8*ib+4:])
		db := d * (0.5 + float32(aux1>>28)) * 0.25
		for l := 0; l < 4; l++ {
			grid := iq2xxs_grid[uint8(aux0>>(8*l))]
			signs := ksigns_iq2xs[(aux1>>(7*l))&127]
			for j := 0; j < 8; j++ {
				y[o+j] = signed(db*float32(uint8(grid>>(8*j))), signs, j)
			}
			o += 8
		}
	}
}

func dqIQ2_XS(b []byte, y []float32) {
	d := halfAt(b)
	qs := b[2:66]
	scales := b[66:74]
	o := 0
	for ib := 0; ib < 8; ib++ {
		db := [2]float32{
			d * (0.5 + float32(scales[ib]&0xf)) * 0.25,
			d * (0.5 + float32(scales[ib]>>4)) * 0.25,
		}
		for l := 0; l < 4; l++ {
			v := le16(qs[2*(4*ib+l):])
			grid := iq2xs_grid[v&511]
			signs := ksigns_iq2xs[v>>9]
			for j := 0; j < 8; j++ {
				y[o+j] = signed(db[l/2]*float32(uint8(grid>>(8*j))), signs, j)
			}
			o += 8
		}
	}
}

func dqIQ2_S(b []byte, y []float32) {
	d := halfAt(b)
	qs := b[2:34]
	signs := b[34:66]
	qh := b[66:74]
	scales := b[74:82]
	o := 0
	for ib := 0; ib < 8; ib++ {
		db := [2]float32{
			d * (0.5 + float32(scales[ib]&0xf)) * 0.25,
			d * (0.5 + float32(scales[ib]>>4)) * 0.25,
		}
		for l := 0; l < 4; l++ {
			dl := db[l/2]
			idx := int(qs[4*ib+l]) | (int(qh[ib])<<(8-2*l))&0x300
			grid := iq2s_grid[idx]
			s := signs[4*ib+l]
			for j := 0; j < 8; j++ {
				y[o+j] = signed(dl*float32(uint8(grid>>(8*j))), s, j)
			}
			o += 8
		}
	}
}

func dqIQ3_XXS(b []byte, y []float32) {
	d := halfAt(b)
	qs := b[2:66]
	ss := b[66:98]
	o := 0
	for ib := 0; ib < 8; ib++ {
		aux := le32(ss[4*ib:])
		db := d * (0.5 + float32(aux>>28)) * 0.5
		for l := 0; l < 4; l++ {
			signs := ksigns_iq2xs[(aux>>(7*l))&127]
			g1 := iq3xxs_grid[qs[8*ib+2*l]]
			g2 := iq3xxs_grid[qs[8*ib+2*l+1]]
			for j := 0; j < 4; j++ {
				y[o+j] = signed(db*float32(uint8(g1>>(8*j))), signs, j)
				y[o+j+4] = signed(db*float32(uint8(g2>>(8*j))), signs, j+4)
			}
			o += 8
		}
	}
}

func dqIQ3_S(b []byte, y []float32) {
	d := halfAt(b)
	qs := b[2:66]
	qh := b[66:74]
	signs := b[74:106]
	scales := b[106:110]
	o := 0
	for ib := 0; ib < 8; ib++ {
		var db float32
		if ib%2 == 0 {
			db = d * float32(1+2*int(scales[ib/2]&0xf))
		} else {
			db = d * float32(1+2*int(scales[ib/2]>>4))
		}
		h := int(qh[ib])
		for l := 0; l < 4; l++ {
			g1 := iq3s_grid[int(qs[8*ib+2*l])|(h<<(8-2*l))&256]
			g2 := iq3s_grid[int(qs[8*ib+2*l+1])|(h<<(7-2*l))&256]
			s := signs[4*ib+l]
			for j := 0; j < 4; j++ {
				y[o+j] = signed(db*float32(uint8(g1>>(8*j))), s, j)
				y[o+j+4] = signed(db*float32(uint8(g2>>(8*j))), s, j+4)
			}
			o += 8
		}
	}
}

func dqIQ4_NL(b []byte, y []float32) {
	d := halfAt(b)
	qs := b[2:18]
	for j := 0; j < 16; j++ {
		y[j] = d * float32(kvalues_iq4nl[qs[j]&0xf])
		y[j+16] = d * float32(kvalues_iq4nl[qs[j]>>4])
	}
}

func dqIQ4_XS(b []byte, y []float32) {
	d := halfAt(b)
	sh := le16(b[2:])
	sl := b[4:8]
	qs := b[8:136]
	for ib := 0; ib < 8; ib++ {
		ls := int((sl[ib/2]>>(4*(ib%2)))&0xf) | int((sh>>(2*ib))&3)<<4
		dl := d * float32(ls-32)
		q := qs[16*ib : 16*ib+16]
		for j := 0; j < 16; j++ {
			y[32*ib+j] = dl * float32(kvalues_iq4nl[q[j]&0xf])
			y[32*ib+j+16] = dl * float32(kvalues_iq4nl[q[j]>>4])
		}
	}
}
