package cuda

import (
	"fmt"
	"strings"
)

// Batched matrix-vector kernels for the i-quant formats the routed experts use, reading the
// GGUF blocks unchanged (no re-quantization, so the 2-bit experts stay 2-bit in VRAM).
//
// Kernel parameters (all kernels share them):
//
//	w      u64  base of the expert tensor (all experts, GGUF layout)
//	x      u64  input vectors, f32
//	y      u64  outputs, f32: y[slot*rows + row]
//	tab    u64  grid table (u64 per grid entry; iq3xxs: u32)
//	sgn    u64  ksigns table (128 bytes)
//	rows   u32  rows per expert
//	cols   u32  columns (multiple of 256)
//	estr   u64  bytes per expert
//	xstr   u32  floats between the input vectors of consecutive slots (0: shared input)
//	ids0   u32  expert ids of slots 0-3, one byte each
//	ids1   u32  expert ids of slots 4-7
//
// Grid: x = ceil(rows/8) blocks of 256 threads (one warp per row), y = slot (0-7).

// IQType names the GGUF i-quant formats with GPU kernels.
type IQType int

const (
	IQ2XXS IQType = iota
	IQ2XS
	IQ2S
	IQ3XXS
	Q80 // GGUF Q8_0 (the MTP block's experts); same parameters, tab and sgn unused
)

// IQKernelName returns the PTX entry name for t.
func IQKernelName(t IQType) string {
	return [...]string{"mv_iq2xxs", "mv_iq2xs", "mv_iq2s", "mv_iq3xxs", "mv_q8_0"}[t]
}

// IQKernelNameQ8 returns the PTX entry name of t's integer kernel, which reads its inputs quantized
// by quant_q8x (int8 with one float scale per 32, as llama.cpp does) and multiplies with dp4a. Its
// x parameter is the quantized buffer and xstr counts bytes between the slots' vectors (0: shared).
func IQKernelNameQ8(t IQType) string { return IQKernelName(t) + "_q8x" }

// IQKernelNameQ8H returns the name of t's integer kernel that gives each row half a warp, for
// rows of at most 512 weights (16 sub-blocks: a whole warp would leave half its lanes idle). Its
// grid x is ceil(rows/16).
func IQKernelNameQ8H(t IQType) string { return IQKernelNameQ8(t) + "_h" }

// Q8xBytes is the size of one vector of n floats quantized by quant_q8x: n int8, then n/32 scales.
func Q8xBytes(n int) int { return n + n/8 }

// IQBlockBytes is the size of one 256-weight block of t.
func IQBlockBytes(t IQType) int { return [...]int{66, 74, 82, 98, 34}[t] }

// IQKernelsPTX holds all i-quant kernels plus the small helper kernels in one module.
var IQKernelsPTX = genIQModule()

func genIQModule() string {
	var b strings.Builder
	b.WriteString(".version 8.0\n.target sm_80\n.address_size 64\n\n")
	for t := IQ2XXS; t <= IQ3XXS; t++ {
		b.WriteString(genIQKernel(t, false, false))
		b.WriteString(genIQKernel(t, true, false))
		b.WriteString(genIQKernel(t, true, true))
	}
	b.WriteString(genQ80Kernel())
	b.WriteString(quantQ8xPTX)
	b.WriteString(siluMulPTX)
	b.WriteString(wsumPTX)
	return b.String()
}

type ptxw struct{ b strings.Builder }

func (p *ptxw) w(format string, a ...any) { fmt.Fprintf(&p.b, "  "+format+"\n", a...) }
func (p *ptxw) label(l string)            { fmt.Fprintf(&p.b, "%s:\n", l) }

// group emits the dot product of 8 grid values (lo, hi: 4 bytes each, unsigned) with signs
// from the low 8 bits of sgn and 8 floats at [xp+xoff], accumulating into acc.
func group(p *ptxw, lo, hi, sgn string, xoff int, acc string) {
	p.w("ld.global.nc.v4.f32 {xa, xb, xc, xd}, [xp+%d];", xoff)
	p.w("ld.global.nc.v4.f32 {xe, xf, xg, xh}, [xp+%d];", xoff+16)
	xs := []string{"xa", "xb", "xc", "xd", "xe", "xf", "xg", "xh"}
	for j := 0; j < 8; j++ {
		src := lo
		if j >= 4 {
			src = hi
		}
		p.w("bfe.u32 t0, %s, %d, 8;", src, 8*(j&3))
		p.w("cvt.rn.f32.u32 gf, t0;")
		// sign: move bit j of sgn to bit 31 and xor it into the float
		p.w("shl.b32 t1, %s, %d;", sgn, 31-j)
		p.w("and.b32 t1, t1, 0x80000000;")
		p.w("mov.b32 t2, gf;")
		p.w("xor.b32 t2, t2, t1;")
		p.w("mov.b32 gf, t2;")
		p.w("fma.rn.f32 %s, gf, %s, %s;", acc, xs[j], acc)
	}
}

// groupI emits the integer dot product of 8 grid values (lo, hi: 4 unsigned bytes each) with
// signs from the low 8 bits of sgn and 8 int8 inputs (qa, qb), accumulating into the s32 iacc.
// A negative weight's byte g becomes (g ^ 0xff) + 1 = -g; the grid values are at least 4, so no
// byte carries into the next.
func groupI(p *ptxw, lo, hi, sgn, qa, qb, iacc string) {
	for h, src := range []string{lo, hi} {
		q := qa
		if h == 1 {
			q = qb
		}
		p.w("bfe.u32 t0, %s, %d, 4;", sgn, 4*h)
		p.w("mul.lo.u32 t0, t0, 0x204081;") // bit i of the nibble to bit 8i (no overlap, no carry)
		p.w("and.b32 t0, t0, 0x01010101;")
		p.w("mul.lo.u32 t1, t0, 255;") // 0xff in each negative byte
		p.w("xor.b32 t1, t1, %s;", src)
		p.w("add.u32 t1, t1, t0;")
		p.w("dp4a.s32.s32 %s, t1, %s, %s;", iacc, q, iacc)
	}
}

// ldu16 loads an unaligned-safe u16 at [addr+off] into dst (blocks are only 2-byte aligned).
func ldu16(p *ptxw, dst, addr string, off int) {
	p.w("ld.global.nc.u16 %s, [%s+%d];", dst, addr, off)
}

func genIQKernel(t IQType, q8, half bool) string {
	p := &ptxw{}
	name := IQKernelName(t)
	if q8 {
		name = IQKernelNameQ8(t)
	}
	lanes := 32 // per row
	if half {
		name = IQKernelNameQ8H(t)
		lanes = 16
	}
	// grp emits group l (0-3) of a sub-block's 8-weight groups into the float accumulator acc, or
	// with q8 into its integer twin "i"+acc
	grp := func(lo, hi, sgn string, l int, acc string) {
		if q8 {
			groupI(p, lo, hi, sgn, fmt.Sprintf("q%d", 2*l), fmt.Sprintf("q%d", 2*l+1), "i"+acc)
		} else {
			group(p, lo, hi, sgn, 32*l, acc)
		}
	}
	bb := IQBlockBytes(t)
	fmt.Fprintf(&p.b, ".visible .entry %s(.param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u64 p_tab, .param .u64 p_sgn,"+
		" .param .u32 p_rows, .param .u32 p_cols, .param .u64 p_estr, .param .u32 p_xstr, .param .u32 p_ids0, .param .u32 p_ids1)\n{\n", name)
	p.w(".reg .pred pp, pq;")
	p.w(".reg .b32 rows, cols, xstr, ids, slot, eid, tid, warp, lane, row, nsb, sb, blk, ib, t0, t1, t2, sgn, lo, hi, a0, a1, a2, a3, aux, sc, qh, g0, g1;")
	p.w(".reg .b16 h;")
	p.w(".reg .b64 w, x, y, tab, sgnt, estr, rowp, bp, xp, xbase, d0, d1, d2;")
	p.w(".reg .f32 acc, sacc, gacc, gf, d, s, xa, xb, xc, xd, xe, xf, xg, xh, o, dx;")
	p.w(".reg .b32 q0, q1, q2, q3, q4, q5, q6, q7;")
	p.w(".reg .s32 isacc, igacc;")
	p.w("ld.param.u64 w, [p_w];")
	p.w("ld.param.u64 x, [p_x];")
	p.w("ld.param.u64 y, [p_y];")
	p.w("ld.param.u64 tab, [p_tab];")
	p.w("ld.param.u64 sgnt, [p_sgn];")
	p.w("ld.param.u32 rows, [p_rows];")
	p.w("ld.param.u32 cols, [p_cols];")
	p.w("ld.param.u64 estr, [p_estr];")
	p.w("ld.param.u32 xstr, [p_xstr];")
	// expert id of this slot
	p.w("mov.u32 slot, %%ctaid.y;")
	p.w("setp.lt.u32 pp, slot, 4;")
	p.w("ld.param.u32 t0, [p_ids0];")
	p.w("ld.param.u32 t1, [p_ids1];")
	p.w("selp.b32 ids, t0, t1, pp;")
	p.w("and.b32 t2, slot, 3;")
	p.w("shl.b32 t2, t2, 3;")
	p.w("bfe.u32 eid, ids, t2, 8;")
	// row handled by this warp
	p.w("mov.u32 tid, %%tid.x;")
	p.w("shr.u32 warp, tid, 5;")
	p.w("and.b32 lane, tid, 31;")
	p.w("mov.u32 t0, %%ctaid.x;")
	if half {
		// lanes 0-15 take row 2*warp, lanes 16-31 row 2*warp+1; a row past the end still runs
		// the reduction's shuffles (every lane must) but reads nothing and stores nothing
		p.w("shl.b32 t0, t0, 4;")
		p.w("shl.b32 t1, warp, 1;")
		p.w("add.u32 t0, t0, t1;")
		p.w("shr.u32 t1, lane, 4;")
		p.w("add.u32 row, t0, t1;")
		p.w("and.b32 lane, lane, 15;")
		p.w("setp.ge.u32 pp, row, rows;")
		p.w("selp.b32 row, 0, row, pp;")
	} else {
		p.w("shl.b32 t0, t0, 3;")
		p.w("add.u32 row, t0, warp;")
		p.w("setp.ge.u32 pp, row, rows;")
		p.w("@pp bra DONE;")
	}
	// row pointer = w + eid*estr + row*rowBytes
	p.w("cvt.u64.u32 d0, eid;")
	p.w("mul.lo.u64 d0, d0, estr;")
	p.w("add.s64 rowp, w, d0;")
	p.w("shr.u32 t0, cols, 8;") // blocks per row
	p.w("mul.lo.u32 t0, t0, %d;", bb)
	p.w("mul.wide.u32 d1, row, t0;")
	p.w("add.s64 rowp, rowp, d1;")
	// input base = x + slot*xstr*4 (floats), or x + slot*xstr (bytes, quantized inputs)
	p.w("mul.lo.u32 t0, slot, xstr;")
	if q8 {
		p.w("cvt.u64.u32 d1, t0;")
	} else {
		p.w("mul.wide.u32 d1, t0, 4;")
	}
	p.w("add.s64 xbase, x, d1;")
	p.w("shr.u32 nsb, cols, 5;")
	p.w("mov.f32 acc, 0f00000000;")
	p.w("mov.u32 sb, lane;")
	if half {
		p.w("selp.b32 sb, nsb, sb, pp;") // a row past the end skips the loop
	}
	p.label("LOOP")
	p.w("setp.ge.u32 pq, sb, nsb;")
	p.w("@pq bra REDUCE;")
	p.w("shr.u32 blk, sb, 3;")
	p.w("and.b32 ib, sb, 7;")
	p.w("mul.wide.u32 d1, blk, %d;", bb)
	p.w("add.s64 bp, rowp, d1;")
	if q8 {
		// the sub-block's 32 int8 inputs, and their scale at xbase + cols + 4*sb
		p.w("mul.wide.u32 d1, sb, 32;")
		p.w("add.s64 xp, xbase, d1;")
		p.w("ld.global.nc.v4.u32 {q0, q1, q2, q3}, [xp];")
		p.w("ld.global.nc.v4.u32 {q4, q5, q6, q7}, [xp+16];")
		p.w("shl.b32 t0, sb, 2;")
		p.w("add.u32 t0, t0, cols;")
		p.w("cvt.u64.u32 d1, t0;")
		p.w("add.s64 d1, xbase, d1;")
		p.w("ld.global.nc.f32 dx, [d1];")
		p.w("mov.s32 isacc, 0;")
	} else {
		p.w("mul.wide.u32 d1, sb, 128;") // 32 floats per sub-block
		p.w("add.s64 xp, xbase, d1;")
	}
	p.w("ld.global.nc.u16 h, [bp];")
	p.w("cvt.f32.f16 d, h;")
	if q8 {
		p.w("mul.f32 d, d, dx;")
	}
	p.w("mov.f32 sacc, 0f00000000;")

	switch t {
	case IQ2XXS:
		// qs at bp + 2 + 8*ib: 4 grid indices (bytes), then aux (u32)
		p.w("mul.wide.u32 d1, ib, 8;")
		p.w("add.s64 d2, bp, d1;")
		ldu16(p, "a0", "d2", 2)
		ldu16(p, "a1", "d2", 4)
		ldu16(p, "a2", "d2", 6)
		ldu16(p, "a3", "d2", 8)
		p.w("shl.b32 a3, a3, 16;")
		p.w("or.b32 aux, a2, a3;")
		for l := 0; l < 4; l++ {
			src := "a0"
			if l >= 2 {
				src = "a1"
			}
			p.w("bfe.u32 t0, %s, %d, 8;", src, 8*(l&1))
			p.w("mul.wide.u32 d1, t0, 8;")
			p.w("add.s64 d1, tab, d1;")
			p.w("ld.global.nc.v2.u32 {lo, hi}, [d1];")
			p.w("bfe.u32 t0, aux, %d, 7;", 7*l)
			p.w("cvt.u64.u32 d1, t0;")
			p.w("add.s64 d1, sgnt, d1;")
			p.w("ld.global.nc.u8 sgn, [d1];")
			grp("lo", "hi", "sgn", l, "sacc")
		}
		if q8 {
			p.w("cvt.rn.f32.s32 sacc, isacc;")
		}
		p.w("shr.u32 t0, aux, 28;")
		p.w("shl.b32 t0, t0, 1;")
		p.w("add.u32 t0, t0, 1;")
		p.w("cvt.rn.f32.u32 s, t0;")
		p.w("mul.f32 s, s, 0f3E000000;") // 0.125
		p.w("mul.f32 s, s, d;")
		p.w("fma.rn.f32 acc, sacc, s, acc;")
	case IQ2XS, IQ2S:
		p.w("mov.f32 gacc, 0f00000000;")
		p.w("mov.s32 igacc, 0;")
		if t == IQ2XS {
			p.w("mul.wide.u32 d1, ib, 8;")
			p.w("add.s64 d2, bp, d1;")
			p.w("cvt.u64.u32 d1, ib;")
			p.w("add.s64 d1, bp, d1;")
			p.w("ld.global.nc.u8 sc, [d1+66];")
		} else {
			p.w("mul.wide.u32 d1, ib, 4;")
			p.w("add.s64 d2, bp, d1;")
			p.w("cvt.u64.u32 d1, ib;")
			p.w("add.s64 d1, bp, d1;")
			p.w("ld.global.nc.u8 qh, [d1+66];")
			p.w("ld.global.nc.u8 sc, [d1+74];")
		}
		for l := 0; l < 4; l++ {
			if t == IQ2XS {
				ldu16(p, "a0", "d2", 2+2*l)
				p.w("and.b32 t0, a0, 511;")
				p.w("mul.wide.u32 d1, t0, 8;")
				p.w("add.s64 d1, tab, d1;")
				p.w("ld.global.nc.v2.u32 {lo, hi}, [d1];")
				p.w("shr.u32 t0, a0, 9;")
				p.w("cvt.u64.u32 d1, t0;")
				p.w("add.s64 d1, sgnt, d1;")
				p.w("ld.global.nc.u8 sgn, [d1];")
			} else {
				p.w("ld.global.nc.u8 a0, [d2+%d];", 2+l)
				p.w("shl.b32 t0, qh, %d;", 8-2*l)
				p.w("and.b32 t0, t0, 0x300;")
				p.w("or.b32 t0, t0, a0;")
				p.w("mul.wide.u32 d1, t0, 8;")
				p.w("add.s64 d1, tab, d1;")
				p.w("ld.global.nc.v2.u32 {lo, hi}, [d1];")
				p.w("ld.global.nc.u8 sgn, [d2+%d];", 34+l)
			}
			grp("lo", "hi", "sgn", l, "gacc")
			if l == 1 || l == 3 {
				if q8 {
					p.w("cvt.rn.f32.s32 gacc, igacc;")
					p.w("mov.s32 igacc, 0;")
				}
				if l == 1 {
					p.w("and.b32 t0, sc, 15;")
				} else {
					p.w("shr.u32 t0, sc, 4;")
				}
				p.w("shl.b32 t0, t0, 1;")
				p.w("add.u32 t0, t0, 1;")
				p.w("cvt.rn.f32.u32 s, t0;")
				p.w("fma.rn.f32 sacc, gacc, s, sacc;")
				p.w("mov.f32 gacc, 0f00000000;")
			}
		}
		p.w("mul.f32 s, d, 0f3E000000;")
		p.w("fma.rn.f32 acc, sacc, s, acc;")
	case IQ3XXS:
		// qs bytes at bp + 2 + 8*ib, aux u32 at bp + 66 + 4*ib
		p.w("mul.wide.u32 d1, ib, 8;")
		p.w("add.s64 d2, bp, d1;")
		p.w("mul.wide.u32 d1, ib, 4;")
		p.w("add.s64 d1, bp, d1;")
		ldu16(p, "a2", "d1", 66)
		ldu16(p, "a3", "d1", 68)
		p.w("shl.b32 a3, a3, 16;")
		p.w("or.b32 aux, a2, a3;")
		for l := 0; l < 4; l++ {
			p.w("ld.global.nc.u8 g0, [d2+%d];", 2+2*l)
			p.w("ld.global.nc.u8 g1, [d2+%d];", 3+2*l)
			p.w("mul.wide.u32 d1, g0, 4;")
			p.w("add.s64 d1, tab, d1;")
			p.w("ld.global.nc.u32 lo, [d1];")
			p.w("mul.wide.u32 d1, g1, 4;")
			p.w("add.s64 d1, tab, d1;")
			p.w("ld.global.nc.u32 hi, [d1];")
			p.w("bfe.u32 t0, aux, %d, 7;", 7*l)
			p.w("cvt.u64.u32 d1, t0;")
			p.w("add.s64 d1, sgnt, d1;")
			p.w("ld.global.nc.u8 sgn, [d1];")
			grp("lo", "hi", "sgn", l, "sacc")
		}
		if q8 {
			p.w("cvt.rn.f32.s32 sacc, isacc;")
		}
		p.w("shr.u32 t0, aux, 28;")
		p.w("shl.b32 t0, t0, 1;")
		p.w("add.u32 t0, t0, 1;")
		p.w("cvt.rn.f32.u32 s, t0;")
		p.w("mul.f32 s, s, 0f3E800000;") // 0.25
		p.w("mul.f32 s, s, d;")
		p.w("fma.rn.f32 acc, sacc, s, acc;")
	}

	p.w("add.u32 sb, sb, %d;", lanes)
	p.w("bra LOOP;")
	p.label("REDUCE")
	for off := lanes / 2; off >= 1; off /= 2 {
		p.w("shfl.sync.bfly.b32 o, acc, %d, 31, 0xffffffff;", off)
		p.w("add.f32 acc, acc, o;")
	}
	if half {
		p.w("@pp bra DONE;")
	}
	p.w("setp.ne.u32 pp, lane, 0;")
	p.w("@pp bra DONE;")
	p.w("mad.lo.u32 t0, slot, rows, row;")
	p.w("mul.wide.u32 d1, t0, 4;")
	p.w("add.s64 d1, y, d1;")
	p.w("st.global.f32 [d1], acc;")
	p.label("DONE")
	p.w("ret;")
	p.b.WriteString("}\n\n")
	return p.b.String()
}

// genQ80Kernel is mv_q8_0: the i-quant kernels' interface over GGUF Q8_0 blocks (an f16 scale and
// 32 int8 weights, 34 bytes, so only 2-byte aligned). One lane per block.
func genQ80Kernel() string {
	p := &ptxw{}
	p.b.WriteString(".visible .entry mv_q8_0(.param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u64 p_tab, .param .u64 p_sgn," +
		" .param .u32 p_rows, .param .u32 p_cols, .param .u64 p_estr, .param .u32 p_xstr, .param .u32 p_ids0, .param .u32 p_ids1)\n{\n")
	p.w(".reg .pred pp, pq;")
	p.w(".reg .b32 rows, cols, xstr, ids, slot, eid, tid, warp, lane, row, nsb, sb, t0, t1, t2, q0, q1;")
	p.w(".reg .b16 h;")
	p.w(".reg .b64 w, x, y, estr, rowp, bp, xp, xbase, d0, d1;")
	p.w(".reg .f32 acc, sacc, d, wf, xa, xb, xc, xd, o;")
	p.w("ld.param.u64 w, [p_w];")
	p.w("ld.param.u64 x, [p_x];")
	p.w("ld.param.u64 y, [p_y];")
	p.w("ld.param.u32 rows, [p_rows];")
	p.w("ld.param.u32 cols, [p_cols];")
	p.w("ld.param.u64 estr, [p_estr];")
	p.w("ld.param.u32 xstr, [p_xstr];")
	p.w("mov.u32 slot, %%ctaid.y;")
	p.w("setp.lt.u32 pp, slot, 4;")
	p.w("ld.param.u32 t0, [p_ids0];")
	p.w("ld.param.u32 t1, [p_ids1];")
	p.w("selp.b32 ids, t0, t1, pp;")
	p.w("and.b32 t2, slot, 3;")
	p.w("shl.b32 t2, t2, 3;")
	p.w("bfe.u32 eid, ids, t2, 8;")
	p.w("mov.u32 tid, %%tid.x;")
	p.w("shr.u32 warp, tid, 5;")
	p.w("and.b32 lane, tid, 31;")
	p.w("mov.u32 t0, %%ctaid.x;")
	p.w("shl.b32 t0, t0, 3;")
	p.w("add.u32 row, t0, warp;")
	p.w("setp.ge.u32 pp, row, rows;")
	p.w("@pp bra DONE;")
	p.w("cvt.u64.u32 d0, eid;")
	p.w("mul.lo.u64 d0, d0, estr;")
	p.w("add.s64 rowp, w, d0;")
	p.w("shr.u32 nsb, cols, 5;")
	p.w("mul.lo.u32 t0, nsb, 34;")
	p.w("mul.wide.u32 d1, row, t0;")
	p.w("add.s64 rowp, rowp, d1;")
	p.w("mul.lo.u32 t0, slot, xstr;")
	p.w("mul.wide.u32 d1, t0, 4;")
	p.w("add.s64 xbase, x, d1;")
	p.w("mov.f32 acc, 0f00000000;")
	p.w("mov.u32 sb, lane;")
	p.label("LOOP")
	p.w("setp.ge.u32 pq, sb, nsb;")
	p.w("@pq bra REDUCE;")
	p.w("mul.wide.u32 d1, sb, 34;")
	p.w("add.s64 bp, rowp, d1;")
	p.w("mul.wide.u32 d1, sb, 128;")
	p.w("add.s64 xp, xbase, d1;")
	p.w("ld.global.nc.u16 h, [bp];")
	p.w("cvt.f32.f16 d, h;")
	p.w("mov.f32 sacc, 0f00000000;")
	for q := 0; q < 8; q++ { // 4 weights (two u16 loads) and 4 inputs at a time
		p.w("ld.global.nc.u16 q0, [bp+%d];", 2+4*q)
		p.w("ld.global.nc.u16 q1, [bp+%d];", 4+4*q)
		p.w("ld.global.nc.v4.f32 {xa, xb, xc, xd}, [xp+%d];", 16*q)
		for k, xr := range []string{"xa", "xb", "xc", "xd"} {
			src := "q0"
			if k >= 2 {
				src = "q1"
			}
			p.w("bfe.s32 t0, %s, %d, 8;", src, 8*(k&1))
			p.w("cvt.rn.f32.s32 wf, t0;")
			p.w("fma.rn.f32 sacc, wf, %s, sacc;", xr)
		}
	}
	p.w("fma.rn.f32 acc, sacc, d, acc;")
	p.w("add.u32 sb, sb, 32;")
	p.w("bra LOOP;")
	p.label("REDUCE")
	for _, off := range []int{16, 8, 4, 2, 1} {
		p.w("shfl.sync.bfly.b32 o, acc, %d, 31, 0xffffffff;", off)
		p.w("add.f32 acc, acc, o;")
	}
	p.w("setp.ne.u32 pp, lane, 0;")
	p.w("@pp bra DONE;")
	p.w("mad.lo.u32 t0, slot, rows, row;")
	p.w("mul.wide.u32 d1, t0, 4;")
	p.w("add.s64 d1, y, d1;")
	p.w("st.global.f32 [d1], acc;")
	p.label("DONE")
	p.w("ret;")
	p.b.WriteString("}\n\n")
	return p.b.String()
}

// silu_mul(g u64, u u64, n u32): g[i] = silu(g[i]) * u[i]. One thread per element.
const siluMulPTX = `.visible .entry silu_mul(.param .u64 p_g, .param .u64 p_u, .param .u32 p_n)
{
  .reg .pred p;
  .reg .b32 i, n, t;
  .reg .b64 g, u, a, b;
  .reg .f32 x, v, e, one;
  ld.param.u64 g, [p_g];
  ld.param.u64 u, [p_u];
  ld.param.u32 n, [p_n];
  mov.u32 i, %ctaid.x;
  mov.u32 t, %ntid.x;
  mov.u32 n, %tid.x;
  mad.lo.u32 i, i, t, n;
  ld.param.u32 n, [p_n];
  setp.ge.u32 p, i, n;
  @p bra END;
  mul.wide.u32 a, i, 4;
  add.s64 b, u, a;
  add.s64 a, g, a;
  ld.global.f32 x, [a];
  ld.global.f32 v, [b];
  // silu(x) = x / (1 + exp(-x)); exp(-x) = 2^(-x*log2(e))
  mul.f32 e, x, 0fBFB8AA3B;
  ex2.approx.f32 e, e;
  mov.f32 one, 0f3F800000;
  add.f32 e, e, one;
  div.rn.f32 e, x, e;
  mul.f32 e, e, v;
  st.global.f32 [a], e;
END:
  ret;
}

`

// wsum8(y u64, out u64, rows u32, w0..w7 f32): out[r] += sum_s w_s * y[s*rows + r] for the
// slots with nonzero weight. One thread per row.
var wsumPTX = `.visible .entry wsum8(.param .u64 p_y, .param .u64 p_out, .param .u32 p_rows,
  .param .f32 p_w0, .param .f32 p_w1, .param .f32 p_w2, .param .f32 p_w3,
  .param .f32 p_w4, .param .f32 p_w5, .param .f32 p_w6, .param .f32 p_w7)
{
  .reg .pred p;
  .reg .b32 r, rows, t;
  .reg .b64 y, out, a, step;
  .reg .f32 acc, v, wt;
  ld.param.u64 y, [p_y];
  ld.param.u64 out, [p_out];
  ld.param.u32 rows, [p_rows];
  mov.u32 r, %ctaid.x;
  mov.u32 t, %ntid.x;
  mul.lo.u32 r, r, t;
  mov.u32 t, %tid.x;
  add.u32 r, r, t;
  setp.ge.u32 p, r, rows;
  @p bra END;
  mul.wide.u32 a, r, 4;
  add.s64 out, out, a;
  add.s64 a, y, a;
  mul.wide.u32 step, rows, 4;
  ld.global.f32 acc, [out];
` + wsumBody() + `  st.global.f32 [out], acc;
END:
  ret;
}

`

func wsumBody() string {
	var b strings.Builder
	for s := 0; s < 8; s++ {
		fmt.Fprintf(&b, "  ld.param.f32 wt, [p_w%d];\n  ld.global.f32 v, [a];\n  fma.rn.f32 acc, wt, v, acc;\n  add.s64 a, a, step;\n", s)
	}
	return b.String()
}

// quant_q8x(x u64, out u64, n u32, nvec u32, xstr u32) quantizes nvec vectors of n floats (vector v
// at x + 4*v*xstr) to int8 with one scale per 32 (d = max|x|/127, q = round(x/d)), like llama.cpp's
// q8_1. Vector v goes to out + v*Q8xBytes(n): n int8, then n/32 f32 scales. One warp per 32 floats,
// 8 warps per block.
const quantQ8xPTX = `.visible .entry quant_q8x(.param .u64 p_x, .param .u64 p_out, .param .u32 p_n, .param .u32 p_nvec, .param .u32 p_xstr)
{
  .reg .pred p, pz;
  .reg .b32 n, nvec, xstr, nb, gw, v, j, lane, t0, q;
  .reg .b64 x, out, a, o;
  .reg .f32 f, m, mo, dd, r;
  ld.param.u64 x, [p_x];
  ld.param.u64 out, [p_out];
  ld.param.u32 n, [p_n];
  ld.param.u32 nvec, [p_nvec];
  ld.param.u32 xstr, [p_xstr];
  mov.u32 t0, %ctaid.x;
  shl.b32 t0, t0, 3;
  mov.u32 gw, %tid.x;
  shr.u32 gw, gw, 5;
  add.u32 gw, gw, t0;
  mov.u32 lane, %tid.x;
  and.b32 lane, lane, 31;
  shr.u32 nb, n, 5;
  div.u32 v, gw, nb;
  setp.ge.u32 p, v, nvec;
  @p bra DONE;
  rem.u32 j, gw, nb;
  mad.lo.u32 t0, v, xstr, lane;
  shl.b32 q, j, 5;
  add.u32 t0, t0, q;
  mul.wide.u32 a, t0, 4;
  add.s64 a, x, a;
  ld.global.f32 f, [a];
  abs.f32 m, f;
  shfl.sync.bfly.b32 mo, m, 16, 31, 0xffffffff;
  max.f32 m, m, mo;
  shfl.sync.bfly.b32 mo, m, 8, 31, 0xffffffff;
  max.f32 m, m, mo;
  shfl.sync.bfly.b32 mo, m, 4, 31, 0xffffffff;
  max.f32 m, m, mo;
  shfl.sync.bfly.b32 mo, m, 2, 31, 0xffffffff;
  max.f32 m, m, mo;
  shfl.sync.bfly.b32 mo, m, 1, 31, 0xffffffff;
  max.f32 m, m, mo;
  div.rn.f32 dd, m, 0f42FE0000;
  setp.eq.f32 pz, m, 0f00000000;
  div.rn.f32 r, f, dd;
  cvt.rni.s32.f32 q, r;
  @pz mov.u32 q, 0;
  shr.u32 t0, n, 3;
  add.u32 t0, t0, n;
  mul.wide.u32 o, v, t0;
  add.s64 o, out, o;
  shl.b32 t0, j, 5;
  add.u32 t0, t0, lane;
  cvt.u64.u32 a, t0;
  add.s64 a, o, a;
  st.global.u8 [a], q;
  setp.ne.u32 p, lane, 0;
  @p bra DONE;
  shl.b32 t0, j, 2;
  add.u32 t0, t0, n;
  cvt.u64.u32 a, t0;
  add.s64 a, o, a;
  st.global.f32 [a], dd;
DONE:
  ret;
}
`
