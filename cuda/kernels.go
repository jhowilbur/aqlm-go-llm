package cuda

import (
	"fmt"
	"strings"
)

// Q8 is the device weight format used by MatVecQ8: each row holds cols int8 weights,
// and a separate float32 scale per block of 32 weights (scale index = row*cols/32 + col/32).
const Q8Block = 32

// MatVecQ8PTX is a matrix-vector product y = W·x for Q8 weights. One warp computes one row,
// eight rows per 256-thread block. Each lane reads 16 weights (one 16-byte load) per step, so a
// warp reads 512 contiguous bytes; the partial sums are reduced with warp shuffles.
//
// Parameters: q (int8 weights), s (f32 scales), x (f32 input), y (f32 output), rows, cols.
// cols must be a multiple of 32 and the buffers 16-byte aligned.
var MatVecQ8PTX = genMatVecQ8()

// matvec_q8_act, in the same module, is matvec_q8 followed by hc_act(y, rows, ns, sc) in one kernel
// (extra parameters ns u32, sc f32), with the same bits.

func genMatVecQ8() string {
	var b strings.Builder
	w := func(format string, a ...any) { fmt.Fprintf(&b, format+"\n", a...) }
	w(".version 8.0")
	w(".target sm_80")
	w(".address_size 64")
	for _, act := range []bool{false, true} {
		w("")
		if act {
			w(".visible .entry matvec_q8_act(.param .u64 p_q, .param .u64 p_s, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_ns, .param .f32 p_sc)")
		} else {
			w(".visible .entry matvec_q8(.param .u64 p_q, .param .u64 p_s, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols)")
		}
		w("{")
		w("  .reg .pred %%p<4>;")
		w("  .reg .b32 %%r<64>;")
		w("  .reg .b64 %%rd<24>;")
		w("  .reg .f32 %%f<64>;")
		w("  ld.param.u64 %%rd1, [p_q];")
		w("  ld.param.u64 %%rd2, [p_s];")
		w("  ld.param.u64 %%rd3, [p_x];")
		w("  ld.param.u64 %%rd4, [p_y];")
		w("  ld.param.u32 %%r1, [p_rows];")
		w("  ld.param.u32 %%r2, [p_cols];")
		w("  mov.u32 %%r3, %%ctaid.x;")
		w("  mov.u32 %%r4, %%tid.x;")
		w("  shr.u32 %%r5, %%r4, 5;")  // warp index in block
		w("  and.b32 %%r6, %%r4, 31;") // lane
		w("  shl.b32 %%r7, %%r3, 3;")
		w("  add.u32 %%r8, %%r7, %%r5;") // row
		w("  setp.ge.u32 %%p1, %%r8, %%r1;")
		w("  @%%p1 bra DONE;")
		w("  shr.u32 %%r9, %%r2, 4;")  // 16-byte chunks per row
		w("  shr.u32 %%r10, %%r2, 5;") // scale blocks per row
		w("  mul.wide.u32 %%rd5, %%r8, %%r2;")
		w("  add.s64 %%rd5, %%rd1, %%rd5;") // q row
		w("  mul.wide.u32 %%rd6, %%r8, %%r10;")
		w("  shl.b64 %%rd6, %%rd6, 2;")
		w("  add.s64 %%rd6, %%rd2, %%rd6;") // scale row
		w("  mov.f32 %%f1, 0f00000000;")
		w("  mov.u32 %%r11, %%r6;") // chunk = lane
		w("LOOP:")
		w("  setp.ge.u32 %%p2, %%r11, %%r9;")
		w("  @%%p2 bra REDUCE;")
		w("  mul.wide.u32 %%rd7, %%r11, 16;")
		w("  add.s64 %%rd8, %%rd5, %%rd7;")
		w("  ld.global.nc.v4.u32 {%%r12, %%r13, %%r14, %%r15}, [%%rd8];")
		w("  mul.wide.u32 %%rd9, %%r11, 64;")
		w("  add.s64 %%rd10, %%rd3, %%rd9;") // x + chunk*16 floats
		w("  mov.f32 %%f2, 0f00000000;")
		for word := 0; word < 4; word++ {
			w("  ld.global.nc.v4.f32 {%%f3, %%f4, %%f5, %%f6}, [%%rd10+%d];", word*16)
			for k := 0; k < 4; k++ {
				w("  bfe.s32 %%r%d, %%r%d, %d, 8;", 20+k, 12+word, 8*k)
				w("  cvt.rn.f32.s32 %%f%d, %%r%d;", 10+k, 20+k)
				w("  fma.rn.f32 %%f2, %%f%d, %%f%d, %%f2;", 10+k, 3+k)
			}
		}
		w("  shr.u32 %%r16, %%r11, 1;") // scale block = chunk/2
		w("  mul.wide.u32 %%rd11, %%r16, 4;")
		w("  add.s64 %%rd12, %%rd6, %%rd11;")
		w("  ld.global.nc.f32 %%f7, [%%rd12];")
		w("  fma.rn.f32 %%f1, %%f7, %%f2, %%f1;")
		w("  add.u32 %%r11, %%r11, 32;")
		w("  bra LOOP;")
		w("REDUCE:")
		for _, off := range []int{16, 8, 4, 2, 1} {
			w("  shfl.sync.bfly.b32 %%f8, %%f1, %d, 31, 0xffffffff;", off)
			w("  add.f32 %%f1, %%f1, %%f8;")
		}
		w("  setp.ne.u32 %%p3, %%r6, 0;")
		w("  @%%p3 bra DONE;")
		w("  mul.wide.u32 %%rd13, %%r8, 4;")
		w("  add.s64 %%rd14, %%rd4, %%rd13;")
		if act {
			// hc_act's instructions, so the result equals matvec_q8 followed by hc_act bit for bit
			w("  ld.param.f32 %%f20, [p_sc];")
			w("  mul.f32 %%f1, %%f1, %%f20;")
			w("  ld.param.u32 %%r30, [p_ns];")
			w("  setp.ge.u32 %%p3, %%r8, %%r30;")
			w("  @%%p3 bra STORE;")
			w("  mul.f32 %%f21, %%f1, 0fBFB8AA3B;")
			w("  ex2.approx.f32 %%f21, %%f21;")
			w("  mov.f32 %%f22, 0f3F800000;")
			w("  add.f32 %%f21, %%f21, %%f22;")
			w("  div.rn.f32 %%f1, %%f1, %%f21;")
			w("STORE:")
		}
		w("  st.global.f32 [%%rd14], %%f1;")
		w("DONE:")
		w("  ret;")
		w("}")
	}
	return b.String()
}

// QuantizeQ8 converts one row of float32 weights to int8 with one scale per 32 weights
// (round to nearest, symmetric: scale = max|w|/127).
func QuantizeQ8(row []float32, q []int8, scales []float32) {
	for blk := 0; blk*Q8Block < len(row); blk++ {
		xs := row[blk*Q8Block : (blk+1)*Q8Block]
		var amax float32
		for _, v := range xs {
			if v < 0 {
				v = -v
			}
			if v > amax {
				amax = v
			}
		}
		d := amax / 127
		scales[blk] = d
		inv := float32(0)
		if d != 0 {
			inv = 1 / d
		}
		for i, v := range xs {
			f := v * inv
			if f >= 0 {
				f += 0.5
			} else {
				f -= 0.5
			}
			q[blk*Q8Block+i] = int8(f)
		}
	}
}

// MatVecF32PTX is y = W·x for row-major float32 weights (one warp per row, 8 rows per
// 256-thread block, cols a multiple of 4). Parameters: w, x, y (u64), rows, cols (u32).
const MatVecF32PTX = `.version 8.0
.target sm_80
.address_size 64

.visible .entry matvec_f32(.param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols)
{
  .reg .pred p, q;
  .reg .b32 rows, cols, tid, warp, lane, row, c4, i, t;
  .reg .b64 w, x, y, rp, a, b;
  .reg .f32 acc, w0, w1, w2, w3, x0, x1, x2, x3, o;
  ld.param.u64 w, [p_w];
  ld.param.u64 x, [p_x];
  ld.param.u64 y, [p_y];
  ld.param.u32 rows, [p_rows];
  ld.param.u32 cols, [p_cols];
  mov.u32 tid, %tid.x;
  shr.u32 warp, tid, 5;
  and.b32 lane, tid, 31;
  mov.u32 t, %ctaid.x;
  shl.b32 t, t, 3;
  add.u32 row, t, warp;
  setp.ge.u32 p, row, rows;
  @p bra DONE;
  mul.wide.u32 a, row, cols;
  shl.b64 a, a, 2;
  add.s64 rp, w, a;
  shr.u32 c4, cols, 2;
  mov.f32 acc, 0f00000000;
  mov.u32 i, lane;
LOOP:
  setp.ge.u32 q, i, c4;
  @q bra RED;
  mul.wide.u32 a, i, 16;
  add.s64 b, rp, a;
  ld.global.nc.v4.f32 {w0, w1, w2, w3}, [b];
  add.s64 b, x, a;
  ld.global.nc.v4.f32 {x0, x1, x2, x3}, [b];
  fma.rn.f32 acc, w0, x0, acc;
  fma.rn.f32 acc, w1, x1, acc;
  fma.rn.f32 acc, w2, x2, acc;
  fma.rn.f32 acc, w3, x3, acc;
  add.u32 i, i, 32;
  bra LOOP;
RED:
  shfl.sync.bfly.b32 o, acc, 16, 31, 0xffffffff;
  add.f32 acc, acc, o;
  shfl.sync.bfly.b32 o, acc, 8, 31, 0xffffffff;
  add.f32 acc, acc, o;
  shfl.sync.bfly.b32 o, acc, 4, 31, 0xffffffff;
  add.f32 acc, acc, o;
  shfl.sync.bfly.b32 o, acc, 2, 31, 0xffffffff;
  add.f32 acc, acc, o;
  shfl.sync.bfly.b32 o, acc, 1, 31, 0xffffffff;
  add.f32 acc, acc, o;
  setp.ne.u32 p, lane, 0;
  @p bra DONE;
  mul.wide.u32 a, row, 4;
  add.s64 a, y, a;
  st.global.f32 [a], acc;
DONE:
  ret;
}
`

// MatVecQ8Q8PTX is y = W·x with both W and x in int8 with one f32 scale per 32 values, using
// dp4a (4 int8 products per instruction). One warp per row, 8 rows per 256-thread block; each
// lane handles 32 weights (two 16-byte loads) per step.
//
// Parameters: q (int8 W), s (f32 W scales), xq (int8 x), xs (f32 x scales), y (f32), rows, cols.
// cols must be a multiple of 32; buffers 16-byte aligned.
var MatVecQ8Q8PTX = genMatVecQ8Q8()

func genMatVecQ8Q8() string {
	var b strings.Builder
	w := func(format string, a ...any) { fmt.Fprintf(&b, "  "+format+"\n", a...) }
	b.WriteString(".version 8.0\n.target sm_80\n.address_size 64\n\n")
	b.WriteString(".visible .entry matvec_q8q8(.param .u64 p_q, .param .u64 p_s, .param .u64 p_xq, .param .u64 p_xs, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols)\n{\n")
	w(".reg .pred p, q;")
	w(".reg .b32 rows, cols, tid, warp, lane, row, nb, blk, t, isum, w0, w1, w2, w3, w4, w5, w6, w7, x0, x1, x2, x3, x4, x5, x6, x7;")
	w(".reg .b64 qp, sp, xq, xs, y, a, b2, rq, rs;")
	w(".reg .f32 acc, fs, ws, xsc, o;")
	w("ld.param.u64 qp, [p_q];")
	w("ld.param.u64 sp, [p_s];")
	w("ld.param.u64 xq, [p_xq];")
	w("ld.param.u64 xs, [p_xs];")
	w("ld.param.u64 y, [p_y];")
	w("ld.param.u32 rows, [p_rows];")
	w("ld.param.u32 cols, [p_cols];")
	w("mov.u32 tid, %%tid.x;")
	w("shr.u32 warp, tid, 5;")
	w("and.b32 lane, tid, 31;")
	w("mov.u32 t, %%ctaid.x;")
	w("shl.b32 t, t, 3;")
	w("add.u32 row, t, warp;")
	w("setp.ge.u32 p, row, rows;")
	w("@p bra DONE;")
	w("shr.u32 nb, cols, 5;")
	w("mul.wide.u32 a, row, cols;")
	w("add.s64 rq, qp, a;")
	w("mul.wide.u32 a, row, nb;")
	w("shl.b64 a, a, 2;")
	w("add.s64 rs, sp, a;")
	w("mov.f32 acc, 0f00000000;")
	w("mov.u32 blk, lane;")
	b.WriteString("LOOP:\n")
	w("setp.ge.u32 q, blk, nb;")
	w("@q bra RED;")
	w("mul.wide.u32 a, blk, 32;")
	w("add.s64 b2, rq, a;")
	w("ld.global.nc.v4.u32 {w0, w1, w2, w3}, [b2];")
	w("ld.global.nc.v4.u32 {w4, w5, w6, w7}, [b2+16];")
	w("add.s64 b2, xq, a;")
	w("ld.global.nc.v4.u32 {x0, x1, x2, x3}, [b2];")
	w("ld.global.nc.v4.u32 {x4, x5, x6, x7}, [b2+16];")
	w("mov.u32 isum, 0;")
	for i := 0; i < 8; i++ {
		w("dp4a.s32.s32 isum, w%d, x%d, isum;", i, i)
	}
	w("mul.wide.u32 a, blk, 4;")
	w("add.s64 b2, rs, a;")
	w("ld.global.nc.f32 ws, [b2];")
	w("add.s64 b2, xs, a;")
	w("ld.global.nc.f32 xsc, [b2];")
	w("mul.f32 ws, ws, xsc;")
	w("cvt.rn.f32.s32 fs, isum;")
	w("fma.rn.f32 acc, fs, ws, acc;")
	w("add.u32 blk, blk, 32;")
	w("bra LOOP;")
	b.WriteString("RED:\n")
	for _, off := range []int{16, 8, 4, 2, 1} {
		w("shfl.sync.bfly.b32 o, acc, %d, 31, 0xffffffff;", off)
		w("add.f32 acc, acc, o;")
	}
	w("setp.ne.u32 p, lane, 0;")
	w("@p bra DONE;")
	w("mul.wide.u32 a, row, 4;")
	w("add.s64 a, y, a;")
	w("st.global.f32 [a], acc;")
	b.WriteString("DONE:\n  ret;\n}\n")
	return b.String()
}

// MatVecQ8BatchPTX holds matvec_q8_b2, matvec_q8_b3 and matvec_q8_b4: y_t = W·x_t for 2, 3 or 4
// inputs, reading W once. Each token's sums are formed in exactly the order matvec_q8 uses, so
// the results equal matvec_q8's bit for bit.
//
// Parameters: q, s, x, y (u64), rows, cols, xstr, ystr (u32): token t reads x[t*xstr:] and writes
// y[t*ystr:] (strides in floats, multiples of 4).
var MatVecQ8BatchPTX = genMatVecQ8Batch()

// MaxMatVecBatch is the largest b with a matvec_q8_bN kernel.
const MaxMatVecBatch = 16

// MatVecQ8BatchName is the entry point of the kernel for b tokens (2 to MaxMatVecBatch).
func MatVecQ8BatchName(b int) string { return fmt.Sprintf("matvec_q8_b%d", b) }

func genMatVecQ8Batch() string {
	var b strings.Builder
	w := func(format string, a ...any) { fmt.Fprintf(&b, format+"\n", a...) }
	w(".version 8.0")
	w(".target sm_80")
	w(".address_size 64")
	for nb := 2; nb <= MaxMatVecBatch; nb++ {
		w("")
		w(".visible .entry %s(.param .u64 p_q, .param .u64 p_s, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_xstr, .param .u32 p_ystr)", MatVecQ8BatchName(nb))
		w("{")
		w("  .reg .pred %%p<4>;")
		w("  .reg .b32 %%r<64>;")
		w("  .reg .b64 %%rd<32>;")
		w("  .reg .f32 %%f<64>;")
		w("  .reg .f32 %%acc<%d>;", nb)
		w("  .reg .f32 %%part<%d>;", nb)
		w("  .reg .b64 %%xt<%d>;", nb)
		w("  ld.param.u64 %%rd1, [p_q];")
		w("  ld.param.u64 %%rd2, [p_s];")
		w("  ld.param.u64 %%rd3, [p_x];")
		w("  ld.param.u64 %%rd4, [p_y];")
		w("  ld.param.u32 %%r1, [p_rows];")
		w("  ld.param.u32 %%r2, [p_cols];")
		w("  ld.param.u32 %%r40, [p_xstr];")
		w("  ld.param.u32 %%r41, [p_ystr];")
		w("  mov.u32 %%r3, %%ctaid.x;")
		w("  mov.u32 %%r4, %%tid.x;")
		w("  shr.u32 %%r5, %%r4, 5;")
		w("  and.b32 %%r6, %%r4, 31;")
		w("  shl.b32 %%r7, %%r3, 3;")
		w("  add.u32 %%r8, %%r7, %%r5;") // row
		w("  setp.ge.u32 %%p1, %%r8, %%r1;")
		w("  @%%p1 bra DONE;")
		w("  shr.u32 %%r9, %%r2, 4;")
		w("  shr.u32 %%r10, %%r2, 5;")
		w("  mul.wide.u32 %%rd5, %%r8, %%r2;")
		w("  add.s64 %%rd5, %%rd1, %%rd5;")
		w("  mul.wide.u32 %%rd6, %%r8, %%r10;")
		w("  shl.b64 %%rd6, %%rd6, 2;")
		w("  add.s64 %%rd6, %%rd2, %%rd6;")
		w("  mul.wide.u32 %%rd20, %%r40, 4;") // x stride in bytes
		w("  mov.b64 %%xt0, %%rd3;")
		for t := 1; t < nb; t++ {
			w("  add.s64 %%xt%d, %%xt%d, %%rd20;", t, t-1)
		}
		for t := 0; t < nb; t++ {
			w("  mov.f32 %%acc%d, 0f00000000;", t)
		}
		w("  mov.u32 %%r11, %%r6;")
		w("LOOP:")
		w("  setp.ge.u32 %%p2, %%r11, %%r9;")
		w("  @%%p2 bra REDUCE;")
		w("  mul.wide.u32 %%rd7, %%r11, 16;")
		w("  add.s64 %%rd8, %%rd5, %%rd7;")
		w("  ld.global.nc.v4.u32 {%%r12, %%r13, %%r14, %%r15}, [%%rd8];")
		// the 16 weights as floats, once for all tokens
		for word := 0; word < 4; word++ {
			for k := 0; k < 4; k++ {
				w("  bfe.s32 %%r%d, %%r%d, %d, 8;", 20+4*word+k, 12+word, 8*k)
				w("  cvt.rn.f32.s32 %%f%d, %%r%d;", 10+4*word+k, 20+4*word+k)
			}
		}
		w("  shr.u32 %%r16, %%r11, 1;")
		w("  mul.wide.u32 %%rd11, %%r16, 4;")
		w("  add.s64 %%rd12, %%rd6, %%rd11;")
		w("  ld.global.nc.f32 %%f7, [%%rd12];")
		w("  mul.wide.u32 %%rd9, %%r11, 64;")
		for t := 0; t < nb; t++ {
			w("  add.s64 %%rd10, %%xt%d, %%rd9;", t)
			w("  mov.f32 %%part%d, 0f00000000;", t)
			for word := 0; word < 4; word++ {
				w("  ld.global.nc.v4.f32 {%%f3, %%f4, %%f5, %%f6}, [%%rd10+%d];", word*16)
				for k := 0; k < 4; k++ {
					w("  fma.rn.f32 %%part%d, %%f%d, %%f%d, %%part%d;", t, 10+4*word+k, 3+k, t)
				}
			}
			w("  fma.rn.f32 %%acc%d, %%f7, %%part%d, %%acc%d;", t, t, t)
		}
		w("  add.u32 %%r11, %%r11, 32;")
		w("  bra LOOP;")
		w("REDUCE:")
		for t := 0; t < nb; t++ {
			for _, off := range []int{16, 8, 4, 2, 1} {
				w("  shfl.sync.bfly.b32 %%f8, %%acc%d, %d, 31, 0xffffffff;", t, off)
				w("  add.f32 %%acc%d, %%acc%d, %%f8;", t, t)
			}
		}
		w("  setp.ne.u32 %%p3, %%r6, 0;")
		w("  @%%p3 bra DONE;")
		w("  mul.wide.u32 %%rd13, %%r8, 4;")
		w("  add.s64 %%rd14, %%rd4, %%rd13;")
		w("  mul.wide.u32 %%rd21, %%r41, 4;")
		for t := 0; t < nb; t++ {
			w("  st.global.f32 [%%rd14], %%acc%d;", t)
			if t < nb-1 {
				w("  add.s64 %%rd14, %%rd14, %%rd21;")
			}
		}
		w("DONE:")
		w("  ret;")
		w("}")
	}
	return b.String()
}
