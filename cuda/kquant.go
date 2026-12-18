package cuda

import (
	"fmt"
	"strings"
)

// KQuantPTX holds matrix-vector kernels that read the weights in their GGUF k-quant format
// (no re-quantization to int8, so fewer bytes per weight):
//
// matvec_q4k_bN(w, x, y u64, rows, cols, xstr, ystr u32), N = 1..MaxMatVecBatch: y_t = W·x_t for
// N tokens (token t reads x[t*xstr:], writes y[t*ystr:]; strides in floats). One warp per row,
// eight rows per 256-thread block; each lane handles 8 weights of every 256-weight block. The
// weights are decoded once for all N tokens, and every token's sum is formed in the same order
// whatever N, so batched results equal single-token ones bit for bit. cols must be a multiple of
// 256, x 16-byte aligned.
var KQuantPTX = genKQuant()

// MatVecQ4KName is the Q4_K kernel's entry point for nb tokens (1..MaxMatVecBatch).
func MatVecQ4KName(nb int) string { return fmt.Sprintf("matvec_q4k_b%d", nb) }

func genKQuant() string {
	var b strings.Builder
	b.WriteString(".version 8.0\n.target sm_80\n.address_size 64\n")
	for nb := 1; nb <= MaxMatVecBatch; nb++ {
		genQ4K(&b, nb)
	}
	return b.String()
}

func genQ4K(b *strings.Builder, nb int) {
	w := func(format string, a ...any) { fmt.Fprintf(b, format+"\n", a...) }
	w("")
	w(".visible .entry %s(.param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_xstr, .param .u32 p_ystr)", MatVecQ4KName(nb))
	w("{")
	w("  .reg .pred p, lo;")
	w("  .reg .b16 h0, h1;")
	w("  .reg .b32 rows, cols, tid, wid, lane, row, nsb, sb, pr, li, qo, xo, j, jj, rb, hd, w0, w1, w2, ta, tb, sc1, mn1, sc2, mn2, xstr, ystr, u;")
	w("  .reg .b32 q<4>;")
	w("  .reg .b64 wp, xp, yp, rp, a, qa, xb, xs, ys, off;")
	w("  .reg .f32 d, dmin, d1, m1, d2, m2, x0, x1, x2, x3, sq, sx, f;")
	w("  .reg .f32 ql<16>, qh<16>;")
	w("  .reg .f32 acc<%d>;", nb)
	w("  ld.param.u64 wp, [p_w];")
	w("  ld.param.u64 xp, [p_x];")
	w("  ld.param.u64 yp, [p_y];")
	w("  ld.param.u32 rows, [p_rows];")
	w("  ld.param.u32 cols, [p_cols];")
	w("  ld.param.u32 xstr, [p_xstr];")
	w("  ld.param.u32 ystr, [p_ystr];")
	w("  mov.u32 tid, %%tid.x;")
	w("  shr.u32 wid, tid, 5;")
	w("  and.b32 lane, tid, 31;")
	w("  mov.u32 row, %%ctaid.x;")
	w("  shl.b32 row, row, 3;")
	w("  add.u32 row, row, wid;")
	w("  setp.ge.u32 p, row, rows;")
	w("  @p bra DONE;")
	w("  shr.u32 nsb, cols, 8;")
	w("  mul.lo.u32 rb, nsb, 144;")
	w("  mul.wide.u32 rp, row, rb;")
	w("  add.s64 rp, wp, rp;")
	// eight lanes per 256-weight block, four blocks per step; lane li of a block reads quant bytes
	// 16*li..16*li+15: weights 64*pr + 16*(li&1) + k (low nibbles, sub-block 2*pr) and 32 further
	// (high nibbles, sub-block 2*pr+1), pr = li/2
	w("  and.b32 li, lane, 7;")
	w("  shr.u32 pr, li, 1;")
	w("  shl.b32 qo, li, 4;")
	w("  add.u32 qo, qo, 16;")
	w("  shl.b32 xo, pr, 6;")
	w("  and.b32 u, li, 1;")
	w("  shl.b32 u, u, 4;")
	w("  add.u32 xo, xo, u;")
	w("  mul.wide.u32 xs, xstr, 4;")
	w("  mul.wide.u32 ys, ystr, 4;")
	for t := 0; t < nb; t++ {
		w("  mov.f32 acc%d, 0f00000000;", t)
	}
	w("  shr.u32 sb, lane, 3;")
	w("LOOP:")
	w("  setp.ge.u32 p, sb, nsb;")
	w("  @p bra REDUCE;")
	w("  mul.wide.u32 a, sb, 144;")
	w("  add.s64 a, rp, a;")
	w("  cvt.u64.u32 qa, qo;")
	w("  add.s64 qa, a, qa;")
	w("  ld.global.nc.v4.u32 {q0, q1, q2, q3}, [qa];")
	w("  ld.global.nc.u32 hd, [a];")
	w("  ld.global.nc.u32 w0, [a+4];")
	w("  ld.global.nc.u32 w1, [a+8];")
	w("  ld.global.nc.u32 w2, [a+12];")
	w("  mov.b32 {h0, h1}, hd;")
	w("  cvt.f32.f16 d, h0;")
	w("  cvt.f32.f16 dmin, h1;")
	// the 6-bit scale and min of sub-blocks 2*pr and 2*pr+1 (getScaleMinK4)
	for k, regs := range [2][2]string{{"sc1", "mn1"}, {"sc2", "mn2"}} {
		sc, mn := regs[0], regs[1]
		w("  shl.b32 j, pr, 1;")
		if k == 1 {
			w("  add.u32 j, j, 1;")
		}
		w("  setp.lt.u32 lo, j, 4;")
		w("  and.b32 jj, j, 3;")
		w("  shl.b32 jj, jj, 3;")
		w("  bfe.u32 %s, w0, jj, 6;", sc)
		w("  bfe.u32 %s, w1, jj, 6;", mn)
		w("  @lo bra SC%d_%d;", k, nb)
		w("  bfe.u32 %s, w2, jj, 4;", sc)
		w("  add.u32 u, jj, 6;")
		w("  bfe.u32 ta, w0, u, 2;")
		w("  shl.b32 ta, ta, 4;")
		w("  or.b32 %s, %s, ta;", sc, sc)
		w("  add.u32 u, jj, 4;")
		w("  bfe.u32 %s, w2, u, 4;", mn)
		w("  add.u32 u, jj, 6;")
		w("  bfe.u32 tb, w1, u, 2;")
		w("  shl.b32 tb, tb, 4;")
		w("  or.b32 %s, %s, tb;", mn, mn)
		w("SC%d_%d:", k, nb)
	}
	w("  cvt.rn.f32.u32 f, sc1;")
	w("  mul.rn.f32 d1, d, f;")
	w("  cvt.rn.f32.u32 f, mn1;")
	w("  mul.rn.f32 m1, dmin, f;")
	w("  neg.f32 m1, m1;")
	w("  cvt.rn.f32.u32 f, sc2;")
	w("  mul.rn.f32 d2, d, f;")
	w("  cvt.rn.f32.u32 f, mn2;")
	w("  mul.rn.f32 m2, dmin, f;")
	w("  neg.f32 m2, m2;")
	for k := 0; k < 16; k++ {
		w("  bfe.u32 u, q%d, %d, 4;", k/4, 8*(k%4))
		w("  cvt.rn.f32.u32 ql%d, u;", k)
		w("  bfe.u32 u, q%d, %d, 4;", k/4, 8*(k%4)+4)
		w("  cvt.rn.f32.u32 qh%d, u;", k)
	}
	w("  shl.b32 u, sb, 8;")
	w("  add.u32 u, u, xo;")
	w("  mul.wide.u32 off, u, 4;")
	w("  add.s64 xb, xp, off;")
	for t := 0; t < nb; t++ {
		if t > 0 {
			w("  add.s64 xb, xb, xs;")
		}
		for half, pre := range []string{"ql", "qh"} {
			for v := 0; v < 4; v++ {
				w("  ld.global.nc.v4.f32 {x0, x1, x2, x3}, [xb+%d];", 128*half+16*v)
				for k := 0; k < 4; k++ {
					i := 4*v + k
					switch {
					case i == 0:
						w("  mul.rn.f32 sq, %s0, x0;", pre)
						w("  mov.f32 sx, x0;")
					default:
						w("  fma.rn.f32 sq, %s%d, x%d, sq;", pre, i, k)
						w("  add.rn.f32 sx, sx, x%d;", k)
					}
				}
			}
			dk, mk := "d1", "m1"
			if half == 1 {
				dk, mk = "d2", "m2"
			}
			w("  fma.rn.f32 acc%d, %s, sq, acc%d;", t, dk, t)
			w("  fma.rn.f32 acc%d, %s, sx, acc%d;", t, mk, t)
		}
	}
	w("  add.u32 sb, sb, 4;")
	w("  bra LOOP;")
	w("REDUCE:")
	for t := 0; t < nb; t++ {
		for _, o := range []int{16, 8, 4, 2, 1} {
			w("  shfl.sync.bfly.b32 f, acc%d, %d, 31, 0xffffffff;", t, o)
			w("  add.rn.f32 acc%d, acc%d, f;", t, t)
		}
	}
	w("  setp.ne.u32 p, lane, 0;")
	w("  @p bra DONE;")
	w("  mul.wide.u32 a, row, 4;")
	w("  add.s64 a, yp, a;")
	for t := 0; t < nb; t++ {
		if t > 0 {
			w("  add.s64 a, a, ys;")
		}
		w("  st.global.f32 [a], acc%d;", t)
	}
	w("DONE:")
	w("  ret;")
	w("}")
}
