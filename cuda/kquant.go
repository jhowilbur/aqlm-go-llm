package cuda

import (
	"encoding/binary"
	"fmt"
	"strings"
)

// KQuantPTX holds matrix-vector kernels that read the weights in their GGUF k-quant format
// (no re-quantization to int8, so fewer bytes per weight):
//
// matvec_<kind>_bN(w, x, y u64, rows, cols, xstr, ystr u32), kind q4k, q5k or q6k, N =
// 1..MaxMatVecBatch: y_t = W·x_t for N tokens (token t reads x[t*xstr:], writes y[t*ystr:];
// strides in floats). One warp per row, eight rows per 256-thread block; eight lanes share each
// 256-weight block, four blocks per step. The weights are decoded once for all N tokens, and every
// token's sum is formed in the same order whatever N, so batched results equal single-token ones
// bit for bit. cols must be a multiple of 256, x 16-byte aligned. Q4_K and Q5_K read the GGUF
// blocks as they are; Q6_K blocks (210 bytes, not 16-byte aligned) are repacked by RepackQ6K.
var KQuantPTX = genKQuant()

// K-quant kinds with a native kernel.
const (
	KQ4 = iota
	KQ5
	KQ6
	NumKQ
)

var kqNames = [NumKQ]string{"q4k", "q5k", "q6k"}

// MatVecKName is kind's kernel entry point for nb tokens (1..MaxMatVecBatch).
func MatVecKName(kind, nb int) string { return fmt.Sprintf("matvec_%s_b%d", kqNames[kind], nb) }

// MatVecQ4KName is the Q4_K kernel's entry point for nb tokens.
func MatVecQ4KName(nb int) string { return MatVecKName(KQ4, nb) }

// RepackQ6K lays rows x cols of GGUF Q6_K blocks out for matvec_q6k: the 208 bytes of ql, qh and
// scales of every block in order (16-byte aligned), then every block's f16 d. Same total size.
func RepackQ6K(src []byte, rows, cols int) []byte {
	nblk := rows * cols / 256
	out := make([]byte, nblk*210)
	for i := 0; i < nblk; i++ {
		copy(out[i*208:(i+1)*208], src[i*210:i*210+208])
		binary.LittleEndian.PutUint16(out[nblk*208+2*i:], binary.LittleEndian.Uint16(src[i*210+208:]))
	}
	return out
}

func genKQuant() string {
	var b strings.Builder
	b.WriteString(".version 8.0\n.target sm_80\n.address_size 64\n")
	for nb := 1; nb <= MaxMatVecBatch; nb++ {
		genQ45K(&b, nb, false)
		genQ45K(&b, nb, true)
		genQ6K(&b, nb)
	}
	return b.String()
}

type kqw struct{ b *strings.Builder }

func (p kqw) w(format string, a ...any) { fmt.Fprintf(p.b, format+"\n", a...) }

// prologue declares the shared registers and computes row, the row's first block (rp), the
// strides and zeroed accumulators; it branches to DONE for rows past the end.
func (p kqw) prologue(name string, nb, blockBytes int) {
	w := p.w
	w("")
	w(".visible .entry %s(.param .u64 p_w, .param .u64 p_x, .param .u64 p_y, .param .u32 p_rows, .param .u32 p_cols, .param .u32 p_xstr, .param .u32 p_ystr)", name)
	w("{")
	w("  .reg .pred p, lo;")
	w("  .reg .b16 h0, h1;")
	w("  .reg .b32 rows, cols, tid, wid, lane, row, nsb, sb, li, j, jj, rb, u, v, xstr, ystr;")
	w("  .reg .b64 wp, xp, yp, rp, a, qa, xb, xs, ys, off;")
	w("  .reg .f32 x0, x1, x2, x3, sq, sx, f, t;")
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
	w("  mul.lo.u32 rb, nsb, %d;", blockBytes)
	w("  mul.wide.u32 rp, row, rb;")
	w("  add.s64 rp, wp, rp;")
	w("  and.b32 li, lane, 7;")
	w("  mul.wide.u32 xs, xstr, 4;")
	w("  mul.wide.u32 ys, ystr, 4;")
	for t := 0; t < nb; t++ {
		w("  mov.f32 acc%d, 0f00000000;", t)
	}
	w("  shr.u32 sb, lane, 3;")
}

// dot accumulates, for every token, Σ val[i]·x[i] and Σ x[i] over the floats at xb + offs[g]
// (cnt consecutive floats per group), then acc += scale[g]·sq + shift[g]·sx (shift empty: acc +=
// scale[g]·(sq + bias·sx)). xb points at token 0's x for the current block.
func (p kqw) dot(nb int, vals [][]string, offs []int, scale, shift []string, bias string) {
	w := p.w
	for t := 0; t < nb; t++ {
		if t > 0 {
			w("  add.s64 xb, xb, xs;")
		}
		for g := range vals {
			for v := 0; v < len(vals[g])/4; v++ {
				w("  ld.global.nc.v4.f32 {x0, x1, x2, x3}, [xb+%d];", offs[g]+16*v)
				for k := 0; k < 4; k++ {
					i := 4*v + k
					if i == 0 {
						w("  mul.rn.f32 sq, %s, x0;", vals[g][0])
						w("  mov.f32 sx, x0;")
					} else {
						w("  fma.rn.f32 sq, %s, x%d, sq;", vals[g][i], k)
						w("  add.rn.f32 sx, sx, x%d;", k)
					}
				}
			}
			if shift != nil {
				w("  fma.rn.f32 acc%d, %s, sq, acc%d;", t, scale[g], t)
				w("  fma.rn.f32 acc%d, %s, sx, acc%d;", t, shift[g], t)
			} else {
				w("  fma.rn.f32 t, %s, sx, sq;", bias)
				w("  fma.rn.f32 acc%d, %s, t, acc%d;", t, scale[g], t)
			}
		}
	}
}

// epilogue reduces each accumulator over the warp and stores it.
func (p kqw) epilogue(nb int) {
	w := p.w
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

// unpackBytes converts the 4 bytes of word into f32 registers dst[0..3].
func (p kqw) unpackBytes(word string, dst []string) {
	for k := 0; k < 4; k++ {
		p.w("  bfe.u32 u, %s, %d, 8;", word, 8*k)
		p.w("  cvt.rn.f32.u32 %s, u;", dst[k])
	}
}

func regs(prefix string, n int) []string {
	r := make([]string, n)
	for i := range r {
		r[i] = fmt.Sprintf("%s%d", prefix, i)
	}
	return r
}

// genQ45K writes the Q4_K (five false) or Q5_K kernel. Lane li of a block reads quant bytes
// 16*li..16*li+15 of the block's 128: weights 64*pr + 16*(li&1) + k (low nibbles, sub-block 2*pr)
// and the 32 after them (high nibbles, sub-block 2*pr+1), pr = li/2. Q5_K adds bit 2*pr (low) or
// 2*pr+1 (high) of qh[16*(li&1) + k] as 16.
func genQ45K(b *strings.Builder, nb int, five bool) {
	p := kqw{b}
	w := p.w
	kind, bs, qsOff := KQ4, 144, 16
	if five {
		kind, bs, qsOff = KQ5, 176, 48
	}
	p.prologue(MatVecKName(kind, nb), nb, bs)
	w("  .reg .b32 pr, qo, xo, w0, w1, w2, ta, tb, sc1, mn1, sc2, mn2, hd, sh, lw, hw;")
	w("  .reg .b32 q<4>, hq<4>;")
	w("  .reg .f32 d, dmin, d1, m1, d2, m2;")
	w("  .reg .f32 ql<16>, qh<16>;")
	w("  shr.u32 pr, li, 1;")
	w("  shl.b32 qo, li, 4;")
	w("  add.u32 qo, qo, %d;", qsOff)
	w("  shl.b32 xo, pr, 6;")
	w("  and.b32 u, li, 1;")
	w("  shl.b32 u, u, 4;")
	w("  add.u32 xo, xo, u;")
	if five {
		w("  add.u32 hd, u, 16;") // this lane's qh bytes
		w("  shl.b32 sh, pr, 1;")
	}
	w("LOOP:")
	w("  setp.ge.u32 p, sb, nsb;")
	w("  @p bra REDUCE;")
	w("  mul.wide.u32 a, sb, %d;", bs)
	w("  add.s64 a, rp, a;")
	w("  cvt.u64.u32 qa, qo;")
	w("  add.s64 qa, a, qa;")
	w("  ld.global.nc.v4.u32 {q0, q1, q2, q3}, [qa];")
	if five {
		w("  cvt.u64.u32 qa, hd;")
		w("  add.s64 qa, a, qa;")
		w("  ld.global.nc.v4.u32 {hq0, hq1, hq2, hq3}, [qa];")
	}
	w("  ld.global.nc.u32 v, [a];")
	w("  ld.global.nc.u32 w0, [a+4];")
	w("  ld.global.nc.u32 w1, [a+8];")
	w("  ld.global.nc.u32 w2, [a+12];")
	w("  mov.b32 {h0, h1}, v;")
	w("  cvt.f32.f16 d, h0;")
	w("  cvt.f32.f16 dmin, h1;")
	// the 6-bit scale and min of sub-blocks 2*pr and 2*pr+1 (getScaleMinK4)
	for k, rg := range [2][2]string{{"sc1", "mn1"}, {"sc2", "mn2"}} {
		sc, mn := rg[0], rg[1]
		w("  shl.b32 j, pr, 1;")
		if k == 1 {
			w("  add.u32 j, j, 1;")
		}
		w("  setp.lt.u32 lo, j, 4;")
		w("  and.b32 jj, j, 3;")
		w("  shl.b32 jj, jj, 3;")
		w("  bfe.u32 %s, w0, jj, 6;", sc)
		w("  bfe.u32 %s, w1, jj, 6;", mn)
		w("  @lo bra SC%d_%d_%d;", kind, k, nb)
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
		w("SC%d_%d_%d:", kind, k, nb)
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
	lo, hi := regs("ql", 16), regs("qh", 16)
	for i := 0; i < 4; i++ {
		w("  and.b32 lw, q%d, 0x0F0F0F0F;", i)
		w("  shr.u32 hw, q%d, 4;", i)
		w("  and.b32 hw, hw, 0x0F0F0F0F;")
		if five {
			w("  shr.u32 ta, hq%d, sh;", i)
			w("  and.b32 tb, ta, 0x01010101;")
			w("  shl.b32 tb, tb, 4;")
			w("  or.b32 lw, lw, tb;")
			w("  shr.u32 ta, ta, 1;")
			w("  and.b32 tb, ta, 0x01010101;")
			w("  shl.b32 tb, tb, 4;")
			w("  or.b32 hw, hw, tb;")
		}
		p.unpackBytes("lw", lo[4*i:4*i+4])
		p.unpackBytes("hw", hi[4*i:4*i+4])
	}
	w("  shl.b32 u, sb, 8;")
	w("  add.u32 u, u, xo;")
	w("  mul.wide.u32 off, u, 4;")
	w("  add.s64 xb, xp, off;")
	p.dot(nb, [][]string{lo, hi}, []int{0, 128}, []string{"d1", "d2"}, []string{"m1", "m2"}, "")
	p.epilogue(nb)
}

// genQ6K writes the Q6_K kernel for RepackQ6K's layout. Lane li of a block takes half hf = li/4
// (128 weights) and l = 8*(li&3) .. +7 within it: weights l, l+32, l+64, l+96 (+128*hf) from
// ql[l], ql[l+32] and qh[l] of that half, with scales sc[is], sc[is+2], sc[is+4], sc[is+6],
// is = l/16.
func genQ6K(b *strings.Builder, nb int) {
	p := kqw{b}
	w := p.w
	p.prologue(MatVecKName(KQ6, nb), nb, 208)
	w("  .reg .b32 hf, l0, qo, ho, so, xo, ps, qa0, qa1, qb0, qb1, qh0, qh1, s0, s1, sci, lw, hw;")
	w("  .reg .b64 dp, da;")
	w("  .reg .f32 d, ds<4>, mb;")
	w("  .reg .f32 g<32>;")
	w("  shr.u32 hf, li, 2;")
	w("  and.b32 l0, li, 3;")
	w("  shl.b32 l0, l0, 3;")
	w("  shl.b32 qo, hf, 6;") // ql: 64*hf + l0
	w("  add.u32 qo, qo, l0;")
	w("  shl.b32 ho, hf, 5;") // qh: 128 + 32*hf + l0
	w("  add.u32 ho, ho, l0;")
	w("  add.u32 ho, ho, 128;")
	w("  shl.b32 so, hf, 3;") // scales: 192 + 8*hf
	w("  add.u32 so, so, 192;")
	w("  shr.u32 ps, l0, 4;") // is = l0/16, byte position 8*is
	w("  shl.b32 ps, ps, 3;")
	w("  shl.b32 xo, hf, 7;")
	w("  add.u32 xo, xo, l0;")
	// the f16 d of block (row, sb) sits at w + rows*nsb*208 + 2*(row*nsb + sb)
	w("  mul.wide.u32 dp, rows, rb;")
	w("  add.s64 dp, wp, dp;")
	w("  mul.lo.u32 u, row, nsb;")
	w("  mul.wide.u32 off, u, 2;")
	w("  add.s64 dp, dp, off;")
	w("  mov.f32 mb, 0fC2000000;") // -32
	w("LOOP:")
	w("  setp.ge.u32 p, sb, nsb;")
	w("  @p bra REDUCE;")
	w("  mul.wide.u32 a, sb, 208;")
	w("  add.s64 a, rp, a;")
	w("  cvt.u64.u32 qa, qo;")
	w("  add.s64 qa, a, qa;")
	w("  ld.global.nc.v2.u32 {qa0, qa1}, [qa];")
	w("  ld.global.nc.v2.u32 {qb0, qb1}, [qa+32];")
	w("  cvt.u64.u32 qa, ho;")
	w("  add.s64 qa, a, qa;")
	w("  ld.global.nc.v2.u32 {qh0, qh1}, [qa];")
	w("  cvt.u64.u32 qa, so;")
	w("  add.s64 qa, a, qa;")
	w("  ld.global.nc.v2.u32 {s0, s1}, [qa];")
	w("  mul.wide.u32 da, sb, 2;")
	w("  add.s64 da, dp, da;")
	w("  ld.global.nc.b16 h0, [da];")
	w("  cvt.f32.f16 d, h0;")
	for gi, src := range [4][2]string{{"s0", "0"}, {"s0", "16"}, {"s1", "0"}, {"s1", "16"}} {
		w("  add.u32 u, ps, %s;", src[1])
		w("  bfe.s32 sci, %s, u, 8;", src[0])
		w("  cvt.rn.f32.s32 f, sci;")
		w("  mul.rn.f32 ds%d, d, f;", gi)
	}
	gv := regs("g", 32)
	for wd := 0; wd < 2; wd++ {
		// group G's 6-bit values: nibble of ql (A for G=0,2, B for G=1,3; low for G<2) | 2 qh bits << 4
		for G := 0; G < 4; G++ {
			q := fmt.Sprintf("qa%d", wd)
			if G%2 == 1 {
				q = fmt.Sprintf("qb%d", wd)
			}
			if G < 2 {
				w("  and.b32 lw, %s, 0x0F0F0F0F;", q)
			} else {
				w("  shr.u32 lw, %s, 4;", q)
				w("  and.b32 lw, lw, 0x0F0F0F0F;")
			}
			w("  shr.u32 hw, qh%d, %d;", wd, 2*G)
			w("  and.b32 hw, hw, 0x03030303;")
			w("  shl.b32 hw, hw, 4;")
			w("  or.b32 lw, lw, hw;")
			p.unpackBytes("lw", gv[8*G+4*wd:8*G+4*wd+4])
		}
	}
	w("  shl.b32 u, sb, 8;")
	w("  add.u32 u, u, xo;")
	w("  mul.wide.u32 off, u, 4;")
	w("  add.s64 xb, xp, off;")
	p.dot(nb, [][]string{gv[0:8], gv[8:16], gv[16:24], gv[24:32]}, []int{0, 128, 256, 384},
		[]string{"ds0", "ds1", "ds2", "ds3"}, nil, "mb")
	p.epilogue(nb)
}
