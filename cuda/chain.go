package cuda

import (
	"fmt"
	"strings"
)

// ChainPTX holds the kernels that let the decode loop keep the residual streams on the device
// between layers (see qwen4's chained forward pass). They repeat the host's float32 arithmetic
// operation for operation (no fused multiply-adds, the host's exp), so the chained pass gives
// the same bits as the host path:
//
// hc_norm(x, w, out u64, n u32, eps f32): one 256-thread block per group of n: out = x*scale*w
// with scale = float32(1/sqrt(sum(x^2)/n + eps)), the sum in float64 as on the host.
//
// hc_combine(res, out, inj u64, n, hc u32): res[h*n+i] += (2*sigmoid(inj[h])) * out[i]. One thread
// per element of res.
//
// ffn_combine(res, d, inj u64, n, hc, rows u32, sg f32, w0..w7 f32): the MoE block's output
// o[i] = sg*d[8n+i] + 0, then o[i] += w_k*d[row_k*n+i] for k = 0..7 in order (row_k = 4-bit field
// k of rows; slots with w_k = 0 skipped), added to the residual streams as hc_combine does.
var ChainPTX = genChain()

// expf writes PTX computing dst = expf(src) exactly as qwen4's Go expf does. Its registers
// (ex_*) must be declared by the kernel (expRegs); lbl makes its labels unique.
func expf(b *strings.Builder, dst, src, lbl string) {
	fmt.Fprintf(b, `  setp.gt.f32 ex_p, %[2]s, 0f42B0BD71;
  @ex_p bra EXINF_%[3]s;
  setp.lt.f32 ex_p, %[2]s, 0fC2AEA8F6;
  @ex_p bra EXZERO_%[3]s;
  mul.rn.f32 ex_n, %[2]s, 0f3FB8AA3B;
  add.rn.f32 ex_n, ex_n, 0f3F000000;
  cvt.rmi.f32.f32 ex_n, ex_n;
  mul.rn.f32 ex_t, ex_n, 0f3F318000;
  sub.rn.f32 ex_r, %[2]s, ex_t;
  mul.rn.f32 ex_t, ex_n, 0fB95E8083;
  sub.rn.f32 ex_r, ex_r, ex_t;
  mov.f32 ex_q, 0f39506967;
  mul.rn.f32 ex_q, ex_q, ex_r;
  add.rn.f32 ex_q, ex_q, 0f3AB743CE;
  mul.rn.f32 ex_q, ex_q, ex_r;
  add.rn.f32 ex_q, ex_q, 0f3C088908;
  mul.rn.f32 ex_q, ex_q, ex_r;
  add.rn.f32 ex_q, ex_q, 0f3D2AA9C1;
  mul.rn.f32 ex_q, ex_q, ex_r;
  add.rn.f32 ex_q, ex_q, 0f3E2AAAAA;
  mul.rn.f32 ex_q, ex_q, ex_r;
  add.rn.f32 ex_q, ex_q, 0f3F000000;
  mul.rn.f32 ex_q, ex_q, ex_r;
  mul.rn.f32 ex_q, ex_q, ex_r;
  add.rn.f32 ex_q, ex_q, ex_r;
  add.rn.f32 ex_q, ex_q, 0f3F800000;
  cvt.rzi.s32.f32 ex_i, ex_n;
  add.s32 ex_i, ex_i, 127;
  shl.b32 ex_i, ex_i, 23;
  mov.b32 ex_t, ex_i;
  mul.rn.f32 %[1]s, ex_q, ex_t;
  bra EXEND_%[3]s;
EXINF_%[3]s:
  mov.f32 %[1]s, 0f7F800000;
  bra EXEND_%[3]s;
EXZERO_%[3]s:
  mov.f32 %[1]s, 0f00000000;
EXEND_%[3]s:
`, dst, src, lbl)
}

const expRegs = "  .reg .pred ex_p;\n  .reg .b32 ex_i;\n  .reg .f32 ex_n, ex_t, ex_r, ex_q;\n"

// sigmoid2 writes dst = 2 * (1 / (1 + expf(-src))), as the host's hcCombine weight.
func sigmoid2(b *strings.Builder, dst, src, lbl string) {
	fmt.Fprintf(b, "  neg.f32 sg_x, %s;\n", src)
	expf(b, "sg_e", "sg_x", lbl)
	fmt.Fprintf(b, `  add.rn.f32 sg_e, sg_e, 0f3F800000;
  div.rn.f32 sg_e, 0f3F800000, sg_e;
  mul.rn.f32 %s, sg_e, 0f40000000;
`, dst)
}

const sigRegs = "  .reg .f32 sg_x, sg_e;\n"

func genChain() string {
	var b strings.Builder
	b.WriteString(".version 8.0\n.target sm_80\n.address_size 64\n\n")
	b.WriteString(`.visible .entry hc_norm(.param .u64 p_x, .param .u64 p_w, .param .u64 p_o, .param .u32 p_n, .param .f32 p_eps)
{
  .reg .pred p;
  .reg .b32 tid, n, i, lane, wid, sa, off, lo, hi, lo2, hi2;
  .reg .b64 x, w, o, a, c;
  .reg .f32 v, sc, eps, wv;
  .reg .f64 ss, t, d;
  .shared .align 8 .f64 red[8];
  ld.param.u64 x, [p_x];
  ld.param.u64 w, [p_w];
  ld.param.u64 o, [p_o];
  ld.param.u32 n, [p_n];
  ld.param.f32 eps, [p_eps];
  mov.u32 i, %ctaid.x;
  mul.lo.u32 i, i, n;
  mul.wide.u32 a, i, 4;
  add.s64 x, x, a;
  add.s64 w, w, a;
  add.s64 o, o, a;
  mov.u32 tid, %tid.x;
  mov.f64 ss, 0d0000000000000000;
  mov.u32 i, tid;
L1:
  setp.ge.u32 p, i, n;
  @p bra R1;
  mul.wide.u32 a, i, 4;
  add.s64 a, x, a;
  ld.global.f32 v, [a];
  cvt.f64.f32 d, v;
  mul.rn.f64 d, d, d;
  add.rn.f64 ss, ss, d;
  add.u32 i, i, 256;
  bra L1;
R1:
`)
	for _, off := range []int{16, 8, 4, 2, 1} {
		fmt.Fprintf(&b, `  mov.b64 {lo, hi}, ss;
  shfl.sync.bfly.b32 lo2, lo, %[1]d, 31, 0xffffffff;
  shfl.sync.bfly.b32 hi2, hi, %[1]d, 31, 0xffffffff;
  mov.b64 t, {lo2, hi2};
  add.rn.f64 ss, ss, t;
`, off)
	}
	b.WriteString(`  and.b32 lane, tid, 31;
  shr.u32 wid, tid, 5;
  mov.u32 sa, red;
  setp.ne.u32 p, lane, 0;
  @p bra S1;
  shl.b32 off, wid, 3;
  add.u32 off, sa, off;
  st.shared.f64 [off], ss;
S1:
  bar.sync 0;
  ld.shared.f64 ss, [sa];
`)
	for k := 1; k < 8; k++ {
		fmt.Fprintf(&b, "  ld.shared.f64 t, [sa+%d];\n  add.rn.f64 ss, ss, t;\n", 8*k)
	}
	b.WriteString(`  cvt.rn.f64.u32 t, n;
  div.rn.f64 ss, ss, t;
  cvt.f64.f32 t, eps;
  add.rn.f64 ss, ss, t;
  sqrt.rn.f64 ss, ss;
  mov.f64 t, 0d3FF0000000000000;
  div.rn.f64 ss, t, ss;
  cvt.rn.f32.f64 sc, ss;
  mov.u32 i, tid;
L2:
  setp.ge.u32 p, i, n;
  @p bra END;
  mul.wide.u32 a, i, 4;
  add.s64 c, x, a;
  ld.global.f32 v, [c];
  add.s64 c, w, a;
  ld.global.f32 wv, [c];
  mul.rn.f32 v, v, sc;
  mul.rn.f32 v, v, wv;
  add.s64 c, o, a;
  st.global.f32 [c], v;
  add.u32 i, i, 256;
  bra L2;
END:
  ret;
}

.visible .entry hc_combine(.param .u64 p_r, .param .u64 p_o, .param .u64 p_inj, .param .u32 p_n, .param .u32 p_hc)
{
  .reg .pred p;
  .reg .b32 i, t, tid, n, hc, h, j, tot;
  .reg .b64 r, o, inj, a;
  .reg .f32 x, wv, ov;
`)
	b.WriteString(expRegs + sigRegs)
	b.WriteString(`  ld.param.u64 r, [p_r];
  ld.param.u64 o, [p_o];
  ld.param.u64 inj, [p_inj];
  ld.param.u32 n, [p_n];
  ld.param.u32 hc, [p_hc];
  mov.u32 i, %ctaid.x;
  mov.u32 t, %ntid.x;
  mov.u32 tid, %tid.x;
  mad.lo.u32 i, i, t, tid;
  mul.lo.u32 tot, n, hc;
  setp.ge.u32 p, i, tot;
  @p bra END;
  div.u32 h, i, n;
  mul.lo.u32 j, h, n;
  sub.u32 j, i, j;
  mul.wide.u32 a, h, 4;
  add.s64 a, inj, a;
  ld.global.f32 x, [a];
`)
	sigmoid2(&b, "wv", "x", "C")
	b.WriteString(`  mul.wide.u32 a, j, 4;
  add.s64 a, o, a;
  ld.global.f32 ov, [a];
  mul.wide.u32 a, i, 4;
  add.s64 a, r, a;
  ld.global.f32 x, [a];
  mul.rn.f32 ov, wv, ov;
  add.rn.f32 x, x, ov;
  st.global.f32 [a], x;
END:
  ret;
}

.visible .entry ffn_combine(.param .u64 p_r, .param .u64 p_d, .param .u64 p_inj,
  .param .u32 p_n, .param .u32 p_hc, .param .u32 p_rows, .param .f32 p_sg,
  .param .f32 p_w0, .param .f32 p_w1, .param .f32 p_w2, .param .f32 p_w3,
  .param .f32 p_w4, .param .f32 p_w5, .param .f32 p_w6, .param .f32 p_w7)
{
  .reg .pred p;
  .reg .b32 tid, t, i, n, hc, h, rows, row, idx;
  .reg .b64 r, d, inj, a;
  .reg .f32 v, sg, acc, wk, wv;
`)
	b.WriteString(expRegs + sigRegs)
	b.WriteString(`  ld.param.u64 r, [p_r];
  ld.param.u64 d, [p_d];
  ld.param.u64 inj, [p_inj];
  ld.param.u32 n, [p_n];
  ld.param.u32 hc, [p_hc];
  ld.param.u32 rows, [p_rows];
  ld.param.f32 sg, [p_sg];
  mov.u32 i, %ctaid.x;
  mov.u32 t, %ntid.x;
  mov.u32 tid, %tid.x;
  mad.lo.u32 i, i, t, tid;
  setp.ge.u32 p, i, n;
  @p bra END;
  shl.b32 idx, n, 3;
  add.u32 idx, idx, i;
  mul.wide.u32 a, idx, 4;
  add.s64 a, d, a;
  ld.global.f32 v, [a];
  mul.rn.f32 acc, sg, v;
  add.rn.f32 acc, acc, 0f00000000;
`)
	for k := 0; k < 8; k++ {
		fmt.Fprintf(&b, `  ld.param.f32 wk, [p_w%[1]d];
  setp.eq.f32 p, wk, 0f00000000;
  @p bra W%[1]d;
  bfe.u32 row, rows, %[2]d, 4;
  mad.lo.u32 idx, n, row, i;
  mul.wide.u32 a, idx, 4;
  add.s64 a, d, a;
  ld.global.f32 v, [a];
  mul.rn.f32 v, wk, v;
  add.rn.f32 acc, acc, v;
W%[1]d:
`, k, 4*k)
	}
	b.WriteString(`  mov.u32 h, 0;
  mov.u32 idx, i;
LH:
  setp.ge.u32 p, h, hc;
  @p bra END;
  mul.wide.u32 a, h, 4;
  add.s64 a, inj, a;
  ld.global.f32 v, [a];
`)
	sigmoid2(&b, "wv", "v", "F")
	b.WriteString(`  mul.wide.u32 a, idx, 4;
  add.s64 a, r, a;
  ld.global.f32 v, [a];
  mul.rn.f32 wk, wv, acc;
  add.rn.f32 v, v, wk;
  st.global.f32 [a], v;
  add.u32 idx, idx, n;
  add.u32 h, h, 1;
  bra LH;
END:
  ret;
}
`)
	return b.String()
}
