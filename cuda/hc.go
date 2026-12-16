package cuda

// HCPTX holds the two small kernels of the hyper-connection mixer:
//
// hc_act(v u64, n u32, nsilu u32, scale f32): v[i] *= scale, then silu for i < nsilu.
// hc_gmean(xn u64, gate u64, out u64, n u32, hc u32): out[i] = mean_h xn[h*n+i]*sigmoid(gate[h*n+i]).
//
// Both run one thread per element.
const HCPTX = ".version 8.0\n.target sm_80\n.address_size 64\n\n" + `.visible .entry hc_act(.param .u64 p_v, .param .u32 p_n, .param .u32 p_ns, .param .f32 p_s)
{
  .reg .pred p;
  .reg .b32 i, n, t, tid;
  .reg .b64 v, a;
  .reg .f32 x, e, one, s;
  ld.param.u64 v, [p_v];
  ld.param.u32 n, [p_n];
  ld.param.f32 s, [p_s];
  mov.u32 i, %ctaid.x;
  mov.u32 t, %ntid.x;
  mov.u32 tid, %tid.x;
  mad.lo.u32 i, i, t, tid;
  setp.ge.u32 p, i, n;
  @p bra END;
  mul.wide.u32 a, i, 4;
  add.s64 a, v, a;
  ld.global.f32 x, [a];
  mul.f32 x, x, s;
  ld.param.u32 n, [p_ns];
  setp.ge.u32 p, i, n;
  @p bra STORE;
  mul.f32 e, x, 0fBFB8AA3B;
  ex2.approx.f32 e, e;
  mov.f32 one, 0f3F800000;
  add.f32 e, e, one;
  div.rn.f32 x, x, e;
STORE:
  st.global.f32 [a], x;
END:
  ret;
}

.visible .entry hc_gmean(.param .u64 p_xn, .param .u64 p_g, .param .u64 p_o, .param .u32 p_n, .param .u32 p_hc)
{
  .reg .pred p;
  .reg .b32 i, n, t, tid, h, hc, j;
  .reg .b64 xn, g, o, a, b;
  .reg .f32 x, y, e, one, acc, f;
  ld.param.u64 xn, [p_xn];
  ld.param.u64 g, [p_g];
  ld.param.u64 o, [p_o];
  ld.param.u32 n, [p_n];
  ld.param.u32 hc, [p_hc];
  mov.u32 i, %ctaid.x;
  mov.u32 t, %ntid.x;
  mov.u32 tid, %tid.x;
  mad.lo.u32 i, i, t, tid;
  setp.ge.u32 p, i, n;
  @p bra END;
  mov.f32 acc, 0f00000000;
  mov.f32 one, 0f3F800000;
  mov.u32 h, 0;
  mov.u32 j, i;
LOOP:
  mul.wide.u32 a, j, 4;
  add.s64 b, g, a;
  add.s64 a, xn, a;
  ld.global.f32 x, [a];
  ld.global.f32 y, [b];
  mul.f32 e, y, 0fBFB8AA3B;
  ex2.approx.f32 e, e;
  add.f32 e, e, one;
  div.rn.f32 e, x, e;
  add.f32 acc, acc, e;
  add.u32 j, j, n;
  add.u32 h, h, 1;
  setp.lt.u32 p, h, hc;
  @p bra LOOP;
  cvt.rn.f32.u32 f, hc;
  div.rn.f32 acc, acc, f;
  mul.wide.u32 a, i, 4;
  add.s64 a, o, a;
  st.global.f32 [a], acc;
END:
  ret;
}
`
