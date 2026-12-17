package cuda

// AttnHeadDim is the head size attn_gqa supports: one thread per output value, a 256-thread block.
const AttnHeadDim = 256

// AttnPTX holds attn_gqa, gated grouped-query attention for nq queries at consecutive positions,
// one block of 256 threads per (head, query):
//
// attn_gqa(q, k, v, o, sc u64, n0, kvs, grp, qstr, ostr, maxn u32, scale f32)
//
// Query j (grid y) sees cache rows 0..n0+j. q[j*qstr + h*512 :] holds head h's query (256 values)
// then its gate (256 values); k and v hold kvs floats per row, kv head h/grp at h/grp*256; head h of
// query j goes to o[j*ostr + h*256 :], times sigmoid(gate). sc is scratch for the scores, maxn
// floats per (query, head): it needs nq*heads*maxn floats with maxn >= n0+nq.
//
// Scores: one warp per key row (coalesced 1 KB reads, shuffle reduction). Softmax: block
// reductions of the max and the sum. Output: thread d sums p_t*v[t][d] over the rows.
const AttnPTX = ".version 8.0\n.target sm_80\n.address_size 64\n\n" + `.visible .entry attn_gqa(.param .u64 p_q, .param .u64 p_k, .param .u64 p_v, .param .u64 p_o, .param .u64 p_sc,
  .param .u32 p_n0, .param .u32 p_kvs, .param .u32 p_grp, .param .u32 p_qstr, .param .u32 p_ostr, .param .u32 p_maxn, .param .f32 p_scale)
{
  .reg .pred p, pl;
  .reg .b32 tid, lane, warp, h, j, nh, n, n0, kvh, grp, kvs, qstr, ostr, maxn, t, i, off, koff, w;
  .reg .b64 q, k, v, o, sc, a, b, qrow, scrow, sb, rb;
  .reg .f32 x0, x1, x2, x3, x4, x5, x6, x7, y0, y1, y2, y3, y4, y5, y6, y7;
  .reg .f32 d, tmp, m, s, e, acc, scale, inv, gt, one, l2e;
  .shared .align 16 .f32 qsh[256];
  .shared .align 16 .f32 red[8];

  ld.param.u64 q, [p_q];
  ld.param.u64 k, [p_k];
  ld.param.u64 v, [p_v];
  ld.param.u64 o, [p_o];
  ld.param.u64 sc, [p_sc];
  ld.param.u32 n0, [p_n0];
  ld.param.u32 kvs, [p_kvs];
  ld.param.u32 grp, [p_grp];
  ld.param.u32 qstr, [p_qstr];
  ld.param.u32 ostr, [p_ostr];
  ld.param.u32 maxn, [p_maxn];
  ld.param.f32 scale, [p_scale];
  mov.f32 one, 0f3F800000;
  mov.f32 l2e, 0f3FB8AA3B;
  mov.u32 tid, %tid.x;
  and.b32 lane, tid, 31;
  shr.u32 warp, tid, 5;
  mov.u32 h, %ctaid.x;
  mov.u32 j, %ctaid.y;
  mov.u32 nh, %nctaid.x;
  add.u32 n, n0, j;
  add.u32 n, n, 1;
  div.u32 kvh, h, grp;
  shl.b32 koff, kvh, 8;
  mov.u64 sb, qsh;
  mov.u64 rb, red;

  // qrow = q + 4*(j*qstr + h*512); scrow = sc + 4*((j*nh + h)*maxn)
  mul.lo.u32 i, j, qstr;
  shl.b32 off, h, 9;
  add.u32 i, i, off;
  mul.wide.u32 a, i, 4;
  add.s64 qrow, q, a;
  mad.lo.u32 i, j, nh, h;
  mul.wide.u32 a, i, 4;
  cvt.u64.u32 b, maxn;
  mul.lo.u64 a, a, b;
  add.s64 scrow, sc, a;

  // the query into shared memory
  mul.wide.u32 a, tid, 4;
  add.s64 b, qrow, a;
  ld.global.f32 x0, [b];
  add.s64 b, sb, a;
  st.shared.f32 [b], x0;
  bar.sync 0;

  // scores, one warp per key row
  mul.wide.u32 a, lane, 32;
  add.s64 b, sb, a;
  ld.shared.v4.f32 {y0, y1, y2, y3}, [b];
  ld.shared.v4.f32 {y4, y5, y6, y7}, [b+16];
  shl.b32 off, lane, 3;
  add.u32 off, off, koff;
  setp.ne.u32 pl, lane, 0;
  mov.f32 m, 0fFF800000;
  mov.u32 t, warp;
SLOOP:
  setp.ge.u32 p, t, n;
  @p bra SDONE;
  mad.lo.u32 i, t, kvs, off;
  mul.wide.u32 a, i, 4;
  add.s64 a, k, a;
  ld.global.nc.v4.f32 {x0, x1, x2, x3}, [a];
  ld.global.nc.v4.f32 {x4, x5, x6, x7}, [a+16];
  mul.f32 d, x0, y0;
  fma.rn.f32 d, x1, y1, d;
  fma.rn.f32 d, x2, y2, d;
  fma.rn.f32 d, x3, y3, d;
  fma.rn.f32 d, x4, y4, d;
  fma.rn.f32 d, x5, y5, d;
  fma.rn.f32 d, x6, y6, d;
  fma.rn.f32 d, x7, y7, d;
  shfl.sync.bfly.b32 tmp, d, 16, 31, 0xffffffff;
  add.f32 d, d, tmp;
  shfl.sync.bfly.b32 tmp, d, 8, 31, 0xffffffff;
  add.f32 d, d, tmp;
  shfl.sync.bfly.b32 tmp, d, 4, 31, 0xffffffff;
  add.f32 d, d, tmp;
  shfl.sync.bfly.b32 tmp, d, 2, 31, 0xffffffff;
  add.f32 d, d, tmp;
  shfl.sync.bfly.b32 tmp, d, 1, 31, 0xffffffff;
  add.f32 d, d, tmp;
  mul.f32 d, d, scale;
  max.f32 m, m, d;
  mul.wide.u32 a, t, 4;
  add.s64 a, scrow, a;
  @!pl st.global.f32 [a], d;
  add.u32 t, t, 8;
  bra SLOOP;
SDONE:
  // block max
  mul.wide.u32 a, warp, 4;
  add.s64 b, rb, a;
  @!pl st.shared.f32 [b], m;
  bar.sync 0;
  ld.shared.v4.f32 {x0, x1, x2, x3}, [rb];
  ld.shared.v4.f32 {x4, x5, x6, x7}, [rb+16];
  max.f32 m, x0, x1;
  max.f32 m, m, x2;
  max.f32 m, m, x3;
  max.f32 m, m, x4;
  max.f32 m, m, x5;
  max.f32 m, m, x6;
  max.f32 m, m, x7;
  bar.sync 0;

  // exponentials and their sum
  mov.f32 s, 0f00000000;
  mov.u32 t, tid;
ELOOP:
  setp.ge.u32 p, t, n;
  @p bra EDONE;
  mul.wide.u32 a, t, 4;
  add.s64 a, scrow, a;
  ld.global.f32 e, [a];
  sub.f32 e, e, m;
  mul.f32 e, e, l2e;
  ex2.approx.f32 e, e;
  st.global.f32 [a], e;
  add.f32 s, s, e;
  add.u32 t, t, 256;
  bra ELOOP;
EDONE:
  shfl.sync.bfly.b32 tmp, s, 16, 31, 0xffffffff;
  add.f32 s, s, tmp;
  shfl.sync.bfly.b32 tmp, s, 8, 31, 0xffffffff;
  add.f32 s, s, tmp;
  shfl.sync.bfly.b32 tmp, s, 4, 31, 0xffffffff;
  add.f32 s, s, tmp;
  shfl.sync.bfly.b32 tmp, s, 2, 31, 0xffffffff;
  add.f32 s, s, tmp;
  shfl.sync.bfly.b32 tmp, s, 1, 31, 0xffffffff;
  add.f32 s, s, tmp;
  @!pl st.shared.f32 [b], s;
  bar.sync 0;
  ld.shared.v4.f32 {x0, x1, x2, x3}, [rb];
  ld.shared.v4.f32 {x4, x5, x6, x7}, [rb+16];
  add.f32 s, x0, x1;
  add.f32 s, s, x2;
  add.f32 s, s, x3;
  add.f32 s, s, x4;
  add.f32 s, s, x5;
  add.f32 s, s, x6;
  add.f32 s, s, x7;
  rcp.rn.f32 inv, s;

  // output value tid
  mov.f32 acc, 0f00000000;
  add.u32 off, koff, tid;
  mov.u32 t, 0;
OLOOP:
  setp.ge.u32 p, t, n;
  @p bra ODONE;
  mul.wide.u32 a, t, 4;
  add.s64 a, scrow, a;
  ld.global.f32 e, [a];
  mad.lo.u32 i, t, kvs, off;
  mul.wide.u32 a, i, 4;
  add.s64 a, v, a;
  ld.global.nc.f32 x0, [a];
  fma.rn.f32 acc, e, x0, acc;
  add.u32 t, t, 1;
  bra OLOOP;
ODONE:
  mul.f32 acc, acc, inv;
  // gate: q[j*qstr + h*512 + 256 + tid]
  add.u32 w, tid, 256;
  mul.wide.u32 a, w, 4;
  add.s64 a, qrow, a;
  ld.global.f32 gt, [a];
  mul.f32 gt, gt, l2e;
  neg.f32 gt, gt;
  ex2.approx.f32 gt, gt;
  add.f32 gt, gt, one;
  div.rn.f32 acc, acc, gt;
  mul.lo.u32 i, j, ostr;
  shl.b32 off, h, 8;
  add.u32 i, i, off;
  add.u32 i, i, tid;
  mul.wide.u32 a, i, 4;
  add.s64 a, o, a;
  st.global.f32 [a], acc;
  ret;
}
`
