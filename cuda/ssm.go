package cuda

// Gated DeltaNet kernels (Qwen4 linear attention), for head size 128 and a 4-tap causal conv.
//
// ssm_conv(qkv, hist, w, co u64, ch u32): one thread per channel.
//
//	co[i]   = silu(w[i*4+0]*hist[0][i] + w[i*4+1]*hist[1][i] + w[i*4+2]*hist[2][i] + w[i*4+3]*qkv[i])
//	hist    shifts left by one tap and takes qkv as the newest
//
// ssm_delta(co, z, ba, st, dt, A, nw, o u64, nK, nV u32, eps, scale f32): one 512-thread block
// per value head h. co holds q [nK*128], k [nK*128], v [nV*128]; value head h reads key head
// h%nK. ba holds beta [nV] then alpha [nV]. st is the state, [nV][128][128] with row j of head h
// at st[(h*128+j)*128]. Steps: l2-normalize q and k; decay = exp(softplus(alpha+dt)*A),
// b = sigmoid(beta); for each row j: row *= decay, delta = (v_j - row.k)*b, row += delta*k,
// out_j = row.q * scale; then o = rmsnorm(out)*nw * sigmoid(z).
//
// Thread t handles row j = t/4, columns (t%4)*32 .. +32, kept in 32 registers.

const SSMHead = 128

var SSMPTX = ".version 8.0\n.target sm_80\n.address_size 64\n\n" + ssmConvPTX + ssmDeltaPTX()

const ssmConvPTX = `.visible .entry ssm_conv(.param .u64 p_qkv, .param .u64 p_hist, .param .u64 p_w, .param .u64 p_co, .param .u32 p_ch)
{
  .reg .pred p;
  .reg .b32 i, ch, t;
  .reg .b64 qkv, hist, w, co, a, b, st;
  .reg .f32 w0, w1, w2, w3, h0, h1, h2, x, acc, e, one;
  ld.param.u64 qkv, [p_qkv];
  ld.param.u64 hist, [p_hist];
  ld.param.u64 w, [p_w];
  ld.param.u64 co, [p_co];
  ld.param.u32 ch, [p_ch];
  mov.u32 i, %ctaid.x;
  mov.u32 t, %ntid.x;
  mul.lo.u32 i, i, t;
  mov.u32 t, %tid.x;
  add.u32 i, i, t;
  setp.ge.u32 p, i, ch;
  @p bra END;
  mul.wide.u32 a, i, 16;
  add.s64 a, w, a;
  ld.global.nc.v4.f32 {w0, w1, w2, w3}, [a];
  mul.wide.u32 st, ch, 4;
  mul.wide.u32 a, i, 4;
  add.s64 b, hist, a;
  ld.global.f32 h0, [b];
  add.s64 b, b, st;
  ld.global.f32 h1, [b];
  add.s64 b, b, st;
  ld.global.f32 h2, [b];
  add.s64 b, qkv, a;
  ld.global.f32 x, [b];
  mul.f32 acc, w0, h0;
  fma.rn.f32 acc, w1, h1, acc;
  fma.rn.f32 acc, w2, h2, acc;
  fma.rn.f32 acc, w3, x, acc;
  mul.f32 e, acc, 0fBFB8AA3B;
  ex2.approx.f32 e, e;
  mov.f32 one, 0f3F800000;
  add.f32 e, e, one;
  div.rn.f32 e, acc, e;
  add.s64 b, co, a;
  st.global.f32 [b], e;
  add.s64 b, hist, a;
  st.global.f32 [b], h1;
  add.s64 b, b, st;
  st.global.f32 [b], h2;
  add.s64 b, b, st;
  st.global.f32 [b], x;
END:
  ret;
}

`

func ssmDeltaPTX() string {
	p := &ptxw{}
	p.b.WriteString(`.visible .entry ssm_delta(.param .u64 p_co, .param .u64 p_z, .param .u64 p_ba, .param .u64 p_st, .param .u64 p_dt,
  .param .u64 p_A, .param .u64 p_nw, .param .u64 p_o, .param .u32 p_nK, .param .u32 p_nV, .param .f32 p_eps, .param .f32 p_scale)
{
  .shared .align 16 .f32 qs[128];
  .shared .align 16 .f32 ks[128];
  .shared .align 16 .f32 os[128];
  .shared .f32 red[16];
`)
	p.w(".reg .pred pp, pq;")
	p.w(".reg .b32 h, tid, j, part, nK, nV, kh, t0, t1, warp, lane;")
	p.w(".reg .b64 co, z, ba, st, dt, A, nw, o, a0, a1, rp, sq, sk;")
	p.w(".reg .f32 val, ss, o1, sc, eps, scale, alpha, beta, g, decay, bb, d1, d2, delta, vj, one, kv, qv, tmp;")
	p.w(".reg .f32 r<32>;")
	for _, s := range []string{"co", "z", "ba", "st", "dt", "A", "nw", "o"} {
		p.w("ld.param.u64 %s, [p_%s];", s, s)
	}
	p.w("ld.param.u32 nK, [p_nK];")
	p.w("ld.param.u32 nV, [p_nV];")
	p.w("ld.param.f32 eps, [p_eps];")
	p.w("ld.param.f32 scale, [p_scale];")
	p.w("mov.f32 one, 0f3F800000;")
	p.w("mov.u32 h, %%ctaid.x;")
	p.w("mov.u32 tid, %%tid.x;")
	p.w("shr.u32 warp, tid, 5;")
	p.w("and.b32 lane, tid, 31;")
	p.w("rem.u32 kh, h, nK;")
	p.w("mov.u64 sq, qs;")
	p.w("mov.u64 sk, ks;")

	// --- load q (threads 0-127) and k (128-255) of key head kh, sum of squares per warp
	p.w("mov.f32 val, 0f00000000;")
	p.w("setp.ge.u32 pp, tid, 256;")
	p.w("@pp bra LOADED;")
	p.w("and.b32 t0, tid, 127;")
	p.w("mad.lo.u32 t1, kh, 128, t0;") // index within q (or k)
	p.w("setp.ge.u32 pq, tid, 128;")
	p.w("@pq mad.lo.u32 t1, nK, 128, t1;") // k follows q
	p.w("mul.wide.u32 a0, t1, 4;")
	p.w("add.s64 a0, co, a0;")
	p.w("ld.global.f32 val, [a0];")
	p.label("LOADED")
	p.w("mul.f32 ss, val, val;")
	for _, off := range []int{16, 8, 4, 2, 1} {
		p.w("shfl.sync.bfly.b32 o1, ss, %d, 31, 0xffffffff;", off)
		p.w("add.f32 ss, ss, o1;")
	}
	p.w("setp.ne.u32 pp, lane, 0;")
	p.w("@pp bra RED1;")
	p.w("mov.u64 a0, red;")
	p.w("mul.wide.u32 a1, warp, 4;")
	p.w("add.s64 a0, a0, a1;")
	p.w("st.shared.f32 [a0], ss;")
	p.label("RED1")
	p.w("bar.sync 0;")
	// threads 0-255 normalize their value and store it in qs / ks
	p.w("setp.ge.u32 pp, tid, 256;")
	p.w("@pp bra NORMED;")
	p.w("mov.u64 a0, red;")
	p.w("setp.ge.u32 pq, tid, 128;")
	p.w("@pq add.s64 a0, a0, 16;") // warps 4-7 hold k
	p.w("ld.shared.f32 ss, [a0];")
	p.w("ld.shared.f32 o1, [a0+4];")
	p.w("add.f32 ss, ss, o1;")
	p.w("ld.shared.f32 o1, [a0+8];")
	p.w("add.f32 ss, ss, o1;")
	p.w("ld.shared.f32 o1, [a0+12];")
	p.w("add.f32 ss, ss, o1;")
	p.w("add.f32 ss, ss, eps;")
	p.w("sqrt.rn.f32 ss, ss;")
	p.w("div.rn.f32 val, val, ss;")
	p.w("and.b32 t0, tid, 127;")
	p.w("mul.wide.u32 a1, t0, 4;")
	p.w("selp.b64 a0, sk, sq, pq;")
	p.w("add.s64 a0, a0, a1;")
	p.w("st.shared.f32 [a0], val;")
	p.label("NORMED")
	p.w("bar.sync 0;")

	// --- decay and beta for head h
	p.w("mul.wide.u32 a0, h, 4;")
	p.w("add.s64 a1, ba, a0;")
	p.w("ld.global.f32 beta, [a1];")
	p.w("mul.wide.u32 a1, nV, 4;")
	p.w("add.s64 a1, a1, ba;")
	p.w("add.s64 a1, a1, a0;")
	p.w("ld.global.f32 alpha, [a1];")
	p.w("add.s64 a1, dt, a0;")
	p.w("ld.global.f32 tmp, [a1];")
	p.w("add.f32 alpha, alpha, tmp;")
	// softplus(alpha) = alpha > 20 ? alpha : ln(1 + e^alpha)
	p.w("mul.f32 g, alpha, 0f3FB8AA3B;") // log2(e)
	p.w("ex2.approx.f32 g, g;")
	p.w("add.f32 g, g, one;")
	p.w("lg2.approx.f32 g, g;")
	p.w("mul.f32 g, g, 0f3F317218;") // ln(2)
	p.w("setp.gt.f32 pp, alpha, 0f41A00000;")
	p.w("@pp mov.f32 g, alpha;")
	p.w("add.s64 a1, A, a0;")
	p.w("ld.global.f32 tmp, [a1];")
	p.w("mul.f32 g, g, tmp;")
	p.w("mul.f32 g, g, 0f3FB8AA3B;")
	p.w("ex2.approx.f32 decay, g;")
	p.w("neg.f32 tmp, beta;")
	p.w("mul.f32 tmp, tmp, 0f3FB8AA3B;")
	p.w("ex2.approx.f32 tmp, tmp;")
	p.w("add.f32 tmp, tmp, one;")
	p.w("rcp.rn.f32 bb, tmp;")

	// --- the row: j = tid/4, part = tid%4
	p.w("shr.u32 j, tid, 2;")
	p.w("and.b32 part, tid, 3;")
	p.w("mad.lo.u32 t0, h, 128, j;")
	p.w("shl.b32 t0, t0, 7;")
	p.w("shl.b32 t1, part, 5;")
	p.w("add.u32 t0, t0, t1;")
	p.w("mul.wide.u32 a0, t0, 4;")
	p.w("add.s64 rp, st, a0;")
	for i := 0; i < 8; i++ {
		p.w("ld.global.v4.f32 {r%d, r%d, r%d, r%d}, [rp+%d];", 4*i, 4*i+1, 4*i+2, 4*i+3, 16*i)
	}
	p.w("mul.wide.u32 a1, t1, 4;") // byte offset of this part in qs/ks
	p.w("add.s64 a0, sk, a1;")
	p.w("mov.f32 d1, 0f00000000;")
	for i := 0; i < 32; i++ {
		p.w("mul.f32 r%d, r%d, decay;", i, i)
		p.w("ld.shared.f32 kv, [a0+%d];", 4*i)
		p.w("fma.rn.f32 d1, r%d, kv, d1;", i)
	}
	p.w("shfl.sync.bfly.b32 o1, d1, 1, 31, 0xffffffff;")
	p.w("add.f32 d1, d1, o1;")
	p.w("shfl.sync.bfly.b32 o1, d1, 2, 31, 0xffffffff;")
	p.w("add.f32 d1, d1, o1;")
	// v_j = co[2*nK*128 + h*128 + j]
	p.w("shl.b32 t0, nK, 8;")
	p.w("mad.lo.u32 t1, h, 128, j;")
	p.w("add.u32 t0, t0, t1;")
	p.w("mul.wide.u32 a1, t0, 4;")
	p.w("add.s64 a1, co, a1;")
	p.w("ld.global.f32 vj, [a1];")
	p.w("sub.f32 delta, vj, d1;")
	p.w("mul.f32 delta, delta, bb;")
	p.w("shl.b32 t1, part, 5;")
	p.w("mul.wide.u32 a1, t1, 4;")
	p.w("add.s64 a0, sk, a1;")
	p.w("add.s64 a1, sq, a1;")
	p.w("mov.f32 d2, 0f00000000;")
	for i := 0; i < 32; i++ {
		p.w("ld.shared.f32 kv, [a0+%d];", 4*i)
		p.w("fma.rn.f32 r%d, delta, kv, r%d;", i, i)
		p.w("ld.shared.f32 qv, [a1+%d];", 4*i)
		p.w("fma.rn.f32 d2, r%d, qv, d2;", i)
	}
	p.w("shfl.sync.bfly.b32 o1, d2, 1, 31, 0xffffffff;")
	p.w("add.f32 d2, d2, o1;")
	p.w("shfl.sync.bfly.b32 o1, d2, 2, 31, 0xffffffff;")
	p.w("add.f32 d2, d2, o1;")
	for i := 0; i < 8; i++ {
		p.w("st.global.v4.f32 [rp+%d], {r%d, r%d, r%d, r%d};", 16*i, 4*i, 4*i+1, 4*i+2, 4*i+3)
	}
	p.w("setp.ne.u32 pp, part, 0;")
	p.w("@pp bra ROWDONE;")
	p.w("mul.f32 d2, d2, scale;")
	p.w("mov.u64 a0, os;")
	p.w("mul.wide.u32 a1, j, 4;")
	p.w("add.s64 a0, a0, a1;")
	p.w("st.shared.f32 [a0], d2;")
	p.label("ROWDONE")
	p.w("bar.sync 0;")

	// --- gated RMS norm over os (threads 0-127)
	p.w("mov.f32 val, 0f00000000;")
	p.w("setp.ge.u32 pp, tid, 128;")
	p.w("@pp bra GN1;")
	p.w("mov.u64 a0, os;")
	p.w("mul.wide.u32 a1, tid, 4;")
	p.w("add.s64 a0, a0, a1;")
	p.w("ld.shared.f32 val, [a0];")
	p.label("GN1")
	p.w("mul.f32 ss, val, val;")
	for _, off := range []int{16, 8, 4, 2, 1} {
		p.w("shfl.sync.bfly.b32 o1, ss, %d, 31, 0xffffffff;", off)
		p.w("add.f32 ss, ss, o1;")
	}
	p.w("setp.ne.u32 pp, lane, 0;")
	p.w("setp.ge.or.u32 pp, tid, 128, pp;")
	p.w("@pp bra GN2;")
	p.w("mov.u64 a0, red;")
	p.w("mul.wide.u32 a1, warp, 4;")
	p.w("add.s64 a0, a0, a1;")
	p.w("st.shared.f32 [a0+32], ss;")
	p.label("GN2")
	p.w("bar.sync 0;")
	p.w("setp.ge.u32 pp, tid, 128;")
	p.w("@pp bra END;")
	p.w("mov.u64 a0, red;")
	p.w("ld.shared.f32 ss, [a0+32];")
	p.w("ld.shared.f32 o1, [a0+36];")
	p.w("add.f32 ss, ss, o1;")
	p.w("ld.shared.f32 o1, [a0+40];")
	p.w("add.f32 ss, ss, o1;")
	p.w("ld.shared.f32 o1, [a0+44];")
	p.w("add.f32 ss, ss, o1;")
	p.w("mul.f32 ss, ss, 0f3C000000;") // /128
	p.w("add.f32 ss, ss, eps;")
	p.w("sqrt.rn.f32 ss, ss;")
	p.w("div.rn.f32 val, val, ss;")
	p.w("mul.wide.u32 a1, tid, 4;")
	p.w("add.s64 a0, nw, a1;")
	p.w("ld.global.f32 tmp, [a0];")
	p.w("mul.f32 val, val, tmp;")
	p.w("mad.lo.u32 t0, h, 128, tid;")
	p.w("mul.wide.u32 a1, t0, 4;")
	p.w("add.s64 a0, z, a1;")
	p.w("ld.global.f32 tmp, [a0];")
	p.w("neg.f32 tmp, tmp;")
	p.w("mul.f32 tmp, tmp, 0f3FB8AA3B;")
	p.w("ex2.approx.f32 tmp, tmp;")
	p.w("add.f32 tmp, tmp, one;")
	p.w("div.rn.f32 val, val, tmp;")
	p.w("add.s64 a0, o, a1;")
	p.w("st.global.f32 [a0], val;")
	p.label("END")
	p.w("ret;")
	p.b.WriteString("}\n")
	return p.b.String()
}
