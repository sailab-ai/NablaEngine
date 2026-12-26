"""Opt-in: end the forest Newton line search at a fixed point of its passes ($DK_NEWTON_LS; default 0: the text
unchanged). Bitwise the default build."""
import os

VAR = "DK_NEWTON_LS"
ANCHOR = "      if (!newton) nx = hi < 1e29f ? 0.5f * (lo + hi) : 2.f * fmaxf(alpha, 1e-6f);\n"
FIXED = ("      if (UNIFORM(nx == alpha)) break;  // (DK_NEWTON_LS) a fixed point: every later pass repeats this one, and "
         "alpha stays\n")
STALL = ("      if (UNIFORM(nx == alpha || (k > 0 && alpha - fd / fdd == alpha))) break;  // (DK_NEWTON_LS) a fixed point, "
         "or the Newton step rounds onto alpha: alpha is the line minimum to float32 resolution\n")
NEWTON0 = "    bool newton = false;\n"
WIDTH = "    float lsw1 = 1e30f, lsw2 = 1e30f;  // (DK_NEWTON_LS) the bracket's width one and two passes back\n"
HALVE = ("      if (hi < 1e29f && UNIFORM(hi - lo > 0.5f * lsw2)) { nx = 0.5f * (lo + hi); newton = false; }  // "
         "(DK_NEWTON_LS) the bracket did not halve in two passes: bisection\n"
         "      lsw2 = lsw1; lsw1 = hi - lo;\n")
FAST_DEV = r"""// (DK_NEWTON_LS >= 2) an elliptic contact's line-search terms with the parts that do not depend on alpha computed
// once per search: the cone's dm, the scaled J p rows v and their square sum, mu J p's normal row, and the bottom
// zone's sums (d1 = sum D x j + alpha sum D j^2); one reciprocal of T for both of the cone's quotients. The same zones
// and terms as ell_ls_eval up to rounding
struct EllPre { float dm, v[ELL_NT], vv, j0m, bD, bDD; };
__device__ __forceinline__ void ell_ls_pre(const EllLs& e, EllPre& q) {
  q.dm = q.vv = q.j0m = q.bD = q.bDD = 0.f;
#pragma unroll
  for (int k = 0; k < ELL_NT; k++) q.v[k] = 0.f;
  if (e.nr == 0) return;
  q.dm = e.D[0] / (e.mu * e.mu * (1.f + e.mu * e.mu));
#pragma unroll
  for (int k = 1; k < ELL_NT; k++) {
#if ELL_NT == 4
    const float fk = k == 3 ? e.f3 : e.f;
#else
    const float fk = e.f;
#endif
    q.v[k] = e.j[k] * fk;
    q.vv += q.v[k] * q.v[k];
  }
  q.j0m = e.j[0] * e.mu;
#pragma unroll
  for (int k = 0; k < ELL_NT; k++) {
    q.bD += e.D[k] * e.x[k] * e.j[k];
    q.bDD += e.D[k] * e.j[k] * e.j[k];
  }
}
__device__ __forceinline__ int ell_ls_evalf(const EllLs& e, const EllPre& q, float alpha, float* d1, float* d2) {
  *d1 = *d2 = 0.f;
  if (e.nr == 0) return 0;
  float TT = 0.f, uv = 0.f;
#pragma unroll
  for (int k = 1; k < ELL_NT; k++) {
#if ELL_NT == 4
    const float fk = k == 3 ? e.f3 : e.f;
#else
    const float fk = e.f;
#endif
    const float u = (e.x[k] + alpha * e.j[k]) * fk;
    TT += u * u;
    uv += u * q.v[k];
  }
  const float N = (e.x[0] + alpha * e.j[0]) * e.mu, T = TT <= 0.f ? 0.f : sqrtf(TT);
  if (N >= e.mu * T || (T <= 0.f && N >= 0.f)) return 0;
  if (e.mu * N + T <= 0.f || (T <= 0.f && N < 0.f)) {
    *d1 = q.bD + alpha * q.bDD;
    *d2 = q.bDD;
    return 1;
  }
  const float rT = 1.f / T, T1 = uv * rT, T2 = (q.vv - T1 * T1) * rT, r = N - e.mu * T, r1 = q.j0m - e.mu * T1;
  *d1 = q.dm * r * r1;
  *d2 = q.dm * (r1 * r1 - e.mu * r * T2);
  return 2;
}
"""
FAST = (
    ("template <bool NARROW> struct ZWord", FAST_DEV + "template <bool NARROW> struct ZWord"),
    ("    for (int h2 = 0; h2 < CPL; h2++) ell_ls_load(s, lane + 32 * h2, ncon_e, el[h2]);\n",
     "    for (int h2 = 0; h2 < CPL; h2++) ell_ls_load(s, lane + 32 * h2, ncon_e, el[h2]);\n"
     "    EllPre elp[CPL];  // (DK_NEWTON_LS >= 2) their alpha-independent parts\n"
     "#pragma unroll\n"
     "    for (int h2 = 0; h2 < CPL; h2++) ell_ls_pre(el[h2], elp[h2]);\n"),
    ("        float e1, e2, ec;\n        const int zz = ell_ls_eval(el[h2], alpha, &e1, &e2, &ec);\n",
     "        float e1, e2;\n        const int zz = ell_ls_evalf(el[h2], elp[h2], alpha, &e1, &e2);  // (DK_NEWTON_LS >= 2)\n"),
)
GRAD = "      for (int i = lane; i < NV; i += 32) s.p[i] = -s.grad[i];\n"
START = (
    ("  while (it < iterations || refact) {\n",
     "  float lsg[(NV + 31) / 32];  // (DK_NEWTON_LS=3) the gradient p is solved from: f'(0) = g' p\n"
     "  while (it < iterations || refact) {\n", 1),
    (GRAD,
     "#pragma unroll\n"
     "      for (int t = 0; t < (NV + 31) / 32; t++) {  // (DK_NEWTON_LS=3: the gradient kept in registers)\n"
     "        const int i = lane + 32 * t;\n"
     "        lsg[t] = i < NV ? s.grad[i] : 0.f;\n"
     "        if (i < NV) s.p[i] = -lsg[t];\n"
     "      }\n", 2),
    ("    float alpha = 0.f, lo = 0.f, hi = 1e30f, d0 = 0.f;\n",
     "    float alpha = 0.f, lo = 0.f, hi = 1e30f, d0 = 0.f;\n"
     "    int k0 = 41;  // (DK_NEWTON_LS=3) start at alpha = 1 with f'(0) = g' p; f'(0) >= 0: alpha = 0, no pass\n"
     "    {\n"
     "      float gp = 0.f;\n"
     "#pragma unroll\n"
     "      for (int t = 0; t < (NV + 31) / 32; t++) if (lane + 32 * t < NV) gp += lsg[t] * s.p[lane + 32 * t];\n"
     "      d0 = warp_sum(gp);\n"
     "      if (UNIFORM(d0 < 0.f)) { alpha = 1.f; k0 = 1; }\n"
     "    }\n", 1),
    ("    for (int k = 0; k <= 40; k++) {\n", "    for (int k = k0; k <= 40; k++) {\n", 1),
)


def mode():
    """$DK_NEWTON_LS as an int: 0 (default), 1, 2 or 3."""
    v = (os.environ.get(VAR) or "0").strip()
    if v not in ("0", "1", "2", "3"):
        raise ValueError(f"${VAR}={v!r}: 0, 1, 2 or 3")
    return int(v)


def apply(src, m=None):
    """adjoint.cuda_source's text (after the elliptic edits) with the line-search exits of mode(); 0: src."""
    md = mode()
    if md == 0:
        return src
    if src.count(ANCHOR) != 1:
        raise RuntimeError(f"forest_engine.newton_ls: the line search's anchor found {src.count(ANCHOR)} times")
    if md == 1:
        return src.replace(ANCHOR, ANCHOR + FIXED)
    if src.count(NEWTON0) != 1:
        raise RuntimeError(f"forest_engine.newton_ls: anchor found {src.count(NEWTON0)} times: {NEWTON0!r}")
    src = src.replace(NEWTON0, NEWTON0 + WIDTH).replace(ANCHOR, ANCHOR + HALVE + STALL)
    if FAST[2][0] in src:
        for a, b in FAST:
            if src.count(a) != 1:
                raise RuntimeError(f"forest_engine.newton_ls: anchor found {src.count(a)} times: {a[:60]!r}")
            src = src.replace(a, b)
    if md == 3:
        for a, b, n in START:
            if src.count(a) != n:
                raise RuntimeError(f"forest_engine.newton_ls: anchor found {src.count(a)} times (not {n}): {a[:60]!r}")
            src = src.replace(a, b)
    return src
