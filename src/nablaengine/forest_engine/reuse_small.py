"""Opt-in: Newton factor re-use for chol_solve_small (forest engine, NV <= 32) with a bitwise re-solve
($DK_FOREST_REUSE_SMALL=1; default 0: the text unchanged). Experimental."""
import os
import warnings

VAR = "DK_FOREST_REUSE_SMALL"


def on():
    v = (os.environ.get(VAR) or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"${VAR}={v!r}: 0 or 1")
    return v == "1"


FN = "__device__ __noinline__ void chol_solve_small(const float* A, float* L, float* b, int lane, float* cb) {\n"
FN_END = "  if (own) b[r] = y;\n  __syncwarp();\n}\n#undef SFMS\n#undef SMUL\n"
RESOLVE = r"""// x = (L L')^-1 b with chol_solve_small_r's factor L and its inv (lane k: inv_k), bitwise its solve (forest_engine.reuse_small)
__device__ __noinline__ void chol_resolve_small(const float* L, float* b, int lane, float myinv) {
  const int r = lane;
  const bool own = r < NV;
  float y = own ? b[r] : 0.f;
  __syncwarp();
#pragma unroll 2
  for (int k = 0; k < NV; k++) {
    const float l = own && r > k ? L[TRI(r, k)] : 0.f;
    const float yk = __shfl_sync(0xffffffffu, r == k ? SMUL(y, myinv) : y, k);
    if (r == k) y = yk;
    y = SFMS(l, yk, y);
  }
  __syncwarp();
#pragma unroll 4
  for (int k = NV - 1; k >= 0; k--) {
    float xk = __shfl_sync(0xffffffffu, SMUL(y, myinv), k);
    float lk = (r < k) ? L[TRI(k, r)] : 0.f;
    y = r == k ? xk : SFMS(lk, xk, y);
  }
  if (own) b[r] = y;
  __syncwarp();
}
"""
SEL = ("#if CHOL_COMPS\n#define CHOL_H_SOLVE(A, L, b, lane, cb) chol_solve_comps(A, L, b, lane, cb)\n#else\n"
       "#define CHOL_H_SOLVE(A, L, b, lane, cb) CHOL_SOLVE(A, L, b, lane, cb)\n#endif\n")
SEL_ADD = ("#ifndef NEWTON_REUSE_SMALL  // (DK_FOREST_REUSE_SMALL)\n"
           "#define NEWTON_REUSE_SMALL (CHOL_SMALL && NV <= 32 && !CHOL_COMPS)\n#endif\n")
LOOP = "  bool conv = false, zchanged = rec && iterations <= 0, refact = zchanged, zsame = false;\n"
REUSE = "#if NEWTON_REUSE || NEWTON_REUSE_WIDE\n    if (zsame && !refact) {"
FACT = "      CHOL_H_SOLVE(s.L, s.L, s.p, lane, s.cbuf);\n"


def _rep(src, a, b):
    if src.count(a) != 1:
        raise RuntimeError(f"forest_engine.reuse_small: anchor found {src.count(a)} times: {a[:60]!r}")
    return src.replace(a, b)


def apply(src, m):
    """adjoint.cuda_source's text with the bitwise re-use where on() and m.nv <= 32; else src."""
    if not on():
        return src
    from nablaengine.forest_engine import tree_chol
    st = tree_chol.stages(m)
    if m.nv > 32 or (st and st["newton"]):
        warnings.warn(f"${VAR}=1: no effect on this model (" + ("more than 32 dofs" if m.nv > 32 else
                      "DK_FOREST_TREE_CHOL's Newton factor") + ")", RuntimeWarning, stacklevel=2)
        return src
    i = src.index(FN)
    j = src.index(FN_END, i)
    body = src[i:j + len(FN_END) - len("#undef SFMS\n#undef SMUL\n")]
    copy = (body.replace(FN, FN.replace("void chol_solve_small(", "float chol_solve_small_r("))
            .replace("  if (own) b[r] = y;\n  __syncwarp();\n}\n", "  if (own) b[r] = y;\n  __syncwarp();\n  return myinv;\n}\n"))
    src = _rep(src, FN_END, FN_END.replace("#undef SFMS\n", "// chol_solve_small returning lane k's inv_k "
                                           "(DK_FOREST_REUSE_SMALL)\n" + copy + RESOLVE + "#undef SFMS\n"))
    src = _rep(src, SEL, SEL + SEL_ADD)
    src = _rep(src, LOOP, LOOP + "#if NEWTON_REUSE_SMALL\n  float hinv = 0.f;  // lane k: the Newton factor's inv_k\n#endif\n")
    src = _rep(src, REUSE, "#if NEWTON_REUSE_SMALL\n    if (zsame && !refact) {  // (DK_FOREST_REUSE_SMALL)\n"
               "      for (int i = lane; i < NV; i += 32) s.p[i] = -s.grad[i];\n      __syncwarp();\n"
               "      chol_resolve_small(s.L, s.p, lane, hinv);\n    } else\n"
               "#elif NEWTON_REUSE || NEWTON_REUSE_WIDE\n    if (zsame && !refact) {")
    src = _rep(src, FACT, "#if NEWTON_REUSE_SMALL\n      hinv = chol_solve_small_r(s.L, s.L, s.p, lane, s.cbuf);\n#else\n"
               + FACT + "#endif\n")
    return src
