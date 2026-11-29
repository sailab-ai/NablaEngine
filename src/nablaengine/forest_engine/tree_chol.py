"""Opt-in: the tree engine's tree-sparse Cholesky (g1_engine.source.tree_chol_device: chol_tree_factor,
chol_tree_solve, A = R' R on M's tree pattern, no fill) in the forest engine ($DK_FOREST_TREE_CHOL; default 0: the
text unchanged). Experimental."""
import os
import warnings

VAR = "DK_FOREST_TREE_CHOL"


def mode():
    """$DK_FOREST_TREE_CHOL: 0 (default), mass or 1."""
    v = (os.environ.get(VAR) or "0").strip()
    if v not in ("0", "mass", "1"):
        raise ValueError(f"${VAR}={v!r}: 0, mass or 1")
    return v


def hessian_ok(m):
    """Whether the Newton Hessian M + J' D J keeps M's tree pattern: every contact pair is with a world geom or between
    two bodies on one root-to-leaf chain (g1_engine.step.tree_hessian), and no equality or tendon rows. False for a
    model without pairs (nothing to gain)."""
    from nablaengine.g1_engine import step as gstep
    return m.neq == 0 and m.ntendon == 0 and gstep.tree_hessian(m)


def _reason(m):
    from nablaengine.forest_engine import nv128
    if m.nv > 64:
        return "more than 64 dofs (nv128's tree factor applies)"
    if sum(1 for p in m.dof_parentid if int(p) < 0) != 1:
        return "the dofs are not one kinematic tree"
    if not nv128.tree_ok(m):
        return "M leaves the tree pattern (noslip or a tendon across chains)"
    return None


def stages(m):
    """None (off or not applicable), or {"mass": True, "newton": bool} (jax_ffi info "tree_chol")."""
    md = mode()
    if md == "0" or _reason(m) is not None:
        return None
    return {"mass": True, "newton": md == "1" and hessian_ok(m)}


ANCHOR_M = ("#if CHOL_TREES\n#define CHOL_M_SOLVE(A, L, b, lane, cb) chol_solve_trees(A, L, b, lane)\n#else\n"
            "#define CHOL_M_SOLVE(A, L, b, lane, cb) CHOL_SOLVE(A, L, b, lane, cb)\n#endif\n")
WRAP = """__device__ __forceinline__ void chol_solve_tc(const float* A, float* L, float* b, int lane) {
  chol_tree_factor(A, L, A != L, lane);
  chol_tree_solve(L, b, lane);
}
#undef CHOL_M_SOLVE
#define CHOL_M_SOLVE(A, L, b, lane, cb) chol_solve_tc(A, L, b, lane)
"""
WRAP_H = "#undef CHOL_H_SOLVE\n#define CHOL_H_SOLVE(A, L, b, lane, cb) chol_solve_tc(A, L, b, lane)\n"
ANCHOR_REUSE = ("#if NEWTON_REUSE || NEWTON_REUSE_WIDE\n    if (zsame && !refact) {  // no row changed its zone in the last "
                "step: H and its factor in s.L are the same\n      for (int i = lane; i < NV; i += 32) s.p[i] = -s.grad[i];\n"
                "      __syncwarp();\n      chol_resolve(s.L, s.p, lane, s.cbuf);\n")
ADJ_LQ = "  tri_solve_packed(s.L, s.y, lane);\n"
ADJ_LH = "  tri_solve_packed(s.L, s.lam, lane);\n"


def _rep(src, a, b):
    if src.count(a) != 1:
        raise RuntimeError(f"forest_engine.tree_chol: anchor found {src.count(a)} times: {a[:60]!r}")
    return src.replace(a, b)


def apply(src, m):
    """adjoint.cuda_source's text with the tree-sparse factors where stages(m); else src (a warning when the switch is
    set but the model does not qualify)."""
    md = mode()
    if md == "0":
        return src
    why = _reason(m)
    if why is not None:
        warnings.warn(f"${VAR}={md}: no effect on this model ({why})", RuntimeWarning, stacklevel=2)
        return src
    st = stages(m)
    from nablaengine.g1_engine import source as gsrc
    dev = "// (DK_FOREST_TREE_CHOL: forest_engine.tree_chol)\n" + gsrc.tree_chol_device(m) + WRAP
    if st["newton"]:
        dev += WRAP_H
    src = _rep(src, ANCHOR_M, ANCHOR_M + dev)
    src = _rep(src, ADJ_LQ, "  chol_tree_solve(s.L, s.y, lane);  // (DK_FOREST_TREE_CHOL: L_Q is R)\n")
    src = src.replace("tri_mul_llt(s.L, ", "tri_mul_rtr(s.L, ")
    if st["newton"]:
        src = _rep(src, ANCHOR_REUSE, ANCHOR_REUSE.replace(
            "#if NEWTON_REUSE || NEWTON_REUSE_WIDE\n",
            "#ifndef NEWTON_REUSE_TC  // (DK_FOREST_TREE_CHOL)\n#define NEWTON_REUSE_TC 1\n#endif\n#if NEWTON_REUSE_TC\n").replace(
            "chol_resolve(s.L, s.p, lane, s.cbuf);", "chol_tree_solve(s.L, s.p, lane);"))
        src = _rep(src, ADJ_LH, "  chol_tree_solve(s.L, s.lam, lane);  // (DK_FOREST_TREE_CHOL: L_H is R)\n")
    return src
