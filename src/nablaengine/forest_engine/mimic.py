"""Fixed-ratio mimic joints on the forest engine (PhysicsParams(mimic=True)): joint equalities that are an affine
relation between two single-dof joints become a coupling of the dofs instead of constraint rows."""
import copy

import mujoco
import numpy as np

MARK_IDX = -1
MARK = 271828.0
_NAME = "PhysicsParams(mimic=True)"


def _joint_ok(m, j):
    return j >= 0 and int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE))


def candidates(m):
    """The equalities the switch turns into mimics: active joint equalities with a second joint, polycoef c2 = c3 =
    c4 = 0, both joints hinge or slide, in one kinematic tree. [(e, follower joint, leader joint, A, R)]."""
    out = []
    for e in range(m.neq):
        if not m.eq_active0[e] or int(m.eq_type[e]) != int(mujoco.mjtEq.mjEQ_JOINT):
            continue
        j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        c = np.asarray(m.eq_data[e, :5], float)
        if not (_joint_ok(m, j1) and _joint_ok(m, j2)) or np.any(c[2:] != 0):
            continue
        if int(m.body_rootid[m.jnt_bodyid[j1]]) != int(m.body_rootid[m.jnt_bodyid[j2]]):
            continue
        q1, q2 = float(m.qpos0[m.jnt_qposadr[j1]]), float(m.qpos0[m.jnt_qposadr[j2]])
        out.append((e, j1, j2, q1 + c[0] - c[1] * q2, float(c[1])))
    return out


def marked(m):
    """The marked equalities of an engine copy (model_with_mimic): [(e, follower joint, leader joint, A, R)]."""
    out = []
    for e in range(m.neq):
        if float(m.eq_data[e, MARK_IDX]) != MARK or int(m.eq_type[e]) != int(mujoco.mjtEq.mjEQ_JOINT):
            continue
        j1, j2 = int(m.eq_obj1id[e]), int(m.eq_obj2id[e])
        c = np.asarray(m.eq_data[e, :5], float)
        q1, q2 = float(m.qpos0[m.jnt_qposadr[j1]]), float(m.qpos0[m.jnt_qposadr[j2]])
        out.append((e, j1, j2, q1 + c[0] - c[1] * q2, float(c[1])))
    return out


def enabled(m):
    """True for an engine copy with mimics (model_with_mimic)."""
    return bool(m.neq) and any(float(m.eq_data[e, MARK_IDX]) == MARK for e in range(m.neq))


def _resolve(m, eqs):
    lead = {}
    for e, j1, j2, A, R in eqs:
        if j1 in lead:
            raise ValueError(f"{_NAME}: joint {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j1)!r} follows two "
                             "joint equalities")
        lead[j1] = (j2, A, R)
    out = []
    for j1 in lead:
        j, A, R, seen = j1, 0.0, 1.0, {j1}
        while j in lead:
            nxt, a, r = lead[j]
            A, R, j = A + R * a, R * r, nxt
            if j in seen:
                raise ValueError(f"{_NAME}: the joint equalities form a cycle")
            seen.add(j)
        f, l = int(m.jnt_dofadr[j1]), int(m.jnt_dofadr[j])
        k = int(m.dof_parentid[f])
        while k >= 0 and k != l:
            k = int(m.dof_parentid[k])
        if k != l:
            raise ValueError(f"{_NAME}: joint {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j1)!r} does not follow "
                             "a joint up its own chain (not implemented)")
        out.append((f, l, R, int(m.jnt_qposadr[j1]), int(m.jnt_qposadr[j]), A))
    return sorted(out)


def table(m):
    """The engine copy's couplings [(f dof, l dof, R, f qadr, l qadr, A)] (empty without mimics)."""
    return _resolve(m, marked(m)) if enabled(m) else []


def model_with_mimic(m, params):
    """m, or (PhysicsParams(mimic=True)) a copy whose fixed-ratio joint equalities (candidates) are inactive and
    marked; ValueError when the model has none."""
    if params is None or not getattr(params, "mimic", False) or enabled(m):
        return m
    eqs = candidates(m)
    if not eqs:
        raise ValueError(f"{_NAME}: the model has no fixed-ratio joint equality (an active joint equality between two "
                         "hinge / slide joints of one tree, polycoef c2 = c3 = c4 = 0)")
    _resolve(m, eqs)
    from nablaengine import engines
    m2 = copy.copy(m)
    for e, *_ in eqs:
        m2.eq_active0[e] = 0
        m2.eq_data[e, MARK_IDX] = MARK
    if m in engines._PREFER_FOREST:
        engines.prefer_forest(m2)
    elif m in engines._PREFER_TREE:
        engines._PREFER_TREE.add(m2)
    return m2


def project(m, qpos, qvel=None):
    """The coupling on numpy states (..., nq) / (..., nv) of an engine copy (or of the source model with
    PhysicsParams(mimic=True): its candidates), as the engine's projection: q_f = A_f + R_f q_l, v_f = R_f v_l."""
    tab = table(m) if enabled(m) else _resolve(m, candidates(m))
    q = np.array(qpos, copy=True)
    v = None if qvel is None else np.array(qvel, copy=True)
    for f, l, R, qf, ql, A in tab:
        q[..., qf] = A + R * q[..., ql]
        if v is not None:
            v[..., f] = R * v[..., l]
    return q if v is None else (q, v)


def check_build(m, terrain=None, bam=None, surrogate=False, contact_grad=False, rollout=False, src=None):
    """ValueError for builds this mode does not take (nablaengine.compat names them too)."""
    import os
    bad = []
    if m.nv > 64:
        from nablaengine.forest_engine import nv128
        if nv128.hsparse(m) or nv128.storage(m)["lh"]:
            bad.append("nv128's sparse Newton factor (more than 64 dofs: $DK_NV128_HCHOL=dense)")
    if int(m.opt.noslip_iterations) > 0:
        bad.append("noslip")
    from nablaengine.forest_engine import diagexact
    if diagexact.enabled(m):
        bad.append("diagexact")
    if surrogate:
        bad.append("contact_surrogate")
    if contact_grad:
        bad.append("contact_grad")
    if rollout:
        bad.append("the forward-only rollout")
    if (os.environ.get("DK_FOREST_FUSED") or "0").strip() == "1":
        bad.append("$DK_FOREST_FUSED=1")
    if (os.environ.get("DK_FOREST_LATENCY") or "0").strip() == "1":
        bad.append("$DK_FOREST_LATENCY=1")
    if (os.environ.get("DK_CONTACT_REFRESH") or "1").strip() not in ("", "1"):
        bad.append("$DK_CONTACT_REFRESH > 1")
    if (os.environ.get("DK_FOREST_TREE_CHOL") or "0").strip() != "0":
        bad.append("$DK_FOREST_TREE_CHOL")
    if src is not None and "DK_ADJ_DEBUG" in src and "#define DK_ADJ_DEBUG" in src:
        bad.append("the debug adjoint")
    if bad:
        raise ValueError(f"{_NAME}: not with " + ", ".join(bad))


def _f(x):
    return repr(float(np.float32(x))) + "f"


def device(m):
    """The coupling's device functions for the engine copy m (generated: the table as constants)."""
    tab = table(m)
    leads = sorted({l for _, l, *_ in tab})
    fol = {l: [(f, R) for f, l2, R, *_ in tab if l2 == l] for l in leads}
    nl, nf = len(leads), len(tab)
    fold = "".join(f"    if (lane == {j}) v[{l}] += {' + '.join(f'{_f(R)} * v[{f}]' for f, R in fol[l])};\n"
                   for j, l in enumerate(leads))
    zero = "".join(f"    if (lane == {j}) v[{f}] = 0.f;\n" for j, (f, *_) in enumerate(tab))
    unfold = "".join(f"    if (lane == {j}) v[{f}] = {_f(R)} * v[{l}];\n" for j, (f, l, R, *_) in enumerate(tab))
    proj = "".join(f"    if (lane == {j}) {{ q[{qf}] = {_f(A)} + {_f(R)} * q[{ql}]; v[{f}] = {_f(R)} * v[{l}]; }}\n"
                   for j, (f, l, R, qf, ql, A) in enumerate(tab))
    qlead = {}
    for f, l, R, qf, ql, A in tab:
        qlead.setdefault(ql, []).append((qf, R))
    vjp = "".join(f"    if (lane == {j}) {{ q[{ql}] += {' + '.join(f'{_f(R)} * q[{qf}]' for qf, R in qlead[ql])}; "
                  f"v[{l}] += {' + '.join(f'{_f(R)} * v[{f}]' for f, R in fol[l])}; }}\n"
                  for j, (l, ql) in enumerate(sorted({(l, ql) for f, l, R, qf, ql, A in tab})))
    vzero = "".join(f"    if (lane == {j}) {{ q[{qf}] = 0.f; v[{f}] = 0.f; }}\n" for j, (f, l, R, qf, ql, A) in enumerate(tab))
    mat = "".join(f"  mimic_fold_one(A, {f}, {l}, {_f(R)}, lane);\n" for f, l, R, *_ in tab)
    if nl > 32 or nf > 32:
        raise ValueError(f"{_NAME}: more than 32 leaders or followers (not implemented)")
    return f"""
// fixed-ratio mimic joints (forest_engine.mimic, PhysicsParams(mimic=True)): {nf} follower dofs of {nl} leaders; v: an
// NV vector in shared memory, A: a packed lower triangle (shared or global); one lane per leader / follower
#define MIMIC_NF {nf}
#define MIMIC_NL {nl}
__device__ __noinline__ void mimic_fold(float* v, int lane) {{  // v <- T' v (follower entries 0)
  __syncwarp();
{fold}  __syncwarp();
{zero}  __syncwarp();
}}
__device__ __noinline__ void mimic_unfold(float* v, int lane) {{  // x_f = R_f x_l
  __syncwarp();
{unfold}  __syncwarp();
}}
__device__ __noinline__ void mimic_project(float* q, float* v, int lane) {{  // the state onto the coupling
  __syncwarp();
{proj}  __syncwarp();
}}
__device__ __noinline__ void mimic_project_vjp(float* q, float* v, int lane) {{  // mimic_project's VJP, in place
  __syncwarp();
{vjp}  __syncwarp();
{vzero}  __syncwarp();
}}
// one follower f of leader l (ratio R) folded into A: row / column l += R row / column f, A_ll += R (2 A_lf + R A_ff),
// then row / column f the identity's (followers one after the other: each leader is a root leader, so a later
// follower of the same leader sees the earlier one's terms in row l)
__device__ __noinline__ void mimic_fold_one(float* A, int f, int l, float R, int lane) {{
  __syncwarp();
  for (int k = lane; k < NV; k += 32)
    if (k != l && k != f) A[k >= l ? TRI(k, l) : TRI(l, k)] += R * A[k >= f ? TRI(k, f) : TRI(f, k)];
  if (lane == 0) A[TRI(l, l)] += R * (2.f * A[l >= f ? TRI(l, f) : TRI(f, l)] + R * A[TRI(f, f)]);
  __syncwarp();
  for (int k = lane; k < NV; k += 32) A[k >= f ? TRI(k, f) : TRI(f, k)] = k == f ? 1.f : 0.f;
}}
__device__ __noinline__ void mimic_fold_mat(float* A, int lane) {{  // A <- T' A T (follower rows the identity's)
{mat}  __syncwarp();
}}
"""


FWD_ANCHOR = "// constraint forces at the current jar, J^T f into tmp and grad = M qacc - qfrc_smooth - J^T f; returns |grad|"
EDITS = (
    ("  if (warp == 0) {\n  if (rec) {  // tape: the substep's input state\n",
     "  if (warp == 0) {\n  mimic_project(s.qpos, s.qvel, lane);  // (forest_engine.mimic)\n"
     "  if (rec) {  // tape: the substep's input state\n"),
    ("  const float scale = 1.f / (c_sopt[1] * NV), tol = c_sopt[2];\n  refresh(s, lane);\n",
     "  const float scale = 1.f / (c_sopt[1] * NV), tol = c_sopt[2];\n"
     "  mimic_unfold(s.qacc, lane);  // (forest_engine.mimic: the warm start on the coupling)\n  refresh(s, lane);\n"),
    ("  for (int i = lane; i < NV; i += 32) { float g = s.Ma[i] - s.qsm[i] - s.tmp[i]; s.grad[i] = g; gn += g * g; }\n"
     "  __syncwarp();\n",
     "  for (int i = lane; i < NV; i += 32) s.grad[i] = s.Ma[i] - s.qsm[i] - s.tmp[i];\n"
     "  mimic_fold(s.grad, lane);  // (forest_engine.mimic)\n"
     "  for (int i = lane; i < NV; i += 32) { float g = s.grad[i]; gn += g * g; }\n"
     "  __syncwarp();\n"),
    ("      hessian(s, ncon, world, grp, lane);\n",
     "      hessian(s, ncon, world, grp, lane);\n      mimic_fold_mat(s.L, lane);  // (forest_engine.mimic)\n"),
    ("    PROF(8);\n    if (refact) break;",
     "    mimic_unfold(s.p, lane);  // (forest_engine.mimic)\n    PROF(8);\n    if (refact) break;"),
    ("  CHOL_M_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);\n",
     "  mimic_fold_mat(s.L, lane);  // (forest_engine.mimic)\n  mimic_fold(s.tmp, lane);\n"
     "  CHOL_M_SOLVE(s.L, s.L, s.tmp, lane, s.cbuf);\n  mimic_unfold(s.tmp, lane);\n"),
    ("  for (int i = lane; i < NV; i += 32) s.qvel[i] += h * s.tmp[i];\n",
     "  mimic_project(s.qpos, s.qvel, lane);  // (forest_engine.mimic)\n"
     "  for (int i = lane; i < NV; i += 32) s.qvel[i] += h * s.tmp[i];\n"),
    ("  for (int i = lane; i < NV; i += 32) s.y[i] = s.abar[i];\n",
     "  for (int i = lane; i < NV; i += 32) s.y[i] = s.abar[i];\n  mimic_fold(s.y, lane);  // (forest_engine.mimic)\n"),
    ("  for (int i = lane; i < NV; i += 32) {  // Q = M + h (kv + damping)",
     "  mimic_unfold(s.y, lane);  // (forest_engine.mimic)\n  for (int i = lane; i < NV; i += 32) {  // Q = M + h (kv + damping)"),
    ("    for (int k = 0; k < 4; k++) s.qbar[qa + 3 + k] -= 2.f * t[k];\n  }\n  __syncwarp();\n}\n",
     "    for (int k = 0; k < 4; k++) s.qbar[qa + 3 + k] -= 2.f * t[k];\n  }\n  __syncwarp();\n"
     "  mimic_project_vjp(s.qbar, s.vbar, lane);  // (forest_engine.mimic)\n}\n"),
)


QSM = "  for (int i = lane; i < NV; i += 32) s.qacc0[i] = s.qsm[i];\n  __syncwarp();\n"
HAND = "  float M[NTRI], qsm[NV], qacc0[NV];\n"
SIMP = "  float* M;  // in Hand (the stores of the CRB, the loads of qacc_smooth's factorization)\n"
PTR = "s.M = g.M; s.con_dist = g.con_dist;"
MBUF = """// the folded M's buffer (forest_engine.mimic): Hand::Mf through SimP's pointer where k_pre's L is a compact factor,
// else the state's L (a packed triangle until the factorization writes it)
template <class S> __device__ __forceinline__ auto mimic_mbuf_(S& s, int) -> decltype(s.Mf) { return s.Mf; }
template <class S> __device__ __forceinline__ float* mimic_mbuf_(S& s, long) { return s.L; }
#define MIMIC_MBUF(s) mimic_mbuf_(s, 0)
"""


def _smooth(src):
    i = src.index(QSM) + len(QSM)
    j = src.index("\n", i) + 1
    call = src[i:j]
    if "(s.M, " not in call or "s.qacc0" not in call:
        raise RuntimeError(f"forest_engine.mimic: qacc_smooth's factor call {call!r}")
    new = ("  {  // (forest_engine.mimic: the folded M)\n    float* mf = MIMIC_MBUF(s);\n"
           "    for (int i = lane; i < NTRI; i += 32) mf[i] = s.M[i];\n    mimic_fold_mat(mf, lane);\n  }\n"
           "  mimic_fold(s.qacc0, lane);\n" + call.replace("(s.M, ", "(MIMIC_MBUF(s), ", 1)
           + "  mimic_unfold(s.qacc0, lane);\n")
    return src[:i] + new + src[j:]


def use_mf(m):
    """qacc_smooth's folded M in Hand::Mf (global): where k_pre's L holds the factor in a compact form (more than 64
    dofs, nv128's tree storage); else in SimP's L (shared memory, a packed triangle until the factorization)."""
    if m.nv <= 64:
        return False
    from nablaengine.forest_engine import nv128
    return bool(nv128.storage(m)["lq"])


def host(text, m):
    """host.KERNEL with k_pre's pointer to Hand::Mf (unchanged without mimics, or with the folded M in SimP's L)."""
    if not enabled(m) or not use_mf(m):
        return text
    if text.count(PTR) < 1:
        raise RuntimeError("forest_engine.mimic: k_pre's Hand pointers")
    return text.replace(PTR, "s.M = g.M; s.Mf = g.Mf; s.con_dist = g.con_dist;")


def _after_line(src, anchor, ins):
    if src.count(anchor) != 1:
        raise RuntimeError(f"forest_engine.mimic: anchor found {src.count(anchor)} times: {anchor[:80]!r}")
    i = src.index(anchor) + len(anchor)
    j = src.index("\n", i) + 1
    return src[:j] + ins + src[j:]


def apply(src, m):
    """The forward and adjoint text of an engine copy with mimics (unchanged without)."""
    if not enabled(m):
        return src
    check_build(m, src=src)
    for a in ((QSM, HAND, SIMP) if use_mf(m) else (QSM,)):
        if src.count(a) != 1:
            raise RuntimeError(f"forest_engine.mimic: anchor found {src.count(a)} times: {a[:80]!r}")
    src = _smooth(src)
    if use_mf(m):
        src = src.replace(HAND, HAND + "  float Mf[NTRI];  // (forest_engine.mimic: the folded M, qacc_smooth's factor input)\n")
        src = src.replace(SIMP, SIMP + "  float* Mf;  // (forest_engine.mimic) Hand::Mf\n")
    src = _after_line(src, "  for (int i = lane; i < NV; i += 32) s.lam[i] = s.abar[i];\n",
                      "  mimic_unfold(s.lam, lane);  // (forest_engine.mimic)\n")
    src = src.replace("  for (int i = lane; i < NV; i += 32) s.lam[i] = s.abar[i];\n",
                      "  for (int i = lane; i < NV; i += 32) s.lam[i] = s.abar[i];\n  mimic_fold(s.lam, lane);  // (forest_engine.mimic)\n")
    for a, b in EDITS:
        n = src.count(a)
        if n != 1:
            raise RuntimeError(f"forest_engine.mimic: anchor found {n} times: {a[:80]!r}")
        src = src.replace(a, b)
    if src.count(FWD_ANCHOR) != 1:
        raise RuntimeError("forest_engine.mimic: the device functions' anchor")
    return src.replace(FWD_ANCHOR, device(m) + MBUF + FWD_ANCHOR)
