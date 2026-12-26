"""The exact constraint diagonal (MuJoCo's mjENBL_DIAGEXACT) on the forest engine: forward and adjoint.

MuJoCo regularizes every constraint row with R = (1 - imp) / imp * diagA. By default diagA is an approximation from the
invweight0 constants (body_invweight0 / dof_invweight0, computed by mj_setConst at qpos0; the engine's c_binvw /
c_dinvw). With the enable flag mjENBL_DIAGEXACT, MuJoCo 3.17 (engine_core_constraint.c: mj_projectConstraint,
mj_makeYNumeric, mj_makeImpedance; github.com/google-deepmind/mujoco, Apache License 2.0; reimplemented here, no code
copied) uses the exact diagonal diagA_i = J_i M^-1 J_i' at the current state, M the mass matrix with armature (the
factor of mj_factorM; implicitfast's M + h kv is not involved), and then runs mj_makeImpedance unchanged:"""
import re

import mujoco
import numpy as np

FLAG = int(mujoco.mjtEnableBit.mjENBL_DIAGEXACT)


def enabled(m):
    """True when model m asks for the exact diagonal (opt.enableflags & mjENBL_DIAGEXACT)."""
    return bool(int(m.opt.enableflags) & FLAG)


def model_with_flag(m, params):
    """m, or a copy with mjENBL_DIAGEXACT set when params (a PhysicsParams or None) asks for it (params.diagexact)."""
    if params is None or not getattr(params, "diagexact", False) or enabled(m):
        return m
    import copy
    from nablaengine import engines
    m2 = copy.copy(m)
    m2.opt.enableflags = int(m2.opt.enableflags) | FLAG
    if m in engines._PREFER_FOREST:
        engines.prefer_forest(m2)
    elif m in engines._PREFER_TREE:
        engines._PREFER_TREE.add(m2)
    return m2


def model_without_flag(m):
    """m, or a copy without mjENBL_DIAGEXACT (the query libraries: they build no constraint rows, the flag has no
    effect there)."""
    if not enabled(m):
        return m
    import copy
    from nablaengine import engines
    m2 = copy.copy(m)
    m2.opt.enableflags = int(m2.opt.enableflags) & ~FLAG
    if m in engines._PREFER_FOREST:
        engines.prefer_forest(m2)
    return m2


def problems(m):
    """Reasons the forest engine's exact-diagonal mode does not take model m (empty: supported, or the mode off)."""
    if not enabled(m):
        return []
    from nablaengine.forest_engine import step
    from nablaengine.model import invweight as _invw
    out = []
    if m.npair and bool((np.asarray(m.pair_dim) > 4).any()):
        out.append("condim 6 contact pairs (the forest engine has none)")
    from nablaengine.forest_engine import equality as EQ, tendon as TN
    if EQ.connects(m):
        out.append("connect equalities (the engine's 3 rows share one D; the exact diagonal gives each row its own)")
    if m.ntendon and TN.applies(m) and TN.spatial_build(m):
        out.append("spatial tendons (their J is per world: the exact diagonal's J term for it is not implemented)")
    if m.nbody > 32:
        out.append("more than 31 bodies")
    if m.nv > 64:
        out.append("more than 64 dofs")
    if int(m.opt.noslip_iterations) > 0:
        out.append("noslip")
    if m.npair and bool((np.asarray(m.pair_margin) != 0).any()):
        out.append("contact margins")
    if float(m.opt.density) > 0 or float(m.opt.viscosity) > 0:
        out.append("fluid forces")
    if step.fixture_groups(m):
        out.append("per-world fixtures")
    if _invw.table(m, step.collision_geoms(m)) is not None:
        out.append("per-geom contact inverse weights (nablaengine_geom_invweight: they set only the approximation this "
                   "mode replaces)")
    if step.has_defer(m):
        out.append("the split forward's deferred convex pairs (meshes, $DK_DEFER_BOX)")
    return out


def check(m):
    p = problems(m)
    if p:
        raise ValueError("diagexact (mjENBL_DIAGEXACT / PhysicsParams(diagexact=True)) on the forest engine: "
                         "not supported for this model: " + "; ".join(p))


def xrows(m):
    """The counts of the other rows with an exact diagonal: dict(nj (joint equalities), nc (connects), nt (tendon
    equalities), nf (tendon frictionloss rows), nl (limited tendons: 2 slots each)); their tape / Adj slots after the
    dofs' are the equality rows in row order (NEQR = nj + 3 nc + nt + nf), then 2 per limited tendon (lower, upper)."""
    from nablaengine.forest_engine import equality as EQ, tendon as TN
    ten = bool(m.ntendon) and TN.applies(m)
    return dict(nj=len(EQ.rows(m)), nc=len(EQ.connects(m)), nt=len(TN.tendon_eqs(m)) if ten else 0,
                nf=len(TN.friction(m)) if ten else 0, nl=len(TN.limited(m)) if ten else 0)


def nxrows(m):
    x = xrows(m)
    return x["nj"] + 3 * x["nc"] + x["nt"] + x["nf"] + 2 * x["nl"]


def tape_fields(m):
    """tape.py's fields of a diagexact build (after the record's other blocks)."""
    nx = nxrows(m)
    return (("dx_iw", "OFF_DXIW", lambda nq, nv, ntri, nc, nef: nc + nv + nx),
            (None, None, 32),
            ("dx_LM", "OFF_DXLM", lambda nq, nv, ntri, nc, nef: ntri),
            (None, None, 32))


def check_build(params=None, terrain=None, bam=None, surrogate=False, motor=None, src=None):
    """ValueError for build options this mode does not take (the compat table names them too)."""
    bad = []
    if terrain is not None:
        bad.append("terrain")
    if bam is not None:
        bad.append("the BAM servo model")
    if surrogate:
        bad.append("contact_surrogate")
    if params:
        inv = getattr(params, "invweight0", "model")
        if inv != "model":
            bad.append(f"invweight0={inv!r} (it sets only the approximation this mode replaces)")
    if src is not None:
        if "CC_REC_PARAM" in src:
            bad.append("the cooperative convex contact VJP (forest_engine.ccd_coop)")
    if bad:
        raise ValueError("diagexact (mjENBL_DIAGEXACT / PhysicsParams(diagexact=True)): not with " + ", ".join(bad))


FWD_DEVICE = r"""
// diagexact (forest_engine.diagexact): a row's exact diagonal A = b' M^-1 b = |L^-1 b|^2 (L = chol(M), packed, in
// s.dxL), on the calling lane by forward substitution. A dof row: b = e_i
__device__ __forceinline__ float dx_quad_dof(const float* L, int i) {
  float z[NV], acc = 0.f;
  for (int k = i; k < NV; k++) {
    float u = k == i ? 1.f : 0.f;
    for (int j = i; j < k; j++) u -= L[TRI(k, j)] * z[j];
    u /= L[TRI(k, k)];
    z[k] = u;
    acc += u * u;
  }
  return acc;
}

// a row's exact diagonal for a dense J row z (destroyed)
__device__ __forceinline__ float dx_quad_vec(const float* L, float* z) {
  float acc = 0.f;
  for (int k = 0; k < NV; k++) {
    float u = z[k];
    for (int j = 0; j < k; j++) u -= L[TRI(k, j)] * z[j];
    u /= L[TRI(k, k)];
    z[k] = u;
    acc += u * u;
  }
  return acc;
}

// a contact's inverse weight with the exact diagonal (MuJoCo's mj_makeImpedance with mjENBL_DIAGEXACT): b = the
// first row J_n + mu J_t1 (pyramid, condim 3 / 4; R = 2 mu^2 R0 / impratio of that edge's R0) or J_n (condim 1, and
// the elliptic cone, whose other rows' R follow from the normal row's)
template <class S>
__device__ float dx_con_iw(S& s, int c, int pr, float mu) {
  const float* L = s.dxL;
  const bool tri = !DX_ELL && PDIM(pr) >= 3;  // (elliptic: the normal row's own diagonal)
  float z[NV], acc = 0.f;
  for (int k = 0; k < NV; k++) z[k] = 0.f;
  const int nd = s.con_nd[c];
  int k0 = NV;
  for (int k = 0; k < nd; k++) {
    const int i = s.con_dof[c][k];
    z[i] = tri ? s.con_J[c][0][k] + mu * s.con_J[c][1][k] : s.con_J[c][0][k];
    k0 = min(k0, i);
  }
  for (int k = k0; k < NV; k++) {
    float u = z[k];
    for (int j = k0; j < k; j++) u -= L[TRI(k, j)] * z[j];
    u /= L[TRI(k, k)];
    z[k] = u;
    acc += u * u;
  }
  return tri ? 2.f * mu * mu * acc / c_sopt[0] : acc;
}

"""
FWD_ANCHOR = "template <int PHASE = 0, class S>\n__device__ void substep_pre("
SIM_L = "  float M[NTRI], L[NTRI];  // mass matrix and Cholesky scratch, packed lower triangles TRI(i, j)\n"
SIMP_M = "  float* M;  // in Hand (the stores of the CRB, the loads of qacc_smooth's factorization)\n"
DXL_DECL = "  float dxL[NTRI];  // chol(M) for the rows' exact diagonal (forest_engine.diagexact)\n"
CHOL_SMOOTH = "  CHOL_M_SOLVE(s.M, s.L, s.qacc0, lane, s.cbuf);\n"
CHOL_SMOOTH_NEW = (CHOL_SMOOTH + "  __syncwarp();\n"
                   "  for (int e = lane; e < NTRI; e += 32) s.dxL[e] = s.L[e];  // chol(M) (forest_engine.diagexact)\n"
                   "  if (rec) tape_put(rec + OFF_DXLM, s.L, NTRI, NTRI, lane);\n"
                   "  __syncwarp();\n")
IW_DOF = "        iw = c_dinvw[i];\n"
IW_DOF_NEW = "        iw = dx_quad_dof(s.dxL, i);  // the exact diagonal (forest_engine.diagexact)\n"
IW_CON = "        iw = contact_invw(pr, mu);\n"
IW_CON_ELL = "        iw = RADD(c_binvw[c_gbody[PG1(pr)]], c_binvw[c_gbody[PG2(pr)]]);  // elliptic: no pyramid scaling\n"
ADJ_IMP_ELL = "RADD(c_binvw[b1], c_binvw[b2]), ri);  // (elliptic invweight)\n"
IW_CON_NEW = "        iw = dx_con_iw(s, c, pr, mu);  // the exact diagonal (forest_engine.diagexact)\n"
IW_D = "      float D = efc_D(iw, imp);\n"
IW_D_NEW = IW_D + ("      if (rec) __stcs(rec + OFF_DXIW + (con ? c : dxs >= 0 ? dxs : MAXCON + i), iw);"
                   "  // (forest_engine.diagexact)\n")
IW_DECL = re.compile(r"^      float iw, pos = 0\.f, mu = 0\.f", re.M)
IW_DECL_NEW = "      int dxs = -1;  // an equality / tendon row's tape slot (forest_engine.diagexact)\n"
_XQ = "{ float dxz[NV]; for (int q = 0; q < NV; q++) dxz[q] = %s; iw = dx_quad_vec(s.dxL, dxz); dxs = MAXCON + NV + %s; }"
IW_X = (("iw = eq_invw(e);",
         _XQ % ("(q == c_eqd1[e] ? 1.f : 0.f) + (q == c_eqd2[e] ? eq_j2(s.qpos, e) : 0.f)", "e")),
        ("iw = c_etinvw[et];", _XQ % ("et_J(et, q, et_j2(s.qpos, et))", "e")),
        ("iw = c_tfinvw[f];", _XQ % ("c_tcd[NV * c_tft[f] + q]", "e")),
        ("iw = c_tlinvw[l];", _XQ % ("c_tcd[NV * c_tlt[l] + q]", "NEQR + 2 * l + side")))
JOBS = "  int ntri = 0, nquad = 0;\n  for (int j0 = 0; j0 < ndof + ncon; j0 += 32) {\n"
JOBS_NEW = ("  if (rec) {  // (forest_engine.diagexact: the tape's iw block, then the jobs' words)\n"
            "    for (int q = lane; q < OFF_DXLM - OFF_DXIW; q += 32) __stcs(rec + OFF_DXIW + q, 0.f);\n"
            "    __syncwarp();\n  }\n" + JOBS)

ADJ_STATE = "  int flags;  // union of the records' flags (tape.py), ADJ_ROWS_SKIPPED, ADJ_REPLAY_MISMATCH\n"
ADJ_STATE_NEW = ADJ_STATE + r"""  // diagexact (forest_engine.diagexact): the tape's iw (contacts, then dofs), the rows' A bar, chol(M); the
  // contacts' groups (body pairs lo < hi, at most DXNG) and per group Lambda = J_g M^-1 J_g' (21, packed), per contact
  // its row w (J0 = w' J_g); in the pass per group W = sum A bar w w', Y = M^-1 J_g', the sweeps' vectors (DXK at a
  // time), their twists and twist cotangents per body
  float dxiw[MAXCON + NV + DXNX], dxa[MAXCON + NV + DXNX], dxL[NTRI];
  float dxw[MAXCON][6], dxLam[DXNG][21], dxW6[36], dxYg[6][NV], dxX[DXK][NV], dxrd[NV];
  unsigned char dxgrp[MAXCON], dxglo[DXNG], dxghi[DXNG], dxlvl[32];
  int dxng;
  float dxT[DXK][NB][6], dxPQ[DXK][NB][6];
"""
ADJ_LOAD = "  for (int i = lane; i < MAXCON; i += 32) s.con[i] = __float_as_uint(__ldcs(rec + OFF_CON + i));\n"
ADJ_LOAD_NEW = ADJ_LOAD + (
    "  for (int i = lane; i < MAXCON + NV + DXNX; i += 32) { s.dxiw[i] = __ldcs(rec + OFF_DXIW + i); s.dxa[i] = 0.f; }"
    "  // (forest_engine.diagexact)\n"
    "  for (int e = lane; e < NTRI; e += 32) s.dxL[e] = __ldcs(rec + OFF_DXLM + e);\n"
    "  __syncwarp();\n"
    "  for (int i = lane; i < NV; i += 32) s.dxrd[i] = 1.f / s.dxL[TRI(i, i)];\n")
ADJ_HELPERS_ANCHOR = "// kbimp_d and efc_D_d of one row in a single non-inlined copy"
ADJ_HELPERS = r"""// diagexact (forest_engine.diagexact): A bar of row slot (contact c, or MAXCON + dof) += g_D dD/dA, g_D = dPsi/dD of
// the row, D = imp / ((1 - imp) iw), iw = kap A: dD/dA = -D kap / iw (0 where D's floor acts, as efc_D_d)
__device__ __forceinline__ void dx_add(Adj& s, int slot, float gD, float D, float iw, float imp, float kap) {
  const float R = iw * (1.f - imp) / imp;
  if (R > 1e-15f) s.dxa[slot] -= gD * D * kap / iw;
}

// a contact's g_D = sum over its quadratic-zone rows e of x_e (u_e . V_lam), x_e = u_e . (V_a + b V_v) + k imp d (the
// rows of contact_psi_vjp)
__device__ __forceinline__ float dx_contact_gD(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                               float mu, int dim, unsigned zone, float g, float b) {
  float vf[3], af[3], lf[3], gd = 0.f;
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl); }
  for (int e = 0; e < 4; e++) {
    if (!((zone >> e) & 1u) || (e > 0 && dim < 3)) continue;
    const int t = 1 + (e >> 1);
    const float sm = (e & 1) ? -mu : mu;
    float uv = vf[0], ua = af[0], ul = lf[0];
    if (dim >= 3) { uv += sm * vf[t]; ua += sm * af[t]; ul += sm * lf[t]; }
    gd += (ua + g + b * uv) * ul;
  }
  return gd;
}

// the contact's y = M^-1 J0' (J0 = u0' J_p, J_p the contact point's relative Jacobian on the support) on the calling
// lane, from the tape's chol(M); returns J_p y (V) and its angular part (O). The fallback of a contact beyond DXNG groups
__device__ void dx_con_motion(const Adj& s, int b1, int b2, const float* p, const float* u0, float* V, float* O) {
  float y[NV];
  for (int i = 0; i < NV; i++) y[i] = 0.f;
  const unsigned m1 = c_ancmask[b1], m2 = c_ancmask[b2];
  int k0 = NV;
  for (int pass = 0; pass < 2; pass++) {
    if (pass == 1) {  // y = L^-T L^-1 J0'
      for (int k = k0; k < NV; k++) {
        float u = y[k];
        for (int j = k0; j < k; j++) u -= s.dxL[TRI(k, j)] * y[j];
        y[k] = u * s.dxrd[k];
      }
      for (int k = NV - 1; k >= 0; k--) {
        float u = y[k];
        for (int j = k + 1; j < NV; j++) u -= s.dxL[TRI(j, k)] * y[j];
        y[k] = u * s.dxrd[k];
      }
      for (int k = 0; k < 3; k++) { V[k] = 0.f; O[k] = 0.f; }
    }
    unsigned hb = (m1 ^ m2) & ~1u;
    while (hb) {
      const int bi = __ffs(hb) - 1;
      hb &= hb - 1u;
      const float sg = (m2 >> bi) & 1u ? 1.f : -1.f;
      const int jt = JT_OF(bi), d0 = c_dadr[bi];
      float r[3], col[3];
      for (int t = 0; t < 3; t++) r[t] = p[t] - s.X[bi][t];
      k0 = min(k0, d0);
      if (jt == JFREE) {
        for (int t = 0; t < 3; t++) {
          if (pass == 0) y[d0 + t] = sg * u0[t];
          else V[t] += sg * y[d0 + t];
        }
        for (int e = 0; e < 3; e++) {
          const float ek[3] = {e == 0 ? 1.f : 0.f, e == 1 ? 1.f : 0.f, e == 2 ? 1.f : 0.f};
          float z[3];
          qrot(s.Q[bi], ek, z);
          cross(z, r, col);
          if (pass == 0) y[d0 + 3 + e] = sg * dot3(u0, col);
          else for (int t = 0; t < 3; t++) { V[t] += sg * y[d0 + 3 + e] * col[t]; O[t] += sg * y[d0 + 3 + e] * z[t]; }
        }
      } else if (jt == JSLIDE) {
        if (pass == 0) y[d0] = sg * dot3(u0, s.z[bi]);
        else for (int t = 0; t < 3; t++) V[t] += sg * y[d0] * s.z[bi][t];
      } else {
        cross(s.z[bi], r, col);
        if (pass == 0) y[d0] = sg * dot3(u0, col);
        else for (int t = 0; t < 3; t++) { V[t] += sg * y[d0] * col[t]; O[t] += sg * y[d0] * s.z[bi][t]; }
      }
    }
  }
}

// Y's 6 vectors (in place): L^-1 (forward) and, with back, L^-T after it. Lanes 5 j .. 5 j + 4 hold vector j, DXR
// consecutive entries each; per step the pivot's owner scales it (s.dxrd: the diagonal's reciprocals) and one shuffle
// broadcasts it to its vector's lanes (lanes 30, 31 idle)
#define DXR ((NV + 4) / 5)
__device__ void dx_solve6(const Adj& s, float (*Y)[NV], bool back, int lane) {
  const float* L = s.dxL;
  const int j = lane < 30 ? lane / 5 : 5, blk = lane < 30 ? lane % 5 : 4, base = 5 * j, r0 = blk * DXR;
  const bool act = lane < 30;
  float y[DXR];
  __syncwarp();
#pragma unroll
  for (int t = 0; t < DXR; t++) y[t] = (act && r0 + t < NV) ? Y[j][r0 + t] : 0.f;
#pragma unroll 1
  for (int kb = 0; kb < 5; kb++) {
#pragma unroll
    for (int kk = 0; kk < DXR; kk++) {
      const int k = kb * DXR + kk;
      if (k >= NV) break;
      if (blk == kb) y[kk] *= s.dxrd[k];
      const float yk = __shfl_sync(0xffffffffu, y[kk], base + kb);
#pragma unroll
      for (int t = 0; t < DXR; t++) {
        const int r = r0 + t;
        if (r > k && r < NV) y[t] -= L[TRI(r, k)] * yk;
      }
    }
  }
  if (back) {
#pragma unroll 1
    for (int kb = 4; kb >= 0; kb--) {
#pragma unroll
      for (int kk = DXR - 1; kk >= 0; kk--) {
        const int k = kb * DXR + kk;
        if (k >= NV) continue;
        const int tk = TRI(k, 0);
        if (blk == kb) y[kk] *= s.dxrd[k];
        const float xk = __shfl_sync(0xffffffffu, y[kk], base + kb);
#pragma unroll
        for (int t = 0; t < DXR; t++) {
          const int r = r0 + t;
          if (r < k) y[t] -= L[tk + r] * xk;
        }
      }
    }
  }
  __syncwarp();
#pragma unroll
  for (int t = 0; t < DXR; t++)
    if (act && r0 + t < NV) Y[j][r0 + t] = y[t];
  __syncwarp();
}

// s.dxYg = J_g' of group g (row k: angular k < 3, linear about X_hi k >= 3), lanes over the bodies
__device__ void dx_fill_jg(Adj& s, int lo, int hi, int lane) {
  for (int q = lane; q < 6 * NV; q += 32) s.dxYg[q / NV][q % NV] = 0.f;
  __syncwarp();
  const unsigned mlo = c_ancmask[lo], mhi = c_ancmask[hi], sup = (mlo ^ mhi) & ~1u;
  const int bi = lane;
  if (bi >= 1 && bi < NB && ((sup >> bi) & 1u)) {
    const float sg = (mhi >> bi) & 1u ? 1.f : -1.f;
    const int t = JT_OF(bi), d0 = c_dadr[bi];
    float rr[3], v[3];
    for (int q = 0; q < 3; q++) rr[q] = s.X[hi][q] - s.X[bi][q];
    if (t == JFREE) {
      for (int k = 0; k < 3; k++) s.dxYg[3 + k][d0 + k] = sg;
      for (int e = 0; e < 3; e++) {
        const float ek[3] = {e == 0 ? 1.f : 0.f, e == 1 ? 1.f : 0.f, e == 2 ? 1.f : 0.f};
        float z[3];
        qrot(s.Q[bi], ek, z);
        cross(z, rr, v);
        for (int k = 0; k < 3; k++) { s.dxYg[k][d0 + 3 + e] = sg * z[k]; s.dxYg[3 + k][d0 + 3 + e] = sg * v[k]; }
      }
    } else if (t == JSLIDE) {
      for (int k = 0; k < 3; k++) s.dxYg[3 + k][d0] = sg * s.z[bi][k];
    } else {
      cross(s.z[bi], rr, v);
      for (int k = 0; k < 3; k++) { s.dxYg[k][d0] = sg * s.z[bi][k]; s.dxYg[3 + k][d0] = sg * v[k]; }
    }
  }
  __syncwarp();
}

// before the contacts' VJP (adj_contacts): the contacts' groups by body pair and per group Lambda = Z' Z, Z = L^-1 J_g'
__device__ void dx_prep(Adj& s, int ncon, int lane) {
  if (lane == 0) {
    int ng = 0;
    for (int c = 0; c < ncon; c++) {
      const int pair = s.con[c] & 0xFFFFu, b1 = c_gbody[PG1(pair)], b2 = c_gbody[PG2(pair)];
      const int lo = min(b1, b2), hi = max(b1, b2);
      int g = 0;
      while (g < ng && !(s.dxglo[g] == lo && s.dxghi[g] == hi)) g++;
      if (g == ng && ng < DXNG) { s.dxglo[g] = (unsigned char)lo; s.dxghi[g] = (unsigned char)hi; ng++; }
      s.dxgrp[c] = (unsigned char)(g < ng ? g : 255);
    }
    s.dxng = ng;
  }
  __syncwarp();
  const int ng = s.dxng;
#pragma unroll 1
  for (int g = 0; g < ng; g++) {
    dx_fill_jg(s, s.dxglo[g], s.dxghi[g], lane);
    dx_solve6(s, s.dxYg, false, lane);  // Z = L^-1 J_g'
    if (lane < 21) {
      int a = 0, k = lane;
      while (k > a) { k -= a + 1; a++; }  // (a, k), k <= a: lane = a (a + 1) / 2 + k
      float acc = 0.f;
      for (int i = 0; i < NV; i++) acc += s.dxYg[a][i] * s.dxYg[k][i];
      s.dxLam[g][lane] = acc;
    }
    __syncwarp();
  }
}

// a contact with A bar != 0 (adj_contact_one, its lane): the J term's dependence through the contact point and frame,
// 2 A bar u0 . d(J_p) y (p bar += 2 A bar u0 x O_y, n bar += 2 A bar V_y, t1 bar += 2 A bar mu V_y), added to the
// geometry VJP's cotangent; the row's w = ((p - X_hi) x u0, u0) in the group's orientation (lo -> hi) for
// adj_diagexact; with the foot friction input, D's mu derivative's exact part (d A0 / d mu = 2 t1 . V_y)
__device__ __forceinline__ void dx_contact_terms(Adj& s, int c, int pair, int b1, int b2, const float* p,
                                                 const float* fr, float mu, int dim, float* cot, float* pp) {
  const float ab = s.dxa[c];
  float u0[3], V[3], O[3], t[3];
  for (int k = 0; k < 3; k++) u0[k] = dim >= 3 && !DX_ELL ? fr[k] + mu * fr[3 + k] : fr[k];
  const int hi = max(b1, b2), g = s.dxgrp[c];
  const float sg = b2 > b1 ? 1.f : -1.f;
  float r[3], w[6];
  for (int k = 0; k < 3; k++) r[k] = p[k] - s.X[hi][k];
  cross(r, u0, w);
  for (int k = 0; k < 3; k++) { w[k] *= sg; w[3 + k] = sg * u0[k]; }
  for (int k = 0; k < 6; k++) s.dxw[c][k] = w[k];
  if (g < DXNG) {  // J_p y = sg (v_o + om x (p - X_hi), om), (om, v_o) = Lambda w
    float lw[6];
    for (int a = 0; a < 6; a++) {
      float acc = 0.f;
      for (int k = 0; k < 6; k++) acc += s.dxLam[g][a >= k ? a * (a + 1) / 2 + k : k * (k + 1) / 2 + a] * w[k];
      lw[a] = acc;
    }
    cross(lw, r, V);
    for (int k = 0; k < 3; k++) { V[k] = sg * (V[k] + lw[3 + k]); O[k] = sg * lw[k]; }
  } else {
    dx_con_motion(s, b1, b2, p, u0, V, O);
  }
  cross(u0, O, t);
  for (int k = 0; k < 3; k++) {
    cot[1 + k] += 2.f * ab * t[k];
    cot[4 + k] += 2.f * ab * V[k];
    if (dim >= 3 && !DX_ELL) cot[7 + k] += 2.f * ab * mu * V[k];
  }
#if defined(NPARAM) && !DX_ELL
  if (pp && PFOOT(pair) && dim >= 3) {
    const float A0 = s.dxiw[c] * c_sopt[0] / (2.f * mu * mu);
    pp[6] += ab * (2.f * dot3(fr + 3, V) - 2.f * mu * A0 / (1.f + mu * mu));
  }
#endif
}

"""
LIM_VJP = "        limit_row_vjp(sg, pos, s.a[i], s.v[i], s.lam[i], k, b, imp, dimp, D, dD, &pq, &pv);\n"
LIM_VJP_NEW = LIM_VJP + ("        dx_add(s, MAXCON + i, (sg * s.a[i] + k * imp * pos + b * (sg * s.v[i])) * sg * s.lam[i], D,"
                         " s.dxiw[MAXCON + i], imp, 1.f);  // (forest_engine.diagexact)\n")
FL_PV = "        s.Pv[i] += ri[4] * ri[1] * s.lam[i];\n"
FL_PV_NEW = FL_PV + ("        dx_add(s, MAXCON + i, (s.a[i] + ri[1] * s.v[i]) * s.lam[i], ri[4], s.dxiw[MAXCON + i], ri[2], 1.f);"
                     "  // (forest_engine.diagexact)\n")
FLP_PV = "        s.Pv[i] += D * b * lam;\n"
FLP_PV_NEW = FLP_PV + "        dx_add(s, MAXCON + i, x * lam, D, s.dxiw[MAXCON + i], imp, 1.f);  // (forest_engine.diagexact)\n"
_SL = "MAXCON + NV + "
ADJ_X = (("adj_equality", "pos, eq_invw(e), ri);", "pos, s.dxiw[" + _SL + "e], ri);"),
         ("adj_equality", "      const float sp = jl * (dD * x + D * (k * (imp + dimp * pos))), pv = D * b * jl;\n",
          "      const float sp = jl * (dD * x + D * (k * (imp + dimp * pos))), pv = D * b * jl;\n"
          "      dx_add(s, " + _SL + "e, x * jl, D, s.dxiw[" + _SL + "e], imp, 1.f);  // (forest_engine.diagexact)\n"),
         ("adj_tendon", "pos, c_etinvw[e], ri);", "pos, s.dxiw[" + _SL + "NEQJ + 3 * NEQC + e], ri);"),
         ("adj_tendon", "      const float sp = jl * (dD * x + D * (k * (imp + dimp * pos))), pv = D * b * jl;\n",
          "      const float sp = jl * (dD * x + D * (k * (imp + dimp * pos))), pv = D * b * jl;\n"
          "      dx_add(s, " + _SL + "NEQJ + 3 * NEQC + e, x * jl, D, s.dxiw[" + _SL + "NEQJ + 3 * NEQC + e], imp, 1.f);"
          "  // (forest_engine.diagexact)\n"),
         ("adj_tendon", "pos, c_tlinvw[l], ri);", "pos, s.dxiw[" + _SL + "NEQR + 2 * l + side], ri);"),
         ("adj_tendon", "        limit_row_vjp(sg, pos, ca, cv, cl, ri[0], ri[1], ri[2], ri[3], ri[4], ri[5], &pq, &pv);\n",
          "        limit_row_vjp(sg, pos, ca, cv, cl, ri[0], ri[1], ri[2], ri[3], ri[4], ri[5], &pq, &pv);\n"
          "        dx_add(s, " + _SL + "NEQR + 2 * l + side, (sg * ca + ri[0] * ri[2] * pos + ri[1] * (sg * cv)) * sg * cl,"
          " ri[4], s.dxiw[" + _SL + "NEQR + 2 * l + side], ri[2], 1.f);  // (forest_engine.diagexact)\n"),
         ("adj_tendon", "0.f, c_tfinvw[k], ri);", "0.f, s.dxiw[" + _SL + "NEQR - NTF + k], ri);"),
         ("adj_tendon", "        for (int q = 0; q < nd; q++) s.Pv[d[q]] += D * b * cl * c[q];\n",
          "        for (int q = 0; q < nd; q++) s.Pv[d[q]] += D * b * cl * c[q];\n"
          "      if (quad) dx_add(s, " + _SL + "NEQR - NTF + k, x * cl, D, s.dxiw[" + _SL + "NEQR - NTF + k], ri[2], 1.f);"
          "  // (forest_engine.diagexact)\n"))


def _xrow_device(m):
    x = xrows(m)
    nj, nc, nt, nf, nl = x["nj"], x["nc"], x["nt"], x["nf"], x["nl"]
    o = ["template <class Q>\n__device__ __forceinline__ float dx_xval(const Q& q, int r, int i) {\n"]
    if nj:
        o.append(f"  if (r < {nj}) return (i == c_eqd1[r] ? 1.f : 0.f) + (i == c_eqd2[r] ? eq_j2(q, r) : 0.f);\n")
    b = nj + 3 * nc
    if nt:
        o.append(f"  if (r >= {b} && r < {b + nt}) return et_J(r - {b}, i, et_j2(q, r - {b}));\n")
    b += nt
    if nf:
        o.append(f"  if (r >= {b} && r < {b + nf}) return c_tcd[NV * c_tft[r - {b}] + i];\n")
    b += nf
    if nl:
        o.append(f"  if (r >= {b}) return c_tcd[NV * c_tlt[(r - {b}) >> 1] + i];\n")
    o.append("  (void)q; (void)r; (void)i;\n  return 0.f;\n}\n")
    o.append("__device__ __forceinline__ void dx_xterm(Adj& s, int r, const float* y) {\n  const float ab = s.dxa[MAXCON + NV + r];\n")
    if nj:
        o.append(f"  if (r < {nj} && c_eqd2[r] >= 0) s.Pq[c_eqd2[r]] += 2.f * ab * eq_j2d(s.q, r) * y[c_eqd2[r]];\n")
    b = nj + 3 * nc
    if nt:
        o.append(f"  if (r >= {b} && r < {b + nt} && c_ett[2 * (r - {b}) + 1] >= 0) {{\n"
                 f"    const int e = r - {b}, t2 = c_ett[2 * e + 1];\n"
                 "    float cy = 0.f;\n    for (int i = 0; i < NV; i++) cy += c_tcd[NV * t2 + i] * y[i];\n"
                 "    const float g = 2.f * ab * et_j2d(s.q, e) * cy;\n"
                 "    for (int i = 0; i < NV; i++) s.Pq[i] += g * c_tcd[NV * t2 + i];\n  }\n")
    o.append("  (void)s; (void)r; (void)y; (void)ab;\n}\n")
    return "".join(o)


CON_PB = "  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n"
CON_PB_NEW = ("  if (zone)  // the row's A bar (forest_engine.diagexact)\n"
              "    dx_add(s, c, @GD@, D, s.dxiw[c], imp, dim >= 3 && !DX_ELL ? 2.f * mu * mu / c_sopt[0] : 1.f);\n"
              + CON_PB +
              "  if (s.dxa[c] != 0.f)  // the J term's contact point and frame part, the row's w (forest_engine.diagexact)\n"
              "    dx_contact_terms(s, c, pair, b1, b2, p, fr, mu, dim, cot@PP@);\n")
GD_PYR = "dx_contact_gD(Vv, Va, Vl, fr, mu, dim, zone, k * imp * d, b)"
VJP_REGION = re.compile(r"  float Wv\[3\], Wa\[3\], Wl\[3\], cot\[13\], fg\[12\];[^\n]*\n(?P<body>.*?)  cot\[1\] = cot\[2\] = "
                        r"cot\[3\] = 0\.f;\n", re.S)


def _gd_block(body):
    i = body.rindex("cot, cot + 4")
    i = body.index(");\n", i) + 3
    if body.startswith("#endif\n", i):
        i += 7
    body = body[:i]
    t = body.replace("float AWv[3], AWa[3], AWl[3];", "float dxt_A1[3], dxt_A2[3], dxt_A3[3];")
    t = t.replace("AWv, AWa, AWl", "dxt_A1, dxt_A2, dxt_A3")
    n = t.count("Wv, Wa, Wl, cot, cot + 4")
    if n < 1 or t.count(", D, dD, k, b, imp, dimp,") != n:
        raise RuntimeError("forest_engine.diagexact: adj_contact_one's contact VJP call not recognized")
    t = t.replace("Wv, Wa, Wl, cot, cot + 4", "dxt_v, dxt_a, dxt_l, dxt_c, dxt_c + 4")
    one, zero = t.replace(", D, dD, k,", ", D, 1.f, k,"), t.replace(", D, dD, k,", ", D, 0.f, k,")
    return ("  float dx_gd = 0.f;  // g_D = dPsi_c / dD: the VJP's d bar at dD = 1 minus at dD = 0 (forest_engine.diagexact)\n"
            "  if (zone) {\n    float dxt_v[3], dxt_a[3], dxt_l[3], dxt_c[13];\n    {\n" + one +
            "    }\n    dx_gd = dxt_c[0];\n    {\n" + zero + "    }\n    dx_gd -= dxt_c[0];\n  }\n")


CALL_A7 = "  adj_tree_up(s, s.lam, s.ny, lane);  // A7\n"
PREP = "  const int ncon = uniform_int(s.hdr & 255, 8), nlim = ((unsigned)s.hdr >> 18) & 63;\n"
PREP_NEW = PREP + "  dx_prep(s, ncon, lane);  // the contacts' groups and Lambda (forest_engine.diagexact)\n"
CALL_A7_NEW = ("#if DK_ADJ_STAGE >= 2\n  adj_diagexact(s, lane);  // the exact diagonal's terms (forest_engine.diagexact)\n"
               "#endif\n" + CALL_A7)
PASS_ANCHOR = "// one substep's VJP (A0-A8)"
PASS = r"""#if DK_ADJ_STAGE >= 2
// diagexact: sum_k c_k x_k' dM x_k for the DXK vectors x_k = X[k] (dof space) at once, as the residual's -y' M a~
// (adjoint.py) with a~ = x_k and the twist seed c_k x_k. The tree passes run one level at a time with the lanes over
// (body of the level, vector) pairs (lane = DXK slot + k): the twists down the tree (s.dxT: W, V per vector and body);
// then per body (lanes over the bodies, the vectors in turn) body_local_vjp with channel 1 and the lambda twist zero,
// the parameters' hooks and the armature (c_k x_ki^2); then the twist cotangents leaf to root, as P = bAL2 + c bWy and
// Q = bA2 + c bVy (the two channels propagate alike): their pose terms (z x z bar, r bar, the free root's rotation),
// summed over the vectors per body in a fixed order, into the bodies' local s.fb / s.tb
// a level's bodies in s.dxlvl (slot -> body) and their count, from the body lanes' depths
__device__ __forceinline__ int dx_level(Adj& s, int dep, int L, int lane) {
  const unsigned mask = __ballot_sync(0xffffffffu, dep == L);
  if (dep == L) s.dxlvl[__popc(mask & ((1u << lane) - 1u))] = (unsigned char)lane;
  __syncwarp();
  return __popc(mask);
}

__device__ void dx_sweep(Adj& s, const float (*X)[NV], const float* c, int lane) {
  static_assert(32 % DXK == 0, "DXK divides the warp");
  const bool body = lane >= 1 && lane < NB;
  const int dep = body ? c_depth[lane] : -1;
  constexpr int PER = 32 / DXK;  // bodies per round
  for (int q = lane; q < DXK * 6; q += 32) s.dxT[q / 6][0][q % 6] = 0.f;  // the world's twists
  __syncwarp();
  // the twists, root to leaves
#pragma unroll 1
  for (int L = 1; L <= MAXD; L++) {
    const int nl = dx_level(s, dep, L, lane);
#pragma unroll 1
    for (int r0 = 0; r0 < nl; r0 += PER) {
      const int slot = r0 + lane / DXK, k = lane % DXK;
      if (slot < nl) {
        const int b = s.dxlvl[slot], p = c_parent[b];
        float r[3];
        for (int t = 0; t < 3; t++) r[t] = s.X[b][t] - s.X[p][t];
        float* Tb = s.dxT[k][b];
        const float* Tp = s.dxT[k][p];
        adj_twist(b, s.Q[b], s.z[b], r, Tp, Tp + 3, X[k], X[k][c_dadr[b]], Tb, Tb + 3);
      }
    }
    __syncwarp();
  }
  // per body: the local cotangents
  if (body) {
    const int b = lane;
    float ip[@IPN@], T[3] = {0.f, 0.f, 0.f};
    body_ipos(b, s.com, ip);
    const float z3[3] = {0.f, 0.f, 0.f};
#pragma unroll 1
    for (int j = 0; j < DXK; j++) {
      const float cy = c[j];
      if (cy == 0.f) {  // (an unused slot of a partial batch: x = 0)
        for (int k = 0; k < 6; k++) s.dxPQ[j][b][k] = 0.f;
        continue;
      }
      float xw[3], xv[3], wy[3], vy[3], o0[3], o1[3], o2[3], o3[3], o4[3], tl[3], bAL2[3], bA2[3], bWy[3], bVy[3];
      for (int k = 0; k < 3; k++) {
        xw[k] = s.dxT[j][b][k]; xv[k] = s.dxT[j][b][3 + k]; wy[k] = cy * xw[k]; vy[k] = cy * xv[k];
      }
      body_local_vjp(b, s.Q[b], ip, z3, z3, z3, xw, xv, z3, z3, wy, vy, o0, o1, o2, bAL2, bA2, o3, o4, bWy, bVy, tl);
      for (int k = 0; k < 3; k++) {
        T[k] += tl[k];
        s.dxPQ[j][b][k] = bAL2[k] + cy * bWy[k];
        s.dxPQ[j][b][3 + k] = bA2[k] + cy * bVy[k];
      }
@PARAM_HOOKS@    }
    for (int k = 0; k < 3; k++) s.tb[b][k] += T[k];
  }
#ifdef NPARAM
  if (PW_ARM >= 0)  // the armature: d(x' M x) / d arm_i = x_i^2 (the gradient is -P)
    for (int i = lane; i < NV; i += 32) {
      float g = 0.f;
      for (int j = 0; j < DXK; j++) g += c[j] * X[j][i] * X[j][i];
      s.gpw[(PW_ARM >= 0 ? PW_ARM : 0) + i] -= g;
    }
#endif
  __syncwarp();
  // the twist cotangents, leaves to root: r bar into V's slot of s.dxT, the rotation term z x z bar (or the free
  // root's W x P) into W's slot once the body's children are done with it
#pragma unroll 1
  for (int L = MAXD; L >= 1; L--) {
    const int nl = dx_level(s, dep, L, lane);
#pragma unroll 1
    for (int r0 = 0; r0 < nl; r0 += PER) {
      const int slot = r0 + lane / DXK, k = lane % DXK;
      if (slot < nl) {
        const int b = s.dxlvl[slot], p = c_parent[b], jt = JT_OF(b);
        float P[3], Q[3], t[3], rbv[3] = {0.f, 0.f, 0.f};
        for (int q = 0; q < 3; q++) { P[q] = s.dxPQ[k][b][q]; Q[q] = s.dxPQ[k][b][3 + q]; }
        for (int i = 0; i < c_nchild[b]; i++) {
          const int ch = c_child[NCH * b + i];
          float rr[3];
          for (int q = 0; q < 3; q++) rr[q] = s.X[ch][q] - s.X[b][q];
          cross(rr, s.dxPQ[k][ch] + 3, t);
          for (int q = 0; q < 3; q++) { P[q] += s.dxPQ[k][ch][q] + t[q]; Q[q] += s.dxPQ[k][ch][3 + q]; }
        }
        if (jt != JFREE) {
          const float xi = X[k][c_dadr[b]];
          float zb[3];
          for (int q = 0; q < 3; q++) zb[q] = xi * (jt == JSLIDE ? Q[q] : P[q]);
          cross(Q, s.dxT[k][p], rbv);
          cross(s.z[b], zb, t);
        } else {
          cross(s.dxT[k][b], P, t);
        }
        for (int q = 0; q < 3; q++) {
          s.dxPQ[k][b][q] = P[q]; s.dxPQ[k][b][3 + q] = Q[q];
          s.dxT[k][b][q] = t[q]; s.dxT[k][b][3 + q] = rbv[q];
        }
      }
    }
    __syncwarp();
  }
  if (body) {  // the vectors' pose terms, in a fixed order: tau bar += z x z bar, f bar += r bar - the children's r bar
    const int b = lane;
    float F[3] = {0.f, 0.f, 0.f}, T[3] = {0.f, 0.f, 0.f};
    for (int j = 0; j < DXK; j++) {
      for (int q = 0; q < 3; q++) { T[q] += s.dxT[j][b][q]; F[q] += s.dxT[j][b][3 + q]; }
      for (int i = 0; i < c_nchild[b]; i++) {
        const int ch = c_child[NCH * b + i];
        for (int q = 0; q < 3; q++) F[q] -= s.dxT[j][ch][3 + q];
      }
    }
    for (int q = 0; q < 3; q++) { s.fb[b][q] += F[q]; s.tb[b][q] += T[q]; }
  }
  __syncwarp();
}

// the vectors X[0 .. n - 1] (n <= DXK) with weights c through one dx_sweep<DXK> (the rows n .. DXK - 1 zeroed, weight 0)
__device__ __forceinline__ void dx_flush(Adj& s, float (*X)[NV], float* c, int n, int lane) {
  for (int q = lane; q < (DXK - n) * NV; q += 32) X[n + q / NV][q % NV] = 0.f;
  for (int j = n; j < DXK; j++) c[j] = 0.f;
  __syncwarp();
  dx_sweep(s, X, c, lane);
}

// diagexact (forest_engine.diagexact, module docstring): the terms A bar (2 y' dJ0' - y' dM y) of the rows with A bar
// != 0 into the bodies' local pose cotangents s.fb / s.tb and the parameters' cotangents, between adj_contacts and A7.
// The contacts by group (dx_prep; a contact beyond DXNG groups alone): with J_g the pair's relative spatial Jacobian
// about X_hi and a row's w (J0 = w' J_g; adj_contact_one added the point / frame part), Y = M^-1 J_g' (6 solves at
// once) and W = sum A bar w w' give the J term's column part (G_i = 2 sg_i W_u Y_i, H_i = 2 sg_i W_m Y_i per support
// dof) and the M term per row (y = Y w, DXK rows a sweep). The dof rows (limits, frictionloss): y = M^-1 e_i, 6
// solves at once, DXK rows a sweep
__device__ __noinline__ void adj_diagexact(Adj& s, int lane) {
  LANE_BOUND(lane);
  const int ncon = uniform_int(s.hdr & 255, 8);
  const bool body = lane >= 1 && lane < NB;
  const int rb = body ? lane : 1, jt = JT_OF(rb), di = c_dadr[rb];
  float zl[3][3];  // the lane's rotation axes: a free body's R e_k, a hinge / slide's z
  for (int e = 0; e < 3; e++)
    for (int k = 0; k < 3; k++) zl[e][k] = 0.f;
  if (body && jt == JFREE)
    for (int e = 0; e < 3; e++) {
      const float ek[3] = {e == 0 ? 1.f : 0.f, e == 1 ? 1.f : 0.f, e == 2 ? 1.f : 0.f};
      qrot(s.Q[rb], ek, zl[e]);
    }
  else if (body)
    for (int k = 0; k < 3; k++) zl[0][k] = s.z[rb][k];
  // the sweeps' vectors, DXK at a time across the dof rows and the groups
  int nx = 0;
  float c[DXK];
  // the dof rows (y = M^-1 e_i) and the other rows (y = M^-1 J_r'), 6 solves at a time
  int i0 = 0;
#pragma unroll 1
  while (true) {
    int idx[6], nb = 0;
    while (i0 < NV + DXNX && nb < 6) {
      if (s.dxa[MAXCON + i0] != 0.f) idx[nb++] = i0;
      i0++;
    }
    if (nb == 0) break;
    for (int q = lane; q < 6 * NV; q += 32) {
      const int j = q / NV, i = q % NV;
      s.dxYg[j][i] = j >= nb ? 0.f : idx[j] < NV ? (i == idx[j] ? 1.f : 0.f) : dx_xval(s.q, idx[j] - NV, i);
    }
    dx_solve6(s, s.dxYg, true, lane);
#if DXNX > 0
    __syncwarp();
    if (lane == 0)  // the J term of the q-dependent other rows
      for (int j = 0; j < nb; j++)
        if (idx[j] >= NV) dx_xterm(s, idx[j] - NV, s.dxYg[j]);
    __syncwarp();
#endif
#pragma unroll 1
    for (int j = 0; j < nb; j++) {
      for (int i = lane; i < NV; i += 32) s.dxX[nx][i] = s.dxYg[j][i];
      c[nx++] = -s.dxa[MAXCON + idx[j]];
      if (nx == DXK) { dx_flush(s, s.dxX, c, nx, lane); nx = 0; }
    }
  }
  // the contacts: groups, then the contacts beyond DXNG groups alone
  const int ng = s.dxng;
#pragma unroll 1
  for (int u = 0; u < ng + ncon; u++) {
    const bool grp = u < ng;
    if (!grp && (s.dxgrp[u - ng] != 255 || s.dxa[u - ng] == 0.f)) continue;
    int lo, hi;
    if (grp) { lo = s.dxglo[u]; hi = s.dxghi[u]; }
    else {
      const int pair = s.con[u - ng] & 0xFFFFu, b1 = c_gbody[PG1(pair)], b2 = c_gbody[PG2(pair)];
      lo = min(b1, b2); hi = max(b1, b2);
    }
#define DX_IN(c) ((grp ? s.dxgrp[c] == u : (c) == u - ng) && s.dxa[c] != 0.f)
    int n = 0;
    for (int c = 0; c < ncon; c++) n += DX_IN(c);
    if (n == 0) continue;
    const unsigned mhi = c_ancmask[hi], sup = (c_ancmask[lo] ^ mhi) & ~1u;
    for (int q = lane; q < 36; q += 32) {
      const int i = q / 6, j = q % 6;
      float w = 0.f;
      for (int c = 0; c < ncon; c++)
        if (DX_IN(c)) w += s.dxa[c] * s.dxw[c][i] * s.dxw[c][j];
      s.dxW6[q] = w;
    }
    dx_fill_jg(s, lo, hi, lane);
    dx_solve6(s, s.dxYg, true, lane);  // Y = M^-1 J_g'
    if (body && ((sup >> rb) & 1u)) {  // the J term's column part
      const float sg = (mhi >> rb) & 1u ? 1.f : -1.f;
      const int nrot = jt == JFREE ? 3 : 1, dr = jt == JFREE ? di + 3 : di;
      float f[3] = {0.f, 0.f, 0.f}, tq[3] = {0.f, 0.f, 0.f}, ro[3];
      for (int k = 0; k < 3; k++) ro[k] = s.X[hi][k] - s.X[rb][k];
      for (int e = 0; e < nrot; e++) {
        float Yi[6], G[3], H[3], uu[3], v[3];
        for (int k = 0; k < 6; k++) Yi[k] = s.dxYg[k][dr + e];
        for (int a = 0; a < 3; a++) {
          float gu = 0.f, gm = 0.f;
          for (int k = 0; k < 6; k++) { gu += s.dxW6[(3 + a) * 6 + k] * Yi[k]; gm += s.dxW6[a * 6 + k] * Yi[k]; }
          G[a] = 2.f * sg * gu;
          H[a] = 2.f * sg * gm;
        }
        const float* z = zl[e];
        cross(z, G, uu);
        if (jt == JSLIDE) {
          for (int k = 0; k < 3; k++) tq[k] += uu[k];
          continue;
        }
        cross(ro, G, v);
        for (int k = 0; k < 3; k++) { f[k] += uu[k]; v[k] += H[k]; }
        cross(z, v, uu);
        for (int k = 0; k < 3; k++) tq[k] += uu[k];
      }
      for (int k = 0; k < 3; k++) { s.fb[rb][k] += f[k]; s.tb[rb][k] += tq[k]; }
    }
    __syncwarp();
    // the M term: per row y = Y w
#pragma unroll 1
    for (int cc = 0; cc < ncon; cc++) {
      if (!DX_IN(cc)) continue;
      for (int i = lane; i < NV; i += 32) {
        float y = 0.f;
        for (int k = 0; k < 6; k++) y += s.dxYg[k][i] * s.dxw[cc][k];
        s.dxX[nx][i] = y;
      }
      c[nx++] = -s.dxa[cc];
      if (nx == DXK) { dx_flush(s, s.dxX, c, nx, lane); nx = 0; }
    }
#undef DX_IN
  }
  if (nx) dx_flush(s, s.dxX, c, nx, lane);
}
#endif

"""
TWIST_ARGS = "s.W[b], s.AL[b], s.A[b], s.AL2[b], s.A2[b], s.Wl[b], s.Vl[b], s.Wy[b], s.Vy[b]"
TWIST_ARGS_NEW = "z3, z3, z3, xw, xv, z3, z3, wy, vy"


def _sub(src, a, b, n=1, what=""):
    k = src.count(a)
    if k != n:
        raise RuntimeError(f"forest_engine.diagexact: {what or a[:70]!r} found {k} times, expected {n}")
    return src.replace(a, b)


def _param_hooks(src):
    from nablaengine.g1_engine import world_params as G
    from nablaengine.forest_engine import body_params
    out = ""
    for hook in (G.TORSO_GRAD, body_params.INERTIAL_GRAD):
        if hook in src:
            if hook.count(TWIST_ARGS) < 1:
                raise RuntimeError("forest_engine.diagexact: a parameter hook's twist arguments not found")
            out += hook.replace(TWIST_ARGS, TWIST_ARGS_NEW)
    return out


def header(m):
    return ("#define DK_DIAGEXACT 1  // the exact constraint diagonal (forest_engine.diagexact)\n"
            "#define DXNG (MAXCON < 8 ? MAXCON : 8)  // contact groups with a Lambda (body pairs)\n"
            "#define DXK 4  // vectors per sweep of adj_diagexact's M term (divides 32)\n"
            f"#define DXNX {nxrows(m)}  // the equality / tendon rows with an exact diagonal (slots after the dofs')\n"
            f"#define DX_ELL {int(int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC))}  // the elliptic cone\n"
            "#if (defined(DK_PRE2W) && DK_PRE2W) || (defined(DK_ADJ_WARPS) && DK_ADJ_WARPS == 2)\n"
            "#error \"forest_engine.diagexact: not with the latency mode (DK_PRE2W, DK_ADJ_WARPS 2)\"\n#endif\n"
            "#ifdef DK_ADJ_DEBUG\n#error \"forest_engine.diagexact: no -DDK_ADJ_DEBUG build\"\n#endif\n")


def apply(src, m):
    """src (adjoint.cuda_source's text, after every other edit) with the exact-diagonal edits when model m has the
    flag; else src unchanged."""
    if not enabled(m):
        return src
    check(m)
    check_build(src=src)
    from nablaengine.forest_engine import contact_refresh
    if contact_refresh.enabled():
        raise ValueError("diagexact (mjENBL_DIAGEXACT / PhysicsParams(diagexact=True)): not with $DK_CONTACT_REFRESH > 1")
    src = _sub(src, FWD_ANCHOR, FWD_DEVICE + FWD_ANCHOR)
    src = _sub(src, SIM_L, SIM_L + DXL_DECL)
    src = _sub(src, SIMP_M, SIMP_M + DXL_DECL)
    src = _sub(src, CHOL_SMOOTH, CHOL_SMOOTH_NEW)
    src = _sub(src, IW_DOF, IW_DOF_NEW)
    ell = int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC)
    src = _sub(src, IW_CON_ELL if ell else IW_CON, IW_CON_NEW)
    src = _sub(src, IW_D, IW_D_NEW)
    if len(IW_DECL.findall(src)) != 1:
        raise RuntimeError("forest_engine.diagexact: the rows' iw declaration not found once")
    src = IW_DECL.sub(lambda mm: IW_DECL_NEW + mm.group(0), src)
    for a, b in IW_X:
        if a in src:
            src = src.replace(a, b + "  // the exact diagonal (forest_engine.diagexact)")
    x = xrows(m)
    if x["nc"]:
        raise RuntimeError("forest_engine.diagexact: connect equalities")
    for name, a, b in ADJ_X:
        i = src.find(f"__device__ __noinline__ void {name}(")
        if i < 0:
            continue
        j = src.index("\n}\n", i)
        if src.count(a, i, j) < 1:
            continue
        src = src[:i] + src[i:j].replace(a, b) + src[j:]
    nxs = {"dx_add(s, " + _SL + "e,": x["nj"], "NEQJ + 3 * NEQC + e, x * jl": x["nt"], "NEQR + 2 * l + side, (sg": x["nl"],
           "NEQR - NTF + k, x * cl": x["nf"]}
    for k_, n_ in nxs.items():
        if n_ and k_ not in src:
            raise RuntimeError(f"forest_engine.diagexact: an equality / tendon row's adjoint hook not placed ({k_})")
    for k_ in ("eq_invw(e), ri)", "c_etinvw[e], ri)", "c_tlinvw[l], ri)", "c_tfinvw[k], ri)", "iw = eq_invw(e);",
               "iw = c_etinvw[et];", "iw = c_tfinvw[f];", "iw = c_tlinvw[l];"):
        if k_ in src:
            raise RuntimeError(f"forest_engine.diagexact: an approximate inverse weight left ({k_})")
    src = _sub(src, JOBS, JOBS_NEW)
    src = _sub(src, ADJ_STATE, ADJ_STATE_NEW)
    src = _sub(src, ADJ_LOAD, ADJ_LOAD_NEW)
    src = _sub(src, ADJ_HELPERS_ANCHOR, ADJ_HELPERS + ADJ_HELPERS_ANCHOR)
    n_inv = src.count("contact_invw(pair, mu)") + src.count(ADJ_IMP_ELL)
    if n_inv < 1:
        raise RuntimeError("forest_engine.diagexact: the adjoint's contact inverse weight not found")
    src = src.replace("contact_invw(pair, mu)", "s.dxiw[c]")
    if ell:
        src = _sub(src, ADJ_IMP_ELL, "s.dxiw[c], ri);  // (the exact diagonal: forest_engine.diagexact)\n")
    k = src.count("c_dinvw[i], ri);")
    if k < 1:
        raise RuntimeError("forest_engine.diagexact: the adjoint's dof-row inverse weights not found")
    src = src.replace("c_dinvw[i], ri);", "s.dxiw[MAXCON + i], ri);")
    src = _sub(src, LIM_VJP, LIM_VJP_NEW)
    if FL_PV in src:
        src = _sub(src, FL_PV, FL_PV_NEW)
    if FLP_PV in src:
        src = _sub(src, FLP_PV, FLP_PV_NEW)
    if (m.dof_frictionloss > 0).any() and "dx_add(s, MAXCON + i, (s.a[i]" not in src and "x * lam, D," not in src:
        raise RuntimeError("forest_engine.diagexact: the frictionloss rows' adjoint not found")
    pp = ", pp" if re.search(r"float\* dbg, float\* pp\)", src) else ", nullptr"
    mt = VJP_REGION.search(src)
    if mt is None or len(VJP_REGION.findall(src)) != 1:
        raise RuntimeError("forest_engine.diagexact: adj_contact_one's contact VJP region not found once")
    plain = "  contact_psi_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, dD, k, b, imp, dimp, Wv, Wa, Wl, cot, cot + 4);\n"
    if (not ell and not (np.asarray(m.pair_dim) == 4).any()) and plain in mt.group("body"):
        con_pb = CON_PB_NEW.replace("@GD@", GD_PYR)
    else:
        con_pb = _gd_block(mt.group("body")) + CON_PB_NEW.replace("@GD@", "dx_gd")
    src = _sub(src, CON_PB, con_pb.replace("@PP@", pp))
    ipn = "7" if "float ip[7]" in src else "3"
    src = _sub(src, PASS_ANCHOR, _xrow_device(m) + PASS.replace("@IPN@", ipn).replace("@PARAM_HOOKS@", _param_hooks(src)) + PASS_ANCHOR)
    src = _sub(src, CALL_A7, CALL_A7_NEW)
    src = _sub(src, PREP, PREP_NEW)
    i = src.index("#define REC_WORDS")
    return src[:i] + header(m) + src[i:]
