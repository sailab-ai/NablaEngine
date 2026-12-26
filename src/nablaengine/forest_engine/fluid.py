"""MuJoCo's fluid models (opt.density, opt.viscosity, opt.wind) in the forest engine, inertia-box and ellipsoid: forward
and gradient."""
import mujoco
import numpy as np

FL_W = 15
FLA_W = 21
MAX_CHAIN = 32
MAX_CHAIN_WIDE = 64
MAX_CHAIN_DEEP = 128
MAX_NV = 128


def applies(m):
    """Whether the forest engine applies fluid forces for m (density or viscosity > 0 and a body with mass; MuJoCo's
    drag is zero otherwise, wind or not)."""
    from nablaengine.model import fluid as F
    if not (m.opt.density > 0 or m.opt.viscosity > 0 or F.has_linear(m)):
        return False
    return len(table(m)[0]) > 0 or ellipsoids_on(m)


def _medium(m):
    return bool(m.opt.density > 0 or m.opt.viscosity > 0)


def fl_w(m):
    """c_flb's words per box: FLA_W with linear coefficients (model.fluid.LINEAR), else FL_W."""
    from nablaengine.model import fluid as F
    return FLA_W if F.has_linear(m) else FL_W


def boxes_on(m):
    """Whether m has inertia boxes (the box block's text; ellipsoid geoms have their own)."""
    return applies(m) and len(table(m)[0]) > 0


def ellipsoids_on(m):
    from nablaengine.model import fluid as F
    return _medium(m) and len(F.ellipsoid_table(m)) > 0


def implicit(m):
    from nablaengine.forest_engine import model_hooks
    return model_hooks.integrator(m) == "implicitfast"


def chain(m, b):
    """The dofs of body b and its ancestors, ascending."""
    out = []
    k = int(b)
    while k > 0:
        out += range(int(m.body_dofadr[k]), int(m.body_dofadr[k]) + int(m.body_dofnum[k]))
        k = int(m.body_parentid[k])
    return sorted(out)


def problems(m):
    """[why] the forest engine's fluid model does not take model m (empty: it does, or the model has no fluid forces)."""
    from nablaengine.model import fluid as F
    if not F.active(m):
        return []
    out = []
    if not applies(m):
        return out
    if m.nv > MAX_NV:
        out.append(f"nv {m.nv} > {MAX_NV}")
    elif m.nv > 64 and implicit(m):
        from nablaengine.forest_engine import nv128
        if nv128.sparse(m):
            out.append("more than 64 dofs on forest_engine.nv128's tree-pattern factor of M (implicitfast's h D is "
                       "added to the dense factor only: models with a dof more than 32 dofs deep)")
    lb = max((len(chain(m, int(r[0]))) for r in table(m)[0]), default=0)
    le = max((len(chain(m, int(r[0]))) for r in F.ellipsoid_table(m)), default=0) if ellipsoids_on(m) else 0
    if lb > MAX_CHAIN_DEEP:
        out.append(f"a body with box drag has {lb} dofs on its chain (at most {MAX_CHAIN_DEEP})")
    if le > MAX_CHAIN:
        out.append(f"a body with ellipsoid-model drag has {le} dofs on its chain (at most {MAX_CHAIN})")
    if int(m.opt.noslip_iterations) > 0:
        out.append("noslip (not verified with fluid forces)")
    return out


def check(m, bam=None):
    bad = problems(m)
    if bam is not None and applies(m):
        bad.append("the BAM servo model (its second sweep has no fluid term)")
    if bad:
        raise ValueError("fluid forces (forest_engine.fluid): " + "; ".join(bad))


def table(m, ellipsoids=False):
    """(rows sorted by body, the box table's columns (ellipsoids: the ellipsoid table's)), the per-body first-row
    addresses (nbody + 1), the chain table (rows x width, -1 padded) and its width."""
    from nablaengine.model import fluid as F
    t = F.ellipsoid_table(m) if ellipsoids else F.box_table(m)
    t = t[np.argsort(t[:, 0], kind="stable")]
    if not ellipsoids and not _medium(m) and len(t):
        lin = F.linear_box(m, t)
        t = t[lin[1]] if lin is not None else t[:0]
    body = t[:, 0].astype(int)
    adr = np.searchsorted(body, np.arange(m.nbody + 1), side="left").astype(int)
    chains = [chain(m, b) for b in body]
    w = max(1, max((len(c) for c in chains), default=0))
    ch = -np.ones((len(t), w), int)
    for k, c in enumerate(chains):
        ch[k, :len(c)] = c
    return t, adr, ch, w


def coefficients(m, t):
    """(n, fl_w(m)) float64 c_flb rows of the sorted box table t."""
    from nablaengine.model import fluid as F
    rho, mu = float(m.opt.density), float(m.opt.viscosity)
    out = np.zeros((len(t), fl_w(m)))
    out[:, 0:3] = t[:, 1:4]
    q = t[:, 4:8]
    out[:, 3:7] = q / np.linalg.norm(q, axis=1, keepdims=True)
    b = t[:, 8:11]
    if mu > 0:
        d = b.mean(axis=1)
        out[:, 7] = 3.0 * np.pi * d * mu
        out[:, 11] = np.pi * d ** 3 * mu
    if rho > 0:
        b0, b1, b2 = b[:, 0], b[:, 1], b[:, 2]
        out[:, 8:11] = 0.5 * rho * np.stack([b1 * b2, b0 * b2, b0 * b1], 1)
        p4 = b ** 4
        out[:, 12:15] = rho / 64.0 * np.stack([b0 * (p4[:, 1] + p4[:, 2]), b1 * (p4[:, 0] + p4[:, 2]),
                                               b2 * (p4[:, 0] + p4[:, 1])], 1)
    lin = F.linear_box(m, t)
    if lin is not None:
        out[:, 15:18] = np.where(lin[1][:, None], lin[0][:, :3], out[:, 7:8])
        out[:, 18:21] = np.where(lin[1][:, None], lin[0][:, 3:], out[:, 11:12])
    return out


def ellipsoid_coefficients(m, t):
    """(n, FLE_W) float64 c_fle rows of the sorted ellipsoid table t: p (3), q (4), rho * virtual mass (3), rho *
    virtual inertia (3), Magnus (rho magnus_coef volume), the normalized squared semi-axis products s12, s20, s01 (3),
    Kutta (rho kutta_coef pi d_max^2), linear drag: mu 3 pi D, rho (blunt - slender) pi d_max^2, rho slender A_max;
    angular drag: rho (ang_drag II_i + slender (I_max - II_i)) (3), mu pi D^3; geom_fluid[0] (MuJoCo's switch, 1); 1
    on a standalone free body of forest_engine.free_gyro (its block takes the derivative unsymmetrized), else 0."""
    from nablaengine.model import fluid as F
    from nablaengine.forest_engine import free_gyro
    fg = set(free_gyro.bodies(m))
    rho, mu = float(m.opt.density), float(m.opt.viscosity)
    out = np.zeros((len(t), FLE_W))
    for k, r in enumerate(t):
        s, fl = r[8:11], r[11:23]
        out[k, 0:3] = r[1:4]
        out[k, 3:7] = r[4:8] / np.linalg.norm(r[4:8])
        dmax, dmin = s.max(), s.min()
        dmid = s.sum() - dmax - dmin
        ss = s / dmax if dmax > F.MINVAL else np.zeros(3)
        if rho > 0:
            out[k, 7:10] = rho * fl[6:9]
            out[k, 10:13] = rho * fl[9:12]
        out[k, 13] = fl[5] * rho * 4.0 / 3.0 * np.pi * s.prod()
        out[k, 14:17] = [(ss[1] * ss[2]) ** 2, (ss[2] * ss[0]) ** 2, (ss[0] * ss[1]) ** 2]
        out[k, 17] = fl[4] * rho * np.pi * dmax * dmax if rho > 0 else 0.0
        D = 2.0 / 3.0 * s.sum()
        out[k, 18] = mu * 3.0 * np.pi * D
        out[k, 19] = rho * (fl[1] - fl[2]) * np.pi * dmax * dmax
        out[k, 20] = rho * fl[2] * np.pi * dmax * dmid
        imax = 8.0 / 15.0 * np.pi * dmid * dmax ** 4
        ii = np.array([F.ellipsoid_max_moment(s, i) for i in range(3)])
        out[k, 21:24] = rho * (fl[3] * ii + fl[2] * (imax - ii))
        out[k, 24] = mu * np.pi * D ** 3
        out[k, 25] = fl[0]
        out[k, 26] = 1.0 if int(r[0]) in fg else 0.0
    return out


def constants(m):
    """(float32 values, layout entries) of the fluid tables for engine_constants (None without fluid forces)."""
    if not applies(m):
        return None
    vals, lay = [], []
    if boxes_on(m):
        t, adr, ch, w = table(m)
        n = len(t)
        vals += [t[:, 0], adr, ch.ravel(), coefficients(m, t).ravel()]
        lay += [("c_flbody", "i", n, 1), ("c_fladr", "i", m.nbody + 1, 1), ("c_flch", "i", n, w),
                ("c_flb", "f", n, fl_w(m))]
    if ellipsoids_on(m):
        t, adr, ch, w = table(m, True)
        n = len(t)
        vals += [t[:, 0], adr, ch.ravel(), ellipsoid_coefficients(m, t).ravel()]
        lay += [("c_flebody", "i", n, 1), ("c_fleadr", "i", m.nbody + 1, 1), ("c_flech", "i", n, w),
                ("c_fle", "f", n, FLE_W)]
    vals.append(np.asarray(m.opt.wind, np.float64))
    lay.append(("c_flwind", "f", 1, 3))
    return np.concatenate([np.asarray(v, np.float64).ravel() for v in vals]).astype(np.float32), lay


FWD_DEVICE = r"""
// forest_engine.fluid: MuJoCo's inertia-box fluid model (the module docstring); NFLB boxes, FLCH chain dofs per box
#define NFLB @NFLB@
#define FLCH @FLCH@
#define FL_W @FL_W@
#define FL_IMPL @FL_IMPL@  // implicitfast: the drag's velocity derivative in the update's matrix
DKC int c_flbody[NFLB], c_fladr[NB + 1], c_flch[NFLB * FLCH];
DKC float c_flb[NFLB * FL_W], c_flwind[3];

// box k's centre pc and orientation qk (world) from its body's pose Q, X
__device__ __forceinline__ void fl_pose(int k, const float* Q, const float* X, float* pc, float* qk) {
  const float* c = c_flb + FL_W * k;
  float e[3];
  qrot(Q, c, e);
  for (int i = 0; i < 3; i++) pc[i] = X[i] + e[i];
  qmul(Q, c + 3, qk);
}
// box k's force f and torque t (box frame) at the box-frame velocities l (linear, wind subtracted) and a (angular)
__device__ __forceinline__ void fl_drag(int k, const float* l, const float* a, float* f, float* t) {
  const float* c = c_flb + FL_W * k;
  for (int i = 0; i < 3; i++) {
    f[i] = -(c[7] + c[8 + i] * fabsf(l[i])) * l[i];
    t[i] = -(c[11] + c[12 + i] * fabsf(a[i])) * a[i];
  }
}
// -d(f, t)/d(l, a), diagonal: Bl (linear), Ba (angular)
__device__ __forceinline__ void fl_bdiag(int k, const float* l, const float* a, float* Bl, float* Ba) {
  const float* c = c_flb + FL_W * k;
  for (int i = 0; i < 3; i++) {
    Bl[i] = c[7] + 2.f * c[8 + i] * fabsf(l[i]);
    Ba[i] = c[11] + 2.f * c[12 + i] * fabsf(a[i]);
  }
}
// the drag of body b's boxes on its RNE force F and moment N about its origin (rotation Q, angular velocity W, the
// origin's velocity V): F -= R_k f, N -= R_k t + e x R_k f, e = R p
__device__ __forceinline__ void fluid_apply(int b, const float* Q, const float* W, const float* V, float* F, float* N) {
  for (int k = c_fladr[b]; k < c_fladr[b + 1]; k++) {
    const float* c = c_flb + FL_W * k;
    float e[3], qk[4], u[3], v[3], l[3], a[3], f[3], t[3], fw[3], tw[3];
    qrot(Q, c, e);
    qmul(Q, c + 3, qk);
    cross(W, e, u);
    for (int i = 0; i < 3; i++) v[i] = V[i] + u[i] - c_flwind[i];
    qrot_inv(qk, v, l);
    qrot_inv(qk, W, a);
    fl_drag(k, l, a, f, t);
    qrot(qk, f, fw);
    qrot(qk, t, tw);
    cross(e, fw, u);
    for (int i = 0; i < 3; i++) { F[i] -= fw[i]; N[i] -= tw[i] + u[i]; }
  }
}
// the lane's dof of box k's chain (ascending; -1 past it)
__device__ __forceinline__ int fl_dof(int k, int lane) { return lane < FLCH ? c_flch[FLCH * k + lane] : -1; }
// the column of dof (-1: zero) in the Jacobian of the point pc, in the frame qk: angular cw, linear cv (poses Q, X)
__device__ __forceinline__ void fl_col(int dof, const float (*Q)[4], const float (*X)[3], const float* pc,
                                       const float* qk, float* cw, float* cv) {
  float w[3] = {0.f, 0.f, 0.f}, v[3] = {0.f, 0.f, 0.f};
  if (dof >= 0) {
    const int bj = c_dofbody[dof], jt = JT_OF(bj);
    const float r[3] = {pc[0] - X[bj][0], pc[1] - X[bj][1], pc[2] - X[bj][2]};
    if (jt == JFREE) {
      const int t = dof - c_dadr[bj];
      if (t < 3) v[t] = 1.f;
      else {
        float ex[3] = {0.f, 0.f, 0.f};
        ex[t - 3] = 1.f;
        qrot(Q[bj], ex, w);
        cross(w, r, v);
      }
    } else if (jt == JSLIDE) {
      qrot(Q[bj], c_axis + 3 * bj, v);
    } else {
      qrot(Q[bj], c_axis + 3 * bj, w);
      cross(w, r, v);
    }
  }
  qrot_inv(qk, w, cw);
  qrot_inv(qk, v, cv);
}
#if FL_IMPL
// substep_pre (implicitfast): s.fl = D = sum over the boxes of J_k' diag(Ba, Bl) J_k (packed lower triangle, M's
// pattern), one box after the other, lane j the box's j-th chain dof
template <class S>
__device__ void fluid_matrix(S& s, int lane) {
  for (int e = lane; e < NTRI; e += 32) s.fl[e] = 0.f;
  __syncwarp();
  for (int k = 0; k < NFLB; k++) {
    const int b = c_flbody[k], dof = fl_dof(k, lane);
    float pc[3], qk[4], cw[3], cv[3], wb[3], l[3], a[3], Bl[3], Ba[3];
    fl_pose(k, s.Q[b], s.X[b], pc, qk);
    fl_col(dof, s.Q, s.X, pc, qk, cw, cv);
    const float qd = dof >= 0 ? s.qvel[dof] : 0.f;
    qrot_inv(qk, c_flwind, wb);
    for (int i = 0; i < 3; i++) { a[i] = warp_sum(cw[i] * qd); l[i] = warp_sum(cv[i] * qd) - wb[i]; }
    fl_bdiag(k, l, a, Bl, Ba);
    const int n = __popc(__ballot_sync(0xffffffffu, dof >= 0));
    for (int r = 0; r < n; r++) {
      float rw[3], rv[3];
      for (int i = 0; i < 3; i++) {
        rw[i] = __shfl_sync(0xffffffffu, cw[i], r);
        rv[i] = __shfl_sync(0xffffffffu, cv[i], r);
      }
      const int dr = __shfl_sync(0xffffffffu, dof, r);
      if (lane <= r) {
        float x = 0.f;
        for (int i = 0; i < 3; i++) x += Ba[i] * rw[i] * cw[i] + Bl[i] * rv[i] * cv[i];
        s.fl[TRI(dr, dof)] += x;
      }
    }
    __syncwarp();
  }
}
#endif
"""

ADJ_DEVICE = r"""
#if DK_ADJ_WARPS == 2
#error "forest_engine.fluid: not with DK_ADJ_WARPS=2 (fluid_dy needs the poses before adj_solves)"
#endif
#if FL_IMPL
// A1 (adj_solves, implicitfast): s.lam = D y (the fluid's term of Q, forest_engine.fluid), from the columns as
// fluid_matrix
__device__ void fluid_dy(Adj& s, int lane) {
  for (int i = lane; i < NV; i += 32) s.lam[i] = 0.f;
  __syncwarp();
  for (int k = 0; k < NFLB; k++) {
    const int b = c_flbody[k], dof = fl_dof(k, lane);
    float pc[3], qk[4], cw[3], cv[3], wb[3], l[3], a[3], ya[3], yl[3], Bl[3], Ba[3];
    fl_pose(k, s.Q[b], s.X[b], pc, qk);
    fl_col(dof, s.Q, s.X, pc, qk, cw, cv);
    const float qd = dof >= 0 ? s.v[dof] : 0.f, yd = dof >= 0 ? s.y[dof] : 0.f;
    qrot_inv(qk, c_flwind, wb);
    for (int i = 0; i < 3; i++) {
      a[i] = warp_sum(cw[i] * qd); l[i] = warp_sum(cv[i] * qd) - wb[i];
      ya[i] = warp_sum(cw[i] * yd); yl[i] = warp_sum(cv[i] * yd);
    }
    fl_bdiag(k, l, a, Bl, Ba);
    if (dof >= 0) {
      float x = 0.f;
      for (int i = 0; i < 3; i++) x += Ba[i] * ya[i] * cw[i] + Bl[i] * yl[i] * cv[i];
      s.lam[dof] += x;
    }
    __syncwarp();
  }
}
#endif
// a warp's inclusive prefix sum
__device__ __forceinline__ float fl_scan(float x, int lane) {
  for (int o = 1; o < 32; o <<= 1) {
    const float t = __shfl_up_sync(0xffffffffu, x, o);
    if (lane >= o) x += t;
  }
  return x;
}
// A8 (adj_compose): the boxes' P_q, P_v (forest_engine.fluid's docstring: the drag's VJP with the twist of lambda and,
// implicitfast, h d(y' D a_adv), y = -ny, a_adv = a* - a~)
__device__ void fluid_adj(Adj& s, int lane) {
  const float h = c_misc[0];
  for (int k = 0; k < NFLB; k++) {
    const int b = c_flbody[k], dof = fl_dof(k, lane);
    float pc[3], qk[4], cw[3], cv[3];
    fl_pose(k, s.Q[b], s.X[b], pc, qk);
    fl_col(dof, s.Q, s.X, pc, qk, cw, cv);
    const int bj = dof >= 0 ? c_dofbody[dof] : 1;
    const bool frot = dof >= 0 && JT_OF(bj) == JFREE && dof - c_dadr[bj] >= 3;  // a free root's rotation dof
    float x[4] = {0.f, 0.f, 0.f, 0.f};  // the seeds: v, lambda, y, a_adv
    if (dof >= 0) { x[0] = s.v[dof]; x[1] = s.lam[dof]; x[2] = -s.ny[dof]; x[3] = s.a[dof] - s.at[dof]; }
    float T[4][6], P[4][6];  // per seed: the twist (angular, linear; box frame) and the lane's exclusive prefix
    for (int q = 0; q < 4; q++)
      for (int c = 0; c < 6; c++) {
        const float inc = fl_scan((c < 3 ? cw[c] : cv[c - 3]) * x[q], lane);
        T[q][c] = __shfl_sync(0xffffffffu, inc, 31);
        float ex = __shfl_up_sync(0xffffffffu, inc, 1);
        ex = lane ? ex : 0.f;
        const float e3 = __shfl_sync(0xffffffffu, ex, 3);  // (the free root's translation columns)
        P[q][c] = frot ? e3 : ex;
      }
    float wb[3], l[3], a[3], f[3], t[3], Bl[3], Ba[3], K[4][6];
    qrot_inv(qk, c_flwind, wb);
    for (int i = 0; i < 3; i++) { a[i] = T[0][i]; l[i] = T[0][3 + i] - wb[i]; P[0][3 + i] -= wb[i]; }
    fl_drag(k, l, a, f, t);
    fl_bdiag(k, l, a, Bl, Ba);
    const float* c = c_flb + FL_W * k;
    for (int i = 0; i < 3; i++) {
      const float sl = (float)((l[i] > 0.f) - (l[i] < 0.f)), sa = (float)((a[i] > 0.f) - (a[i] < 0.f));
      K[0][i] = Ba[i] * T[1][i];  // velocity
      K[0][3 + i] = Bl[i] * T[1][3 + i];
      K[1][i] = -t[i];  // lambda
      K[1][3 + i] = -f[i];
#if FL_IMPL
      K[0][i] += 2.f * h * c[12 + i] * sa * T[2][i] * T[3][i];
      K[0][3 + i] += 2.f * h * c[8 + i] * sl * T[2][3 + i] * T[3][3 + i];
      K[2][i] = h * Ba[i] * T[3][i];  // y
      K[2][3 + i] = h * Bl[i] * T[3][3 + i];
      K[3][i] = h * Ba[i] * T[2][i];  // a_adv
      K[3][3 + i] = h * Bl[i] * T[2][3 + i];
#else
      (void)sl; (void)sa; (void)c;
      K[2][i] = K[2][3 + i] = K[3][i] = K[3][3 + i] = 0.f;
#endif
    }
    if (dof >= 0) {
      s.Pv[dof] += dot3(cw, K[0]) + dot3(cv, K[0] + 3);
      float g = 0.f, u[3], u2[3];
      for (int q = 0; q < (FL_IMPL ? 4 : 2); q++) {  // K . (c x T_<): c_w . (T_w x K_w + T_v x K_v) + c_v . (T_w x K_v)
        cross(P[q], K[q], u);
        cross(P[q] + 3, K[q] + 3, u2);
        g += dot3(cw, u) + dot3(cw, u2);
        cross(P[q], K[q] + 3, u);
        g += dot3(cv, u);
      }
      s.Pq[dof] -= g;
    }
    __syncwarp();
  }
}
"""

FLE_W = 27

ELL_FWD = r"""
// forest_engine.fluid: MuJoCo's ellipsoid fluid model (the module docstring); NFLE geoms, FLECH chain dofs per geom
#define NFLE @NFLE@
#define FLECH @FLECH@
#define FLE_W @FLE_W@
#define FLE_ZERO @FLE_ZERO@  // fle_matrix / fle_dy start from zero (no inertia boxes before them)
DKC int c_flebody[NFLE], c_fleadr[NB + 1], c_flech[NFLE * FLECH];
DKC float c_fle[NFLE * FLE_W];

// a second-order dual number: value, d/de1, d/de2, d2/(de1 de2)
struct FlD {
  float v, a, b, ab;
  __device__ __forceinline__ FlD(float x = 0.f) : v(x), a(0.f), b(0.f), ab(0.f) {}
  __device__ __forceinline__ FlD(float x, float da, float db, float dab) : v(x), a(da), b(db), ab(dab) {}
};
__device__ __forceinline__ FlD operator+(FlD x, FlD y) { return FlD(x.v + y.v, x.a + y.a, x.b + y.b, x.ab + y.ab); }
__device__ __forceinline__ FlD operator-(FlD x, FlD y) { return FlD(x.v - y.v, x.a - y.a, x.b - y.b, x.ab - y.ab); }
__device__ __forceinline__ FlD operator-(FlD x) { return FlD(-x.v, -x.a, -x.b, -x.ab); }
__device__ __forceinline__ FlD operator*(FlD x, FlD y) {
  return FlD(x.v * y.v, x.a * y.v + x.v * y.a, x.b * y.v + x.v * y.b, x.ab * y.v + x.a * y.b + x.b * y.a + x.v * y.ab);
}
__device__ __forceinline__ float fl_val(float x) { return x; }
__device__ __forceinline__ float fl_val(const FlD& x) { return x.v; }
__device__ __forceinline__ float fl_inv(float x) { return 1.f / x; }
__device__ __forceinline__ FlD fl_inv(const FlD& x) {
  const float r = 1.f / x.v, r2 = r * r;
  return FlD(r, -r2 * x.a, -r2 * x.b, -r2 * x.ab + 2.f * r2 * r * x.a * x.b);
}
// sqrt, 0 at x <= 0 (MuJoCo's guarded norms)
__device__ __forceinline__ float fl_sqrt(float x) { return x > 0.f ? sqrtf(x) : 0.f; }
__device__ __forceinline__ FlD fl_sqrt(const FlD& x) {
  if (!(x.v > 0.f)) return FlD(0.f);
  const float s = sqrtf(x.v), d = 0.5f / s, dd = -0.25f / (s * x.v);
  return FlD(s, d * x.a, d * x.b, d * x.ab + dd * x.a * x.b);
}
template <class T>
__device__ __forceinline__ void fl_crs(const T* a, const T* b, T* o) {
  o[0] = a[1] * b[2] - a[2] * b[1];
  o[1] = a[2] * b[0] - a[0] * b[2];
  o[2] = a[0] * b[1] - a[1] * b[0];
}
// geom k's force f and torque t (geom frame) at the geom-frame velocities l (linear, wind subtracted) and w (angular):
// MuJoCo's mj_ellipsoidFluidModel (MuJoCo Warp's passive._fluid_force, ellipsoid branch) with the coefficients
// c_fle (fluid.ellipsoid_coefficients): added mass, Magnus lift, Kutta lift, linear drag, angular drag
template <class T>
__device__ void fle_local(int k, const T* l, const T* w, T* f, T* t) {
  const float* c = c_fle + FLE_W * k;
  const float MIN = 1e-15f;
  T vlm[3], vam[3], u[3];
  for (int i = 0; i < 3; i++) { vlm[i] = c[7 + i] * l[i]; vam[i] = c[10 + i] * w[i]; }
  fl_crs(vlm, w, f);  // added mass
  fl_crs(vlm, l, t);
  fl_crs(vam, w, u);
  for (int i = 0; i < 3; i++) t[i] = t[i] + u[i];
  fl_crs(w, l, u);  // Magnus
  for (int i = 0; i < 3; i++) f[i] = f[i] + c[13] * u[i];
  const T sp2 = l[0] * l[0] + l[1] * l[1] + l[2] * l[2];
  const bool moving = sqrtf(fl_val(sp2)) > MIN;
  T sp(0.f), v[3] = {T(0.f), T(0.f), T(0.f)};
  if (moving) {
    sp = fl_sqrt(sp2);
    const T is = fl_inv(sp);
    for (int i = 0; i < 3; i++) v[i] = l[i] * is;
  }
  const T pn = c[14] * (v[0] * v[0]) + c[15] * (v[1] * v[1]) + c[16] * (v[2] * v[2]);
  const T ipn = fl_val(pn) > MIN ? fl_inv(pn) : T(0.f);
  const T ka = c[14] * ipn, kb = c[15] * ipn, kc = c[16] * ipn;
  const T pd = ka * ka * (v[0] * v[0]) + kb * kb * (v[1] * v[1]) + kc * kc * (v[2] * v[2]);
  const T apn = fl_sqrt(pn * pd);  // the projected area / (pi d_max^2)
  if (c[17] != 0.f && moving) {  // Kutta
    const T ca = fl_val(pd) > MIN ? fl_inv(pd) : T(0.f);
    const T nr[3] = {ka * v[0], kb * v[1], kc * v[2]};
    T ci[3];
    fl_crs(nr, l, ci);
    const T s = c[17] * ca * apn;
    for (int i = 0; i < 3; i++) ci[i] = ci[i] * s;
    fl_crs(ci, l, u);
    for (int i = 0; i < 3; i++) f[i] = f[i] + u[i];
  }
  const T dl = c[18] + sp * (c[19] * apn + c[20]);
  T mv2(0.f);
  for (int i = 0; i < 3; i++) { const T x = c[21 + i] * w[i]; mv2 = mv2 + x * x; }
  const T da = c[24] + fl_sqrt(mv2);
  for (int i = 0; i < 3; i++) { t[i] = c[25] * (t[i] - da * w[i]); f[i] = c[25] * (f[i] - dl * l[i]); }
}
// the drag of body b's ellipsoid geoms on its RNE force F and moment N about its origin (as fluid_apply)
__device__ __forceinline__ void fle_apply(int b, const float* Q, const float* W, const float* V, float* F, float* N) {
  for (int k = c_fleadr[b]; k < c_fleadr[b + 1]; k++) {
    const float* c = c_fle + FLE_W * k;
    float e[3], qk[4], u[3], v[3], l[3], a[3], f[3], t[3], fw[3], tw[3];
    qrot(Q, c, e);
    qmul(Q, c + 3, qk);
    cross(W, e, u);
    for (int i = 0; i < 3; i++) v[i] = V[i] + u[i] - c_flwind[i];
    qrot_inv(qk, v, l);
    qrot_inv(qk, W, a);
    fle_local<float>(k, l, a, f, t);
    qrot(qk, f, fw);
    qrot(qk, t, tw);
    cross(e, fw, u);
    for (int i = 0; i < 3; i++) { F[i] -= fw[i]; N[i] -= tw[i] + u[i]; }
  }
}
__device__ __forceinline__ void fle_pose(int k, const float* Q, const float* X, float* pc, float* qk) {
  const float* c = c_fle + FLE_W * k;
  float e[3];
  qrot(Q, c, e);
  for (int i = 0; i < 3; i++) pc[i] = X[i] + e[i];
  qmul(Q, c + 3, qk);
}
__device__ __forceinline__ int fle_dof(int k, int lane) { return lane < FLECH ? c_flech[FLECH * k + lane] : -1; }
// one dual evaluation of geom k at x = (w, l) + e1 d1 + e2 e_j (j < 0: no e2): the lane's column j of
// J = d(t, f)/d(w, l) (col) and d(J d1)/dx_j (sec), and the value (t, f) (val)
__device__ __forceinline__ void fle_eval(int k, const float* w, const float* l, const float* d1, int j, float* val,
                                         float* col, float* sec) {
  FlD W[3], L[3], F[3], T[3];
  for (int i = 0; i < 3; i++) {
    W[i] = FlD(w[i], d1[i], j == i ? 1.f : 0.f, 0.f);
    L[i] = FlD(l[i], d1[3 + i], j == 3 + i ? 1.f : 0.f, 0.f);
  }
  fle_local<FlD>(k, L, W, F, T);
  for (int i = 0; i < 3; i++) {
    val[i] = T[i].v; val[3 + i] = F[i].v;
    col[i] = T[i].b; col[3 + i] = F[i].b;
    sec[i] = T[i].ab; sec[3 + i] = F[i].ab;
  }
}
// Bn = -sym(J) (MuJoCo's symmetrized derivative, sign of D) from the columns col of lanes 0..5
__device__ __forceinline__ void fle_bsym(const float* col, float (*J)[6], float (*Bn)[6]) {
  for (int r = 0; r < 6; r++)
    for (int j = 0; j < 6; j++) J[r][j] = __shfl_sync(0xffffffffu, col[r], j);
  for (int r = 0; r < 6; r++)
    for (int j = 0; j < 6; j++) Bn[r][j] = -0.5f * (J[r][j] + J[j][r]);
}
#if FL_IMPL
// substep_pre (implicitfast): s.fl += sum over the ellipsoid geoms of J_k' Bn J_k (as fluid_matrix)
template <class S>
__device__ void fle_matrix(S& s, int lane) {
#if FLE_ZERO
  for (int e = lane; e < NTRI; e += 32) s.fl[e] = 0.f;
  __syncwarp();
#endif
  for (int k = 0; k < NFLE; k++) {
    const int b = c_flebody[k], dof = fle_dof(k, lane);
    float pc[3], qk[4], cw[3], cv[3], wb[3], l[3], a[3], z[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, val[6], col[6], sec[6];
    float J[6][6], Bn[6][6], u[6];
    fle_pose(k, s.Q[b], s.X[b], pc, qk);
    fl_col(dof, s.Q, s.X, pc, qk, cw, cv);
    const float qd = dof >= 0 ? s.qvel[dof] : 0.f;
    qrot_inv(qk, c_flwind, wb);
    for (int i = 0; i < 3; i++) { a[i] = warp_sum(cw[i] * qd); l[i] = warp_sum(cv[i] * qd) - wb[i]; }
    fle_eval(k, a, l, z, lane < 6 ? lane : -1, val, col, sec);
    fle_bsym(col, J, Bn);
    for (int r = 0; r < 6; r++) u[r] = Bn[r][0] * cw[0] + Bn[r][1] * cw[1] + Bn[r][2] * cw[2] + Bn[r][3] * cv[0] +
                                      Bn[r][4] * cv[1] + Bn[r][5] * cv[2];
    const int n = __popc(__ballot_sync(0xffffffffu, dof >= 0));
    for (int r = 0; r < n; r++) {
      float rw[3], rv[3];
      for (int i = 0; i < 3; i++) {
        rw[i] = __shfl_sync(0xffffffffu, cw[i], r);
        rv[i] = __shfl_sync(0xffffffffu, cv[i], r);
      }
      const int dr = __shfl_sync(0xffffffffu, dof, r);
      if (lane <= r) s.fl[TRI(dr, dof)] += dot3(rw, u) + dot3(rv, u + 3);
    }
    __syncwarp();
  }
}
// a standalone free body (forest_engine.free_gyro) with ellipsoid geoms: MuJoCo's free-body block takes their
// derivative unsymmetrized (MuJoCo Warp's _implicit_free_body), so the block adds h S, S = J_c' (-(J - J')/2) J_c
__device__ __forceinline__ bool fle_free_on(int d0) {
  const int b = c_dofbody[d0];
  return c_fleadr[b] < c_fleadr[b + 1];
}
// h S of body b's ellipsoid geoms onto A (rows of 7, the free dofs' block) at the body's qpos (7) and qvel (6)
__device__ void fle_free_skew(int b, const float* qp, const float* qv, float h, float (*A)[7]) {
  const float n = rsqrtf(qp[3] * qp[3] + qp[4] * qp[4] + qp[5] * qp[5] + qp[6] * qp[6]);
  const float Q[4] = {qp[3] * n, qp[4] * n, qp[5] * n, qp[6] * n}, z[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
  for (int k = c_fleadr[b]; k < c_fleadr[b + 1]; k++) {
    const float* p = c_fle + FLE_W * k;
    float e[3], qk[4], C[6][6], a[3], l[3], wb[3], J[6][6], val[6], col[6], sec[6];
    qrot(Q, p, e);
    qmul(Q, p + 3, qk);
    for (int t = 0; t < 3; t++) {  // the columns in the geom frame: translations, then the local rotations
      float ex[3] = {0.f, 0.f, 0.f}, w[3], v[3];
      ex[t] = 1.f;
      C[t][0] = C[t][1] = C[t][2] = 0.f;
      qrot_inv(qk, ex, C[t] + 3);
      qrot(Q, ex, w);
      cross(w, e, v);
      qrot_inv(qk, w, C[3 + t]);
      qrot_inv(qk, v, C[3 + t] + 3);
    }
    qrot_inv(qk, c_flwind, wb);
    for (int i = 0; i < 3; i++) {
      a[i] = l[i] = 0.f;
      for (int t = 0; t < 6; t++) { a[i] += C[t][i] * qv[t]; l[i] += C[t][3 + i] * qv[t]; }
      l[i] -= wb[i];
    }
    for (int j = 0; j < 6; j++) {
      fle_eval(k, a, l, z, j, val, col, sec);
      for (int r = 0; r < 6; r++) J[r][j] = col[r];
    }
    for (int i = 0; i < 6; i++) {
      float u[6];
      for (int r = 0; r < 6; r++) {
        u[r] = 0.f;
        for (int q = 0; q < 6; q++) u[r] += -0.5f * (J[q][r] - J[r][q]) * C[i][q];  // (S' c_i)_r
      }
      for (int j = 0; j < 6; j++) {
        float x = 0.f;
        for (int r = 0; r < 6; r++) x += u[r] * C[j][r];
        A[i][j] += h * x;
      }
    }
  }
}
#endif
"""

ELL_ADJ = r"""
#if FL_IMPL && defined(DK_FREE_GYRO) && DK_FREE_GYRO
#define FLE_FG 1  // standalone free bodies: their geoms' implicit terms unsymmetrized (fle_free_skew)
// A1: u = Q0 y of a standalone free body with ellipsoid geoms, from A' y = a_adv bar, A = Q0 + h G + h S (Q0 = L_Q's
// block L L', G free_gyro's, S fle_free_skew's): replaces free_gyro's fg_adj_u for these bodies (which skips them)
__device__ void fle_free_u(Adj& s, int lane) {
  const float h = c_misc[0];
  for (int f = lane; f < NFG; f += 32) {
    const int d0 = c_fg_dof[f];
    if (!fle_free_on(d0)) continue;
    float Q0[6][6], A[6][7], R[9], G[18];
    for (int i = 0; i < 6; i++)
      for (int j = 0; j < 6; j++) {
        float x = 0.f;
        for (int k = 0; k <= min(i, j); k++) x += s.L[TRI(d0 + i, d0 + k)] * s.L[TRI(d0 + j, d0 + k)];
        Q0[i][j] = x;
      }
    float B[6][7];  // B = A (rows of 7 for fle_free_skew), then A' | a_adv bar
    for (int i = 0; i < 6; i++)
      for (int j = 0; j < 6; j++) B[i][j] = Q0[i][j];
    fg_rot(s.q + c_fg_qadr[f] + 3, R);
    const float w[3] = {s.v[d0 + 3], s.v[d0 + 4], s.v[d0 + 5]};
    fg_hg(f, w, R, h, G);
    for (int i = 0; i < 6; i++)
      for (int j = 0; j < 3; j++) B[i][3 + j] += G[3 * i + j];
    fle_free_skew(c_dofbody[d0], s.q + c_fg_qadr[f], s.v + d0, h, B);
    for (int i = 0; i < 6; i++) {
      for (int j = 0; j < 6; j++) A[i][j] = B[j][i];
      A[i][6] = s.abar[d0 + i];
    }
    for (int k = 0; k < 6; k++) {  // LU with partial pivoting (as fg_solve)
      int p = k;
      for (int i = k + 1; i < 6; i++)
        if (fabsf(A[i][k]) > fabsf(A[p][k])) p = i;
      if (p != k)
        for (int j = k; j < 7; j++) { const float t = A[k][j]; A[k][j] = A[p][j]; A[p][j] = t; }
      const float inv = 1.f / A[k][k];
      for (int i = k + 1; i < 6; i++) {
        const float l = A[i][k] * inv;
        for (int j = k + 1; j < 7; j++) A[i][j] -= l * A[k][j];
      }
    }
    for (int i = 5; i >= 0; i--) {
      float x = A[i][6];
      for (int j = i + 1; j < 6; j++) x -= A[i][j] * A[j][6];
      A[i][6] = x / A[i][i];
    }
    for (int i = 0; i < 6; i++) {
      float x = 0.f;
      for (int j = 0; j < 6; j++) x += Q0[i][j] * A[j][6];
      s.abar[d0 + i] = x;
    }
  }
  __syncwarp();
}
#else
#define FLE_FG 0
#endif
#if FL_IMPL
// A1 (adj_solves, implicitfast): s.lam += the ellipsoid geoms' D y (as fluid_dy)
__device__ void fle_dy(Adj& s, int lane) {
#if FLE_ZERO
  for (int i = lane; i < NV; i += 32) s.lam[i] = 0.f;
  __syncwarp();
#endif
  for (int k = 0; k < NFLE; k++) {
    const int b = c_flebody[k], dof = fle_dof(k, lane);
    float pc[3], qk[4], cw[3], cv[3], wb[3], l[3], a[3], Y[6], z[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, val[6], col[6];
    float sec[6], J[6][6], Bn[6][6];
    fle_pose(k, s.Q[b], s.X[b], pc, qk);
    fl_col(dof, s.Q, s.X, pc, qk, cw, cv);
    const float qd = dof >= 0 ? s.v[dof] : 0.f, yd = dof >= 0 ? s.y[dof] : 0.f;
    qrot_inv(qk, c_flwind, wb);
    for (int i = 0; i < 3; i++) {
      a[i] = warp_sum(cw[i] * qd); l[i] = warp_sum(cv[i] * qd) - wb[i];
      Y[i] = warp_sum(cw[i] * yd); Y[3 + i] = warp_sum(cv[i] * yd);
    }
    fle_eval(k, a, l, z, lane < 6 ? lane : -1, val, col, sec);
    fle_bsym(col, J, Bn);
    if (dof >= 0) {
      float x = 0.f;
      for (int r = 0; r < 6; r++) {
        float u = 0.f;
        for (int j = 0; j < 6; j++) u += Bn[r][j] * Y[j];
        x += (r < 3 ? cw[r] : cv[r - 3]) * u;
      }
      s.lam[dof] += x;
    }
    __syncwarp();
  }
}
#endif
// A8 (adj_compose): the ellipsoid geoms' P_q, P_v (as fluid_adj; J = d(t, f)/d(w, l) and, implicitfast, the gradient
// of y' Bn a_adv from dual evaluations: lanes 0..5 along a_adv, lanes 6..11 along y)
__device__ void fle_adj(Adj& s, int lane) {
  const float h = c_misc[0];
  for (int k = 0; k < NFLE; k++) {
    const int b = c_flebody[k], dof = fle_dof(k, lane);
    float pc[3], qk[4], cw[3], cv[3];
    fle_pose(k, s.Q[b], s.X[b], pc, qk);
    fl_col(dof, s.Q, s.X, pc, qk, cw, cv);
    const int bj = dof >= 0 ? c_dofbody[dof] : 1;
    const bool frot = dof >= 0 && JT_OF(bj) == JFREE && dof - c_dadr[bj] >= 3;  // a free root's rotation dof
    float x[4] = {0.f, 0.f, 0.f, 0.f};  // the seeds: v, lambda, y, a_adv
    if (dof >= 0) { x[0] = s.v[dof]; x[1] = s.lam[dof]; x[2] = -s.ny[dof]; x[3] = s.a[dof] - s.at[dof]; }
    float T[4][6], P[4][6];
    for (int q = 0; q < 4; q++)
      for (int c = 0; c < 6; c++) {
        const float inc = fl_scan((c < 3 ? cw[c] : cv[c - 3]) * x[q], lane);
        T[q][c] = __shfl_sync(0xffffffffu, inc, 31);
        float ex = __shfl_up_sync(0xffffffffu, inc, 1);
        ex = lane ? ex : 0.f;
        const float e3 = __shfl_sync(0xffffffffu, ex, 3);
        P[q][c] = frot ? e3 : ex;
      }
    float wb[3], l[3], a[3], K[4][6], val[6], col[6], sec[6], J[6][6], Bn[6][6];
    qrot_inv(qk, c_flwind, wb);
    for (int i = 0; i < 3; i++) { a[i] = T[0][i]; l[i] = T[0][3 + i] - wb[i]; P[0][3 + i] -= wb[i]; }
#if FL_IMPL
    const bool fr = FLE_FG && c_fle[FLE_W * k + 26] != 0.f;  // (a standalone free body's geom: unsymmetrized)
    const float* d1 = lane < 6 ? T[3] : T[2];
    fle_eval(k, a, l, d1, lane < 12 ? lane % 6 : -1, val, col, sec);
    const float* other = lane < 6 ? T[2] : T[3];
    const float g = lane < 12 ? dot3(other, sec) + dot3(other + 3, sec + 3) : 0.f;
#else
    const float z[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    fle_eval(k, a, l, z, lane < 6 ? lane : -1, val, col, sec);
#endif
    fle_bsym(col, J, Bn);
    for (int j = 0; j < 6; j++) {
      float x0 = 0.f;
      for (int r = 0; r < 6; r++) x0 -= J[r][j] * T[1][r];  // velocity: -J' T_lam
#if FL_IMPL
      const float gA = __shfl_sync(0xffffffffu, g, j), gY = __shfl_sync(0xffffffffu, g, 6 + j);
      x0 -= fr ? h * gA : 0.5f * h * (gA + gY);  // h d(y' Bn a_adv) (fr: Bn = -J)
      float k2 = 0.f, k3 = 0.f;
      for (int r = 0; r < 6; r++) {
        k2 += (fr ? -J[j][r] : Bn[j][r]) * T[3][r];
        k3 += (fr ? -J[r][j] : Bn[j][r]) * T[2][r];
      }
      K[2][j] = h * k2;  // y
      K[3][j] = h * k3;  // a_adv
#else
      K[2][j] = K[3][j] = 0.f;
#endif
      K[0][j] = x0;
      K[1][j] = -val[j];  // lambda
    }
    if (dof >= 0) {
      s.Pv[dof] += dot3(cw, K[0]) + dot3(cv, K[0] + 3);
      float g2 = 0.f, u[3], u2[3];
      for (int q = 0; q < (FL_IMPL ? 4 : 2); q++) {
        cross(P[q], K[q], u);
        cross(P[q] + 3, K[q] + 3, u2);
        g2 += dot3(cw, u) + dot3(cw, u2);
        cross(P[q], K[q] + 3, u);
        g2 += dot3(cv, u);
      }
      s.Pq[dof] -= g2;
    }
    __syncwarp();
  }
}
"""


SUBSTEP_ANCHOR = "template <int PHASE = 0, class S>\n__device__ void substep_pre(S& s, const float* ctrl, int lane, float* rec) {\n"
FWD_CALL = "    body_force(b, Qb, Wb, ALb, Ab, ip, Fb, Nb"
MATRIX_AT = "  SUBPROF(17);\n"
POST_L = "  for (int e = lane; e < NTRI; e += 32) s.L[e] = s.M[e];\n"
STATE = (
    ("  float M[NTRI], L[NTRI];  // mass matrix and Cholesky scratch, packed lower triangles TRI(i, j)\n",
     "  float fl[NTRI];  // the fluid drag's velocity derivative D (forest_engine.fluid)\n", 1),
    ("  float *qpos, *qvel;  // the kernel's outputs (implicitfast only)\n",
     "  const float* fl;  // in Hand (forest_engine.fluid)\n", 1),
    ("struct Hand {\n  float M[NTRI], qsm[NV], qacc0[NV];\n", "  float fl[NTRI];  // (forest_engine.fluid)\n", 1),
    ("  float* M;  // in Hand (the stores of the CRB, the loads of qacc_smooth's factorization)\n",
     "  float* fl;  // in Hand (forest_engine.fluid)\n", 1),
)
ADJ_DEF_ANCHOR = "// A1 / A2, from abar = a_adv bar: y = Q^-1 a_adv bar (L_Q)"
ADJ_SOLVE_Q = "  APROF(APROF_SOLVE_Q);\n"
ADJ_COMPOSE_ANCHOR = "__device__ void adj_compose(Adj& s, int lane) {\n"
ADJ_COMPOSE_MOTOR = "__device__ void adj_compose(Adj& s, int lane, const float* rec) {\n"
FG_A = "    for (int j = 0; j < 6; j++) A[i][j] = s.M[i >= j ? TRI(d0 + i, d0 + j) : TRI(d0 + j, d0 + i)];\n"
FG_G = "    for (int j = 0; j < 3; j++) A[i][3 + j] += G[3 * i + j];\n"
FG_U = "    float r[3], B[9];  // B = I + Z_r' (3 x 3), r = a_adv bar_r - Z_l' a_adv bar_l\n"
FG_COLS = "  fg_adj_cols(s, s.y, s.lam, s.ny, lane);\n"
HOST_PRE = "    s.M = g.M; s.con_dist = g.con_dist;"
HOST_POST = "    s.oforce = k == nsub - 1 ? fo : nullptr;"


def _once(src, a, b, n=1):
    c = src.count(a)
    if c != n:
        raise RuntimeError(f"forest_engine.fluid: anchor found {c} times, expected {n}: {a[:70]!r}")
    return src.replace(a, b)


def _free_ellipsoids(m):
    from nablaengine.forest_engine import free_gyro
    t = table(m, True)[0]
    return bool(set(free_gyro.bodies(m)) & set(t[:, 0].astype(int).tolist()))


def _shared(boxes):
    if boxes:
        return "", ""
    a, b = FWD_DEVICE.index("// the column of dof"), FWD_DEVICE.index("#if FL_IMPL\n// substep_pre")
    fwd = ("\n#define FL_IMPL @FL_IMPL@  // implicitfast: the drag's velocity derivative in the update's matrix\n"
           "DKC float c_flwind[3];\n" + FWD_DEVICE[a:b])
    a, b = ADJ_DEVICE.index("#if DK_ADJ_WARPS == 2"), ADJ_DEVICE.index("#if FL_IMPL\n// A1")
    c, d = ADJ_DEVICE.index("// a warp's inclusive prefix sum"), ADJ_DEVICE.index("// A8 (adj_compose)")
    return fwd, "\n" + ADJ_DEVICE[a:b] + ADJ_DEVICE[c:d]


WIDE_MATRIX = r"""template <class S>
__device__ void fluid_matrix(S& s, int lane) {  // (two columns per lane: forest_engine.fluid, MAX_CHAIN_WIDE)
  for (int e = lane; e < NTRI; e += 32) s.fl[e] = 0.f;
  __syncwarp();
  for (int k = 0; k < NFLB; k++) {
    const int b = c_flbody[k];
    int dof[2];
    float pc[3], qk[4], cw[2][3], cv[2][3], qd[2], wb[3], l[3], a[3], Bl[3], Ba[3];
    fl_pose(k, s.Q[b], s.X[b], pc, qk);
    for (int g = 0; g < 2; g++) {
      dof[g] = fl_dof(k, lane + 32 * g);
      fl_col(dof[g], s.Q, s.X, pc, qk, cw[g], cv[g]);
      qd[g] = dof[g] >= 0 ? s.qvel[dof[g]] : 0.f;
    }
    qrot_inv(qk, c_flwind, wb);
    for (int i = 0; i < 3; i++) {
      a[i] = warp_sum(cw[0][i] * qd[0] + cw[1][i] * qd[1]);
      l[i] = warp_sum(cv[0][i] * qd[0] + cv[1][i] * qd[1]) - wb[i];
    }
    fl_bdiag(k, l, a, Bl, Ba);
    const int n = __popc(__ballot_sync(0xffffffffu, dof[0] >= 0)) + __popc(__ballot_sync(0xffffffffu, dof[1] >= 0));
    for (int r = 0; r < n; r++) {
      const int rl = r & 31, rg = r >> 5;
      float rw[3], rv[3];
      for (int i = 0; i < 3; i++) {
        rw[i] = __shfl_sync(0xffffffffu, rg ? cw[1][i] : cw[0][i], rl);
        rv[i] = __shfl_sync(0xffffffffu, rg ? cv[1][i] : cv[0][i], rl);
      }
      const int dr = __shfl_sync(0xffffffffu, rg ? dof[1] : dof[0], rl);
      for (int g = 0; g < 2; g++)
        if (lane + 32 * g <= r) {
          float x = 0.f;
          for (int i = 0; i < 3; i++) x += Ba[i] * rw[i] * cw[g][i] + Bl[i] * rv[i] * cv[g][i];
          s.fl[TRI(dr, dof[g])] += x;
        }
    }
    __syncwarp();
  }
}
"""
WIDE_DY = r"""__device__ void fluid_dy(Adj& s, int lane) {  // (two columns per lane: forest_engine.fluid, MAX_CHAIN_WIDE)
  for (int i = lane; i < NV; i += 32) s.lam[i] = 0.f;
  __syncwarp();
  for (int k = 0; k < NFLB; k++) {
    const int b = c_flbody[k];
    int dof[2];
    float pc[3], qk[4], cw[2][3], cv[2][3], qd[2], yd[2], wb[3], l[3], a[3], ya[3], yl[3], Bl[3], Ba[3];
    fl_pose(k, s.Q[b], s.X[b], pc, qk);
    for (int g = 0; g < 2; g++) {
      dof[g] = fl_dof(k, lane + 32 * g);
      fl_col(dof[g], s.Q, s.X, pc, qk, cw[g], cv[g]);
      qd[g] = dof[g] >= 0 ? s.v[dof[g]] : 0.f;
      yd[g] = dof[g] >= 0 ? s.y[dof[g]] : 0.f;
    }
    qrot_inv(qk, c_flwind, wb);
    for (int i = 0; i < 3; i++) {
      a[i] = warp_sum(cw[0][i] * qd[0] + cw[1][i] * qd[1]);
      l[i] = warp_sum(cv[0][i] * qd[0] + cv[1][i] * qd[1]) - wb[i];
      ya[i] = warp_sum(cw[0][i] * yd[0] + cw[1][i] * yd[1]);
      yl[i] = warp_sum(cv[0][i] * yd[0] + cv[1][i] * yd[1]);
    }
    fl_bdiag(k, l, a, Bl, Ba);
    for (int g = 0; g < 2; g++)
      if (dof[g] >= 0) {
        float x = 0.f;
        for (int i = 0; i < 3; i++) x += Ba[i] * ya[i] * cw[g][i] + Bl[i] * yl[i] * cv[g][i];
        s.lam[dof[g]] += x;
      }
    __syncwarp();
  }
}
"""
WIDE_ADJ = r"""__device__ void fluid_adj(Adj& s, int lane) {  // (two columns per lane: forest_engine.fluid, MAX_CHAIN_WIDE)
  const float h = c_misc[0];
  for (int k = 0; k < NFLB; k++) {
    const int b = c_flbody[k];
    int dof[2];
    float pc[3], qk[4], cw[2][3], cv[2][3], x[2][4];
    bool frot[2];
    fl_pose(k, s.Q[b], s.X[b], pc, qk);
    for (int g = 0; g < 2; g++) {
      dof[g] = fl_dof(k, lane + 32 * g);
      fl_col(dof[g], s.Q, s.X, pc, qk, cw[g], cv[g]);
      const int bj = dof[g] >= 0 ? c_dofbody[dof[g]] : 1;
      frot[g] = dof[g] >= 0 && JT_OF(bj) == JFREE && dof[g] - c_dadr[bj] >= 3;  // a free root's rotation dof
      for (int q = 0; q < 4; q++) x[g][q] = 0.f;
      if (dof[g] >= 0) {
        x[g][0] = s.v[dof[g]]; x[g][1] = s.lam[dof[g]]; x[g][2] = -s.ny[dof[g]]; x[g][3] = s.a[dof[g]] - s.at[dof[g]];
      }
    }
    float T[4][6], P[2][4][6];  // per seed: the twist (box frame) and each column's exclusive prefix over the chain
    for (int q = 0; q < 4; q++)
      for (int c = 0; c < 6; c++) {
        const float i0 = fl_scan((c < 3 ? cw[0][c] : cv[0][c - 3]) * x[0][q], lane);
        const float t0 = __shfl_sync(0xffffffffu, i0, 31);
        const float i1 = fl_scan((c < 3 ? cw[1][c] : cv[1][c - 3]) * x[1][q], lane) + t0;
        T[q][c] = __shfl_sync(0xffffffffu, i1, 31);
        float e0 = __shfl_up_sync(0xffffffffu, i0, 1), e1 = __shfl_up_sync(0xffffffffu, i1, 1);
        e0 = lane ? e0 : 0.f;
        e1 = lane ? e1 : t0;
        const float e3 = __shfl_sync(0xffffffffu, e0, 3);  // (the free root's translation columns)
        P[0][q][c] = frot[0] ? e3 : e0;
        P[1][q][c] = frot[1] ? e3 : e1;
      }
    float wb[3], l[3], a[3], f[3], t[3], Bl[3], Ba[3], K[4][6];
    qrot_inv(qk, c_flwind, wb);
    for (int i = 0; i < 3; i++) {
      a[i] = T[0][i]; l[i] = T[0][3 + i] - wb[i]; P[0][0][3 + i] -= wb[i]; P[1][0][3 + i] -= wb[i];
    }
    fl_drag(k, l, a, f, t);
    fl_bdiag(k, l, a, Bl, Ba);
    const float* c = c_flb + FL_W * k;
    for (int i = 0; i < 3; i++) {
      const float sl = (float)((l[i] > 0.f) - (l[i] < 0.f)), sa = (float)((a[i] > 0.f) - (a[i] < 0.f));
      K[0][i] = Ba[i] * T[1][i];  // velocity
      K[0][3 + i] = Bl[i] * T[1][3 + i];
      K[1][i] = -t[i];  // lambda
      K[1][3 + i] = -f[i];
#if FL_IMPL
      K[0][i] += 2.f * h * c[12 + i] * sa * T[2][i] * T[3][i];
      K[0][3 + i] += 2.f * h * c[8 + i] * sl * T[2][3 + i] * T[3][3 + i];
      K[2][i] = h * Ba[i] * T[3][i];  // y
      K[2][3 + i] = h * Bl[i] * T[3][3 + i];
      K[3][i] = h * Ba[i] * T[2][i];  // a_adv
      K[3][3 + i] = h * Bl[i] * T[2][3 + i];
#else
      (void)sl; (void)sa; (void)c;
      K[2][i] = K[2][3 + i] = K[3][i] = K[3][3 + i] = 0.f;
#endif
    }
    for (int g = 0; g < 2; g++)
      if (dof[g] >= 0) {
        s.Pv[dof[g]] += dot3(cw[g], K[0]) + dot3(cv[g], K[0] + 3);
        float gg = 0.f, u[3], u2[3];
        for (int q = 0; q < (FL_IMPL ? 4 : 2); q++) {
          cross(P[g][q], K[q], u);
          cross(P[g][q] + 3, K[q] + 3, u2);
          gg += dot3(cw[g], u) + dot3(cw[g], u2);
          cross(P[g][q], K[q] + 3, u);
          gg += dot3(cv[g], u);
        }
        s.Pq[dof[g]] -= gg;
      }
    __syncwarp();
  }
}
"""


DEEP_MATRIX = r"""template <class S>
__device__ void fluid_matrix(S& s, int lane) {  // (FLG columns per lane: forest_engine.fluid, MAX_CHAIN_DEEP)
  for (int e = lane; e < NTRI; e += 32) s.fl[e] = 0.f;
  __syncwarp();
  for (int k = 0; k < NFLB; k++) {
    const int b = c_flbody[k];
    int dof[FLG];
    float pc[3], qk[4], cw[FLG][3], cv[FLG][3], qd[FLG], wb[3], l[3], a[3], Bl[3], Ba[3];
    fl_pose(k, s.Q[b], s.X[b], pc, qk);
#pragma unroll
    for (int g = 0; g < FLG; g++) {
      dof[g] = fl_dof(k, lane + 32 * g);
      fl_col(dof[g], s.Q, s.X, pc, qk, cw[g], cv[g]);
      qd[g] = dof[g] >= 0 ? s.qvel[dof[g]] : 0.f;
    }
    qrot_inv(qk, c_flwind, wb);
    for (int i = 0; i < 3; i++) {
      float sa = 0.f, sl = 0.f;
#pragma unroll
      for (int g = 0; g < FLG; g++) { sa += cw[g][i] * qd[g]; sl += cv[g][i] * qd[g]; }
      a[i] = warp_sum(sa);
      l[i] = warp_sum(sl) - wb[i];
    }
    fl_bdiag(k, l, a, Bl, Ba);
    int n = 0;
#pragma unroll
    for (int g = 0; g < FLG; g++) n += __popc(__ballot_sync(0xffffffffu, dof[g] >= 0));
    for (int r = 0; r < n; r++) {
      const int rl = r & 31, rg = r >> 5;
      float rw[3], rv[3], sw[3], sv[3];
      int sd = dof[0];
      for (int i = 0; i < 3; i++) { sw[i] = cw[0][i]; sv[i] = cv[0][i]; }
#pragma unroll
      for (int g = 1; g < FLG; g++)
        if (rg == g) {
          sd = dof[g];
          for (int i = 0; i < 3; i++) { sw[i] = cw[g][i]; sv[i] = cv[g][i]; }
        }
      for (int i = 0; i < 3; i++) {
        rw[i] = __shfl_sync(0xffffffffu, sw[i], rl);
        rv[i] = __shfl_sync(0xffffffffu, sv[i], rl);
      }
      const int dr = __shfl_sync(0xffffffffu, sd, rl);
#pragma unroll
      for (int g = 0; g < FLG; g++)
        if (lane + 32 * g <= r) {
          float x = 0.f;
          for (int i = 0; i < 3; i++) x += Ba[i] * rw[i] * cw[g][i] + Bl[i] * rv[i] * cv[g][i];
          s.fl[TRI(dr, dof[g])] += x;
        }
    }
    __syncwarp();
  }
}
"""
DEEP_DY = r"""__device__ void fluid_dy(Adj& s, int lane) {  // (FLG columns per lane: forest_engine.fluid, MAX_CHAIN_DEEP)
  for (int i = lane; i < NV; i += 32) s.lam[i] = 0.f;
  __syncwarp();
  for (int k = 0; k < NFLB; k++) {
    const int b = c_flbody[k];
    int dof[FLG];
    float pc[3], qk[4], cw[FLG][3], cv[FLG][3], qd[FLG], yd[FLG], wb[3], l[3], a[3], ya[3], yl[3], Bl[3], Ba[3];
    fl_pose(k, s.Q[b], s.X[b], pc, qk);
#pragma unroll
    for (int g = 0; g < FLG; g++) {
      dof[g] = fl_dof(k, lane + 32 * g);
      fl_col(dof[g], s.Q, s.X, pc, qk, cw[g], cv[g]);
      qd[g] = dof[g] >= 0 ? s.v[dof[g]] : 0.f;
      yd[g] = dof[g] >= 0 ? s.y[dof[g]] : 0.f;
    }
    qrot_inv(qk, c_flwind, wb);
    for (int i = 0; i < 3; i++) {
      float sa = 0.f, sl = 0.f, ta = 0.f, tl = 0.f;
#pragma unroll
      for (int g = 0; g < FLG; g++) {
        sa += cw[g][i] * qd[g]; sl += cv[g][i] * qd[g]; ta += cw[g][i] * yd[g]; tl += cv[g][i] * yd[g];
      }
      a[i] = warp_sum(sa);
      l[i] = warp_sum(sl) - wb[i];
      ya[i] = warp_sum(ta);
      yl[i] = warp_sum(tl);
    }
    fl_bdiag(k, l, a, Bl, Ba);
#pragma unroll
    for (int g = 0; g < FLG; g++)
      if (dof[g] >= 0) {
        float x = 0.f;
        for (int i = 0; i < 3; i++) x += Ba[i] * ya[i] * cw[g][i] + Bl[i] * yl[i] * cv[g][i];
        s.lam[dof[g]] += x;
      }
    __syncwarp();
  }
}
"""

DEEP_ADJ = r"""__device__ void fluid_adj(Adj& s, int lane) {  // (FLG columns per lane: forest_engine.fluid, MAX_CHAIN_DEEP)
  const float h = c_misc[0];
  for (int k = 0; k < NFLB; k++) {
    const int b = c_flbody[k];
    int dof[FLG];
    float pc[3], qk[4], cw[FLG][3], cv[FLG][3], x[FLG][4];
    bool frot[FLG];
    fl_pose(k, s.Q[b], s.X[b], pc, qk);
#pragma unroll
    for (int g = 0; g < FLG; g++) {
      dof[g] = fl_dof(k, lane + 32 * g);
      fl_col(dof[g], s.Q, s.X, pc, qk, cw[g], cv[g]);
      const int bj = dof[g] >= 0 ? c_dofbody[dof[g]] : 1;
      frot[g] = dof[g] >= 0 && JT_OF(bj) == JFREE && dof[g] - c_dadr[bj] >= 3;  // a free root's rotation dof
      for (int q = 0; q < 4; q++) x[g][q] = 0.f;
      if (dof[g] >= 0) {
        x[g][0] = s.v[dof[g]]; x[g][1] = s.lam[dof[g]]; x[g][2] = -s.ny[dof[g]]; x[g][3] = s.a[dof[g]] - s.at[dof[g]];
      }
    }
    float T[4][6], P[FLG][4][6];  // per seed: the twist (box frame) and each column's exclusive prefix over the chain
    for (int q = 0; q < 4; q++)
      for (int c = 0; c < 6; c++) {
        float t0 = 0.f, e0 = 0.f;
#pragma unroll
        for (int g = 0; g < FLG; g++) {
          const float ig = fl_scan((c < 3 ? cw[g][c] : cv[g][c - 3]) * x[g][q], lane) + t0;
          float eg = __shfl_up_sync(0xffffffffu, ig, 1);
          eg = lane ? eg : t0;
          if (g == 0) e0 = eg;
          P[g][q][c] = eg;
          t0 = __shfl_sync(0xffffffffu, ig, 31);
        }
        T[q][c] = t0;
        const float e3 = __shfl_sync(0xffffffffu, e0, 3);  // (the free root's translation columns)
#pragma unroll
        for (int g = 0; g < FLG; g++)
          if (frot[g]) P[g][q][c] = e3;
      }
    float wb[3], l[3], a[3], f[3], t[3], Bl[3], Ba[3], K[4][6];
    qrot_inv(qk, c_flwind, wb);
    for (int i = 0; i < 3; i++) {
      a[i] = T[0][i]; l[i] = T[0][3 + i] - wb[i];
#pragma unroll
      for (int g = 0; g < FLG; g++) P[g][0][3 + i] -= wb[i];
    }
    fl_drag(k, l, a, f, t);
    fl_bdiag(k, l, a, Bl, Ba);
    const float* c = c_flb + FL_W * k;
    for (int i = 0; i < 3; i++) {
      const float sl = (float)((l[i] > 0.f) - (l[i] < 0.f)), sa = (float)((a[i] > 0.f) - (a[i] < 0.f));
      K[0][i] = Ba[i] * T[1][i];  // velocity
      K[0][3 + i] = Bl[i] * T[1][3 + i];
      K[1][i] = -t[i];  // lambda
      K[1][3 + i] = -f[i];
#if FL_IMPL
      K[0][i] += 2.f * h * c[12 + i] * sa * T[2][i] * T[3][i];
      K[0][3 + i] += 2.f * h * c[8 + i] * sl * T[2][3 + i] * T[3][3 + i];
      K[2][i] = h * Ba[i] * T[3][i];  // y
      K[2][3 + i] = h * Bl[i] * T[3][3 + i];
      K[3][i] = h * Ba[i] * T[2][i];  // a_adv
      K[3][3 + i] = h * Bl[i] * T[2][3 + i];
#else
      (void)sl; (void)sa; (void)c;
      K[2][i] = K[2][3 + i] = K[3][i] = K[3][3 + i] = 0.f;
#endif
    }
#pragma unroll
    for (int g = 0; g < FLG; g++)
      if (dof[g] >= 0) {
        s.Pv[dof[g]] += dot3(cw[g], K[0]) + dot3(cv[g], K[0] + 3);
        float gg = 0.f, u[3], u2[3];
        for (int q = 0; q < (FL_IMPL ? 4 : 2); q++) {
          cross(P[g][q], K[q], u);
          cross(P[g][q] + 3, K[q] + 3, u2);
          gg += dot3(cw[g], u) + dot3(cw[g], u2);
          cross(P[g][q], K[q] + 3, u);
          gg += dot3(cv[g], u);
        }
        s.Pq[dof[g]] -= gg;
      }
    __syncwarp();
  }
}
"""


def _swap(text, start, end, new):
    i = text.index(start)
    j = text.index(end, i)
    return text[:i] + new + text[j:]


def _wide(fdev, adev, w=MAX_CHAIN_WIDE):
    if w > MAX_CHAIN_WIDE:
        mat, dy, adj = DEEP_MATRIX, DEEP_DY, DEEP_ADJ
        g = -(-w // 32)
        mat = f"#define FLG {g}  // columns per lane (forest_engine.fluid: a box chain of {w} dofs)\n" + mat
    else:
        mat, dy, adj = WIDE_MATRIX, WIDE_DY, WIDE_ADJ
    fdev = _swap(fdev, "template <class S>\n__device__ void fluid_matrix(", "#endif\n", mat)
    adev = _swap(adev, "__device__ void fluid_dy(", "#endif\n", dy)
    adev = _swap(adev, "__device__ void fluid_adj(", "\n}\n", adj.rstrip("\n").rsplit("\n}", 1)[0])
    return fdev, adev


LINEAR_EDITS = (("    f[i] = -(c[7] + c[8 + i]", "    f[i] = -(c[15 + i] + c[8 + i]"),
                ("    t[i] = -(c[11] + c[12 + i]", "    t[i] = -(c[18 + i] + c[12 + i]"),
                ("    Bl[i] = c[7] + 2.f", "    Bl[i] = c[15 + i] + 2.f"),
                ("    Ba[i] = c[11] + 2.f", "    Ba[i] = c[18 + i] + 2.f"))


def apply(src, m, bam=None):
    """The final engine text (adjoint.cuda_source, after free_gyro) with the fluid edits; unchanged without fluid
    forces (applies(m) False). A model with inertia boxes only gets the box block alone (the text of the box-only
    engine); ellipsoid geoms add their block (ELL_FWD / ELL_ADJ)."""
    if not applies(m):
        return src
    check(m, bam)
    impl = implicit(m)
    bx, el = boxes_on(m), ellipsoids_on(m)
    fdev, adev = _shared(bx)
    if bx:
        t, adr, ch, w = table(m)
        fdev += (FWD_DEVICE.replace("@NFLB@", str(len(t))).replace("@FLCH@", str(w)).replace("@FL_W@", str(fl_w(m))))
        if fl_w(m) == FLA_W:
            for a, b in LINEAR_EDITS:
                fdev = _once(fdev, a, b)
        adev += ADJ_DEVICE
        if w > MAX_CHAIN:
            fdev, adev = _wide(fdev, adev, w)
    if el:
        t, adr, ch, w = table(m, True)
        fdev += (ELL_FWD.replace("@NFLE@", str(len(t))).replace("@FLECH@", str(w)).replace("@FLE_W@", str(FLE_W))
                 .replace("@FLE_ZERO@", "0" if bx else "1"))
        adev += ELL_ADJ
    fdev = fdev.replace("@FL_IMPL@", "1" if impl else "0")
    src = _once(src, SUBSTEP_ANCHOR, fdev + SUBSTEP_ANCHOR)
    i = src.find(FWD_CALL)
    if i < 0 or src.find(FWD_CALL, i + 1) >= 0:
        raise RuntimeError("forest_engine.fluid: substep_pre's body_force call not found once")
    j = src.index("\n", i) + 1
    call = ("    fluid_apply(b, Qb, Wb, s.V[b], Fb, Nb);  // (forest_engine.fluid: s.V[b] still the twist)\n" if bx else "")
    call += "    fle_apply(b, Qb, Wb, s.V[b], Fb, Nb);  // (forest_engine.fluid, ellipsoid geoms)\n" if el else ""
    src = src[:j] + call + src[j:]
    src = _once(src, ADJ_DEF_ANCHOR, adev + ADJ_DEF_ANCHOR)
    head = ADJ_COMPOSE_ANCHOR if ADJ_COMPOSE_ANCHOR in src else ADJ_COMPOSE_MOTOR
    src = _once(src, head, head + ("  fluid_adj(s, lane);  // (forest_engine.fluid)\n" if bx else "")
                + ("  fle_adj(s, lane);  // (forest_engine.fluid, ellipsoid geoms)\n" if el else ""))
    if impl:
        for a, b, n in STATE:
            src = _once(src, a, a + b, n)
        src = _once(src, MATRIX_AT, ("  fluid_matrix(s, lane);  // (forest_engine.fluid)\n" if bx else "")
                    + ("  fle_matrix(s, lane);  // (forest_engine.fluid, ellipsoid geoms)\n" if el else "") + MATRIX_AT)
        if POST_L in src:
            src = _once(src, POST_L, POST_L.replace("s.M[e];", "s.M[e] + h * s.fl[e];  // (forest_engine.fluid: + h D)"))
        else:
            from nablaengine.forest_engine import nv128
            post = nv128.COPY_SITES[1][1]
            src = _once(src, post, post + "  for (int e = lane; e < NTRI; e += 32) s.L[e] += h * s.fl[e];"
                        "  // (forest_engine.fluid: + h D)\n  __syncwarp();\n")
        src = _once(src, ADJ_SOLVE_Q, ("  fluid_dy(s, lane);  // a* bar -= h D y (forest_engine.fluid)\n" if bx else "")
                    + ("  fle_dy(s, lane);  // (forest_engine.fluid, ellipsoid geoms)\n" if el else "")
                    + "  for (int i = lane; i < NV; i += 32) s.abar[i] -= h * s.lam[i];\n  __syncwarp();\n" + ADJ_SOLVE_Q)
        if "fg_solve(" in src:
            src = _once(src, FG_A, FG_A.replace("];\n", "] + h * s.fl[i >= j ? TRI(d0 + i, d0 + j) : TRI(d0 + j, "
                                                        "d0 + i)];  // (forest_engine.fluid)\n"))
            if el and _free_ellipsoids(m):
                src = _once(src, FG_G, FG_G + "  fle_free_skew(c_dofbody[d0], s.qpos + c_fg_qadr[f], s.qvel + d0, h, A);"
                            "  // (forest_engine.fluid)\n")
                src = _once(src, FG_U, "    if (fle_free_on(d0)) continue;  // (forest_engine.fluid: fle_free_u)\n" + FG_U)
                src = _once(src, FG_COLS, "  fle_free_u(s, lane);  // (forest_engine.fluid)\n" + FG_COLS)
    return src


def host(text, m):
    """host.KERNEL with the split forward's hand-over of the fluid matrix (k_pre writes it into Hand, k_post reads
    it); unchanged without fluid forces or under Euler."""
    if not (applies(m) and implicit(m)):
        return text
    text = _once(text, HOST_PRE, "    s.fl = g.fl;  // (forest_engine.fluid)\n" + HOST_PRE, 2)
    return _once(text, HOST_POST, "    s.fl = g.fl;  // (forest_engine.fluid)\n" + HOST_POST)
