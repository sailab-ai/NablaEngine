"""Gate: fixed-ratio mimic joints on the forest engine (PhysicsParams(mimic=True), forest_engine.mimic).

  python scripts/forest/mimic_check.py [--model MODEL.xml|.mjb] [--states 64] [--substeps 4] [--grad 8]
      [--iterations N] [--out runs/mimic/NAME.json]

Default model: a built-in gripper (a hinge wrist, two fingers of three hinges whose second and third joints follow the
first by joint equalities with fixed ratios, one of them a chain, limits on the followers) holding a free box above a
floor; --model: any MJCF / .mjb with such equalities (the XML through nablaengine.envs.convert.to_engine). States:
MuJoCo C (float64) rollouts with random piecewise-constant finger targets, projected onto the coupling
(forest_engine.mimic.project) so that every reference starts from the same state.

Checks (exit 1 on a failure):
  coupling  the step's output satisfies q_f = A + R q_l, v_f = R v_l (max |residual| < 1e-5, 1e-3 for qvel)
  forward   the engine with the switch against the reduced-coordinate reference (reduced_step): MuJoCo C (float64) on
            the model with the mimic equalities inactive gives M, the smooth force and the constraint rows (J, D, aref:
            contacts, limits, other equalities), the input state projected onto the coupling, then MuJoCo's primal
            cost minimized over qacc = T b (Newton with exact line search, to |grad| < 1e-12), implicitfast's
            (M + h kv) solve in the same coordinates (standalone free bodies: MuJoCo's mj_implicit, for its gyroscopic
            block), the semi-implicit position update and the projection; per-world
            max |qvel error|; reported with the engine without the switch against MuJoCo C with the equalities as
            rows (the build's usual accuracy against C) and MuJoCo C's equality model against the reference (the
            equality rows' softness). Fails when the median exceeds max(1e-3, 3 x the switch-off median).
  grad      the VJP of (qpos', qvel') with random cotangents against central differences of the reduced reference
            (float64, eps 1e-6) over the hinge / slide qpos entries, qvel and ctrl (relative error of the vector); fails
            when the median exceeds 2e-2
  off       the build without the switch has no mimic text, and the switch's copy of the model has the mimic
            equalities' rows removed
Prints one JSON object (and writes it to --out). The library builds go to the package cache as usual.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[2]

GRIPPER = """<mujoco model="mimic_gripper">
  <option timestep="0.004" iterations="20" integrator="implicitfast"/>
  <default><geom friction="1 0.005 0.0001" solref="0.01 1"/><joint damping="0.05" armature="0.001"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="base" pos="0 0 0.25">
      <joint name="wrist" type="hinge" axis="0 0 1" range="-1 1" frictionloss="0.02"/>
      <geom name="palm" type="box" size="0.03 0.04 0.01" mass="0.3"/>
      <body name="a1" pos="0 0.035 -0.01">
        <joint name="a1" type="hinge" axis="1 0 0" range="-0.2 1.2"/>
        <geom name="a1" type="capsule" fromto="0 0 0 0 0 -0.04" size="0.008" mass="0.03"/>
        <body name="a2" pos="0 0 -0.04">
          <joint name="a2" type="hinge" axis="1 0 0" range="-0.25 1.35"/>
          <geom name="a2" type="capsule" fromto="0 0 0 0 0 -0.035" size="0.007" mass="0.02"/>
          <body name="a3" pos="0 0 -0.035">
            <joint name="a3" type="hinge" axis="1 0 0" range="-0.3 1.3"/>
            <geom name="a3" type="capsule" fromto="0 0 0 0 0 -0.03" size="0.006" mass="0.01"/>
          </body>
        </body>
      </body>
      <body name="b1" pos="0 -0.035 -0.01">
        <joint name="b1" type="hinge" axis="-1 0 0" range="-0.2 1.2"/>
        <geom name="b1" type="capsule" fromto="0 0 0 0 0 -0.04" size="0.008" mass="0.03"/>
        <body name="b2" pos="0 0 -0.04">
          <joint name="b2" type="hinge" axis="-1 0 0" range="-0.25 1.35"/>
          <geom name="b2" type="capsule" fromto="0 0 0 0 0 -0.035" size="0.007" mass="0.02"/>
        </body>
      </body>
    </body>
    <body name="box" pos="0 0 0.17">
      <freejoint/>
      <geom name="box" type="box" size="0.02 0.02 0.02" mass="0.05"/>
    </body>
  </worldbody>
  <contact>
    <pair geom1="box" geom2="floor"/>
    <pair geom1="box" geom2="a1"/><pair geom1="box" geom2="a2"/><pair geom1="box" geom2="a3"/>
    <pair geom1="box" geom2="b1"/><pair geom1="box" geom2="b2"/><pair geom1="box" geom2="palm"/>
  </contact>
  <equality>
    <joint joint1="a2" joint2="a1" polycoef="0 1.1 0 0 0" solref="0.005" solimp="0.95 0.99"/>
    <joint joint1="a3" joint2="a2" polycoef="0 0.9 0 0 0" solref="0.005" solimp="0.95 0.99"/>
    <joint joint1="b2" joint2="b1" polycoef="0 1.05 0 0 0" solref="0.005" solimp="0.95 0.99"/>
  </equality>
  <actuator>
    <position name="wrist" joint="wrist" kp="5" ctrlrange="-1 1"/>
    <position name="a1" joint="a1" kp="2" ctrlrange="-0.2 1.2"/>
    <position name="b1" joint="b1" kp="2" ctrlrange="-0.2 1.2"/>
  </actuator>
</mujoco>
"""


def load(path):
    from nablaengine.envs import convert
    if path is None:
        return convert.to_engine(GRIPPER, {}).model
    p = Path(path).resolve()
    if p.suffix == ".mjb":
        return mujoco.MjModel.from_binary_path(str(p))
    assets = {str(q.relative_to(p.parent)): q.read_bytes() for q in p.parent.rglob("*.xml")}
    cwd = os.getcwd()
    os.chdir(p.parent)
    try:
        return convert.to_engine(p.read_text(), assets).model
    finally:
        os.chdir(cwd)


FOOT_PAIRS = {"gripper": [0]}


def load_scene(name):
    """scripts/compat_pairs.py's loader: the built-in gripper ("gripper") as convert.to_engine's result."""
    from nablaengine.envs import convert
    if name != "gripper":
        raise KeyError(name)
    return convert.to_engine(GRIPPER, {})


def corpus(m, n, seed):
    """n float64 MuJoCo C states: random piecewise-constant ctrl in the ctrl ranges (0.06 s), sampled after 0.1 s."""
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    lo, hi = m.actuator_ctrlrange.T
    lim = m.actuator_ctrllimited.astype(bool)
    lo, hi = np.where(lim, lo, -0.5), np.where(lim, hi, 0.5)
    Q, V, U = [], [], []
    hold = max(1, int(0.06 / m.opt.timestep))
    while len(Q) < n:
        mujoco.mj_resetData(m, d)
        if m.nkey:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        for t in range(int(0.4 / m.opt.timestep)):
            if t % hold == 0:
                d.ctrl[:] = rng.uniform(lo, hi)
            mujoco.mj_step(m, d)
            if t * m.opt.timestep > 0.1 and rng.random() < 0.08 and len(Q) < n:
                Q.append(d.qpos.copy()); V.append(d.qvel.copy()); U.append(d.ctrl.copy())
    return np.array(Q), np.array(V), np.array(U)


def copy_model(m):
    import copy
    return copy.copy(m)


def tighten(mm):
    mm.opt.tolerance, mm.opt.ls_tolerance, mm.opt.iterations, mm.opt.ls_iterations = 1e-12, 1e-12, 200, 100


def c_steps(mm, q, v, u, S):
    d = mujoco.MjData(mm)
    Q, V = [], []
    for i in range(len(q)):
        mujoco.mj_resetData(mm, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q[i], v[i], u[i]
        for _ in range(S):
            mujoco.mj_step(mm, d)
        Q.append(d.qpos.copy()); V.append(d.qvel.copy())
    return np.array(Q), np.array(V)


class Reduced:
    """The reduced-coordinate reference (module docstring): float64 MuJoCo C quantities, qacc = T b."""

    def __init__(self, m, tab):
        self.m = mm = copy_model(m)
        from nablaengine.forest_engine import mimic
        for e, *_ in mimic.candidates(mm):
            mm.eq_active0[e] = 0
        mm.opt.jacobian = int(mujoco.mjtJacobian.mjJAC_DENSE)
        if int(mm.opt.cone) != int(mujoco.mjtCone.mjCONE_PYRAMIDAL):
            raise ValueError("the reference: the pyramidal cone")
        self.tab, nv = tab, mm.nv
        T = np.eye(nv)
        for f, l, R, *_ in tab:
            T[f, f], T[f, l] = 0.0, R
        self.T = T[:, [i for i in range(nv) if i not in {f for f, *_ in tab}]]
        self.d = mujoco.MjData(mm)
        K = np.array(mm.dof_damping, float)
        for a in range(mm.nu):
            if int(mm.actuator_trntype[a]) == int(mujoco.mjtTrn.mjTRN_JOINT):
                K[int(mm.jnt_dofadr[mm.actuator_trnid[a, 0]])] -= float(mm.actuator_biasprm[a, 2])
        self.K = np.diag(K)
        self.free = [(int(mm.jnt_qposadr[j]), int(mm.jnt_dofadr[j])) for j in range(mm.njnt)
                     if int(mm.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
                     and int(mm.body_treeid[mm.jnt_bodyid[j]]) >= 0
                     and int(np.sum(mm.dof_treeid == mm.body_treeid[mm.jnt_bodyid[j]])) == 6]

    def project(self, q, v):
        q, v = np.array(q, float), np.array(v, float)
        for f, l, R, qf, ql, A in self.tab:
            q[qf] = A + R * q[ql]; v[f] = R * v[l]
        return q, v

    def substep(self, q, v, u):
        mm, d, T = self.m, self.d, self.T
        q, v = self.project(q, v)
        mujoco.mj_resetData(mm, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, u
        mujoco.mj_forward(mm, d)
        nv, ne = mm.nv, int(d.nefc)
        M = np.zeros((nv, nv)); mujoco.mj_fullM(mm, d, M)
        f = d.qfrc_smooth.copy()
        J = d.efc_J[:ne * nv].reshape(ne, nv) @ T if ne else np.zeros((0, T.shape[1]))
        D, ar = d.efc_D[:ne].copy(), d.efc_aref[:ne].copy()
        ty = d.efc_type[:ne]
        eq = ty == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)
        fl = (ty == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)) | (ty == int(mujoco.mjtConstraint.mjCNSTR_FRICTION_TENDON))
        F = d.efc_frictionloss[:ne].copy()
        Mr, fr = T.T @ M @ T, T.T @ f
        b = np.linalg.solve(Mr, fr)

        def parts(bb):
            """x, the quadratic rows, and the linear frictionloss force -F sign(x) of the saturated ones (MuJoCo's
            primal cost: frictionloss rows quadratic for |x| < F / D, linear beyond)"""
            x = J @ bb - ar
            sat = fl & (np.abs(x) * D > F)
            q = (eq | (x < 0) | fl) & ~sat
            lin = np.where(sat, F * np.sign(x), 0.0)
            return x, q, lin
        for _ in range(100):
            x, a, lin = parts(b)
            g = Mr @ b - fr + J[a].T @ (D[a] * x[a]) + J.T @ lin
            if np.linalg.norm(g) < 1e-12:
                break
            p = -np.linalg.solve(Mr + J[a].T @ (D[a, None] * J[a]), g)
            al, Jp = 1.0, J @ p
            for _ in range(60):
                x, a, lin = parts(b + al * p)
                gg = p @ (Mr @ (b + al * p) - fr) + Jp[a] @ (D[a] * x[a]) + Jp @ lin
                hh = p @ Mr @ p + (Jp[a] ** 2) @ D[a]
                st = gg / hh
                al -= st
                if abs(st) < 1e-15:
                    break
            b = b + al * p
        acc = T @ b
        h = mm.opt.timestep
        adv = T @ np.linalg.solve(T.T @ (M + h * self.K) @ T, T.T @ (M @ acc))
        v1 = v + h * adv
        q1 = q.copy()
        mujoco.mj_integratePos(mm, q1, v1, h)
        if self.free:
            d.qfrc_constraint[:] = M @ acc - f
            mujoco.mj_implicit(mm, d)
            for qa, da in self.free:
                q1[qa:qa + 7], v1[da:da + 6] = d.qpos[qa:qa + 7], d.qvel[da:da + 6]
        return q1, v1

    def steps(self, q, v, u, S):
        q, v = np.array(q, float), np.array(v, float)
        for _ in range(S):
            q, v = self.substep(q, v, u)
        return q, v


def stats(x):
    x = np.asarray(x, float)
    return dict(median=float(np.median(x)), p90=float(np.percentile(x, 90)), max=float(x.max()))


def engine(m, mim, q, v, u, S, grad_n, seed):
    """(q', v', [VJP per state]) for the switch on / off (a separate process per build)."""
    import jax
    import jax.numpy as jnp
    from nablaengine import engines, jax_ffi
    from nablaengine.params import PhysicsParams
    engines.prefer_forest(m)
    info = jax_ffi.init(model=m, foot_pairs=[], params=PhysicsParams(mimic=mim))
    B, it = len(q), int(m.opt.iterations)
    cw = int(info["com_words"])

    def f(qq, vv, uu):
        n = qq.shape[0]
        o = jax_ffi.step(qq, vv, jnp.zeros((n, m.nv), jnp.float32), uu, jnp.ones((n,), jnp.float32),
                         jnp.zeros((n, cw), jnp.float32), substeps=S, iterations=it)
        return o[0], o[1]

    qe, ve = (np.asarray(x) for x in f(jnp.asarray(q, jnp.float32), jnp.asarray(v, jnp.float32),
                                       jnp.asarray(u, jnp.float32)))
    out = dict(qe=qe, ve=ve, grads=[])
    if not mim or not grad_n:
        return out
    rng = np.random.default_rng(seed)
    for k in range(grad_n):
        q1, v1, u1 = (jnp.asarray(x[k:k + 1], jnp.float32) for x in (q, v, u))
        gq, gv = rng.standard_normal(m.nq), rng.standard_normal(m.nv)
        _, pull = jax.vjp(f, q1, v1, u1)
        g = [np.asarray(x[0], float) for x in pull((jnp.asarray(gq[None], jnp.float32),
                                                    jnp.asarray(gv[None], jnp.float32)))]
        out["grads"].append(dict(k=k, gq=gq.tolist(), gv=gv.tolist(), g=[x.tolist() for x in g]))
    return out


def fd_ref(ref, q, v, u, gq, gv, S, eps=1e-6):
    """Central differences of gq . qpos' + gv . qvel' of the reduced reference over hinge / slide qpos, qvel, ctrl."""
    mm = ref.m

    def L(qq, vv, uu):
        a, b = ref.steps(qq, vv, uu, S)
        return float(gq @ a + gv @ b)
    scal = [int(mm.jnt_qposadr[j]) for j in range(mm.njnt) if int(mm.jnt_type[j]) in (2, 3)]
    g_q = np.zeros(mm.nq)
    for i in scal:
        e = np.zeros(mm.nq); e[i] = eps
        g_q[i] = (L(q + e, v, u) - L(q - e, v, u)) / (2 * eps)
    g_v = np.zeros(mm.nv)
    for i in range(mm.nv):
        e = np.zeros(mm.nv); e[i] = eps
        g_v[i] = (L(q, v + e, u) - L(q, v - e, u)) / (2 * eps)
    g_u = np.zeros(mm.nu)
    for i in range(mm.nu):
        e = np.zeros(mm.nu); e[i] = eps
        g_u[i] = (L(q, v, u + e) - L(q, v, u - e)) / (2 * eps)
    return g_q, g_v, g_u, scal


def child(args):
    """One engine build (the process's only library): writes the npz the parent reads."""
    m = load(args.model)
    if args.iterations:
        m.opt.iterations = args.iterations
    z = np.load(args.child_in)
    out = engine(m, args.child_mimic == 1, z["q"], z["v"], z["u"], args.substeps, args.grad, args.seed)
    np.savez(args.child_out, qe=out["qe"], ve=out["ve"], grads=json.dumps(out["grads"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", default=None)
    ap.add_argument("--states", type=int, default=64)
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--grad", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iterations", type=int, default=None, help="the engine's Newton iterations (default: the model's)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--child-in", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--child-out", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--child-mimic", type=int, default=0, help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child_in:
        return child(args)
    import subprocess
    import tempfile
    from nablaengine.params import PhysicsParams
    from nablaengine.forest_engine import mimic
    from nablaengine import engines, jax_ffi
    m = load(args.model)
    engines.prefer_forest(m)
    if args.iterations:
        m.opt.iterations = args.iterations
    S = args.substeps
    q, v, u = corpus(m, args.states, args.seed)
    q, v = mimic.project(m, q, v)
    q, v, u = (np.asarray(x, np.float32) for x in (q, v, u))
    tab = mimic._resolve(m, mimic.candidates(m))
    failures, res = [], dict(model=args.model or "built-in gripper", nv=int(m.nv), neq=int(m.neq), followers=len(tab),
                             states=len(q), substeps=S, iterations=int(m.opt.iterations))
    src0, _, _ = jax_ffi.library_sources(m, [])
    m1 = mimic.model_with_mimic(m, PhysicsParams(mimic=True))
    src1, _, _ = jax_ffi.library_sources(m1, [])
    res["off_text_has_mimic"] = any("mimic_fold" in t for t in src0.values())
    res["on_text_has_mimic"] = any("mimic_fold" in t for t in src1.values())
    from nablaengine.forest_engine import equality
    res["rows_off"], res["rows_on"] = len(equality.rows(m)), len(equality.rows(m1))
    if res["off_text_has_mimic"] or not res["on_text_has_mimic"] or res["rows_on"] != res["rows_off"] - len(tab):
        failures.append("off / text")
    with tempfile.TemporaryDirectory(prefix="mimic_check_") as tmp:
        zin = Path(tmp) / "in.npz"
        np.savez(zin, q=q, v=v, u=u)
        runs = {}
        for mim in (1, 0):
            zo = Path(tmp) / f"out{mim}.npz"
            cmd = [sys.executable, __file__, "--child-in", str(zin), "--child-out", str(zo), "--child-mimic", str(mim),
                   "--substeps", str(S), "--grad", str(args.grad), "--seed", str(args.seed)]
            if args.iterations:
                cmd += ["--iterations", str(args.iterations)]
            if args.model:
                cmd += ["--model", args.model]
            r = subprocess.run(cmd)
            if r.returncode:
                print(json.dumps(dict(error=f"engine child (mimic={mim}) failed")))
                return 1
            z = np.load(zo)
            runs[mim] = dict(qe=z["qe"], ve=z["ve"], grads=json.loads(str(z["grads"])))
    qe, ve = runs[1]["qe"], runs[1]["ve"]
    res["finite"] = bool(np.isfinite(qe).all() and np.isfinite(ve).all())
    cq = max(float(np.abs(qe[:, qf] - (A + R * qe[:, ql])).max()) for f, l, R, qf, ql, A in tab)
    cv = max(float(np.abs(ve[:, f] - R * ve[:, l]).max()) for f, l, R, qf, ql, A in tab)
    res["coupling_residual"] = dict(qpos=cq, qvel=cv)
    if not res["finite"] or cq > 1e-5 or cv > 1e-3:
        failures.append("coupling")
    lead = sorted({l for f, l, *_ in tab})
    other = sorted(set(range(m.nv)) - lead_follow(tab))
    ref = Reduced(m, tab)
    RQ, RV = zip(*(ref.steps(q[i], v[i], u[i], S) for i in range(len(q))))
    RQ, RV = np.array(RQ), np.array(RV)
    own = copy_model(m)
    tighten(own)
    Cq, Cv = c_steps(own, q, v, u, S)

    def err(a, b, idx):
        return np.abs(a[:, idx] - b[:, idx]).max(1)
    fw = res["forward"] = {
        "mimic_vs_reduced": dict(leaders=stats(err(ve, RV, lead)), other=stats(err(ve, RV, other)),
                                 all=stats(err(ve, RV, list(range(m.nv))))),
        "rows_vs_c": dict(leaders=stats(err(runs[0]["ve"], Cv, lead)), other=stats(err(runs[0]["ve"], Cv, other)),
                          all=stats(err(runs[0]["ve"], Cv, list(range(m.nv))))),
        "c_rows_vs_reduced": dict(leaders=stats(err(Cv, RV, lead)), other=stats(err(Cv, RV, other))),
        "mimic_vs_rows": dict(leaders=stats(err(ve, runs[0]["ve"], lead)), other=stats(err(ve, runs[0]["ve"], other))),
        "qpos_mimic_vs_reduced": stats(np.abs(qe - RQ).max(1)),
    }
    if fw["mimic_vs_reduced"]["all"]["median"] > max(1e-3, 3 * fw["rows_vs_c"]["all"]["median"]):
        failures.append("forward")
    cr = []
    for g in runs[1]["grads"]:
        k = g["k"]
        fq, fv, fu, scal = fd_ref(ref, q[k].astype(float), v[k].astype(float), u[k].astype(float),
                                  np.array(g["gq"]), np.array(g["gv"]), S)
        a = np.concatenate([np.array(g["g"][0])[scal], g["g"][1], g["g"][2]])
        b = np.concatenate([fq[scal], fv, fu])
        cr.append(float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12)))
    if cr:
        res["grad_vs_reduced_fd_rel"] = stats(cr)
        if res["grad_vs_reduced_fd_rel"]["median"] > 2e-2:
            failures.append("grad")
    res["failures"] = failures
    res["pass"] = not failures
    from nablaengine import provenance
    res["provenance"] = provenance.provenance()
    s = json.dumps(res, indent=1)
    print(s)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(s + "\n")
    return 0 if not failures else 1


def lead_follow(tab):
    return {f for f, *_ in tab} | {l for _, l, *_ in tab}


if __name__ == "__main__":
    sys.exit(main())
