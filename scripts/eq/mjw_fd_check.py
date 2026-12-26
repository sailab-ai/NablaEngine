"""The forest engine's VJP against MuJoCo Warp's own central differences (a gate), on a model with joint equalities
where MuJoCo C's local dynamics differ from MuJoCo Warp's (so C's differences are no reference there): by default
scripts/eq/models/tf4_eq_floss_tip.xml, a coupled finger with frictionloss on both joints and a tip contact."""
import argparse
import json
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import eq_check as E

DEFAULT = HERE / "models" / "tf4_eq_floss_tip.xml"
T = mujoco.mjtConstraint
S = mujoco.mjtConstraintState


def corpus(m, n, seed, tip="tip"):
    """(qpos, qvel, ctrl) float32 of n states with both frictionloss rows linear and a contact on the tip geom."""
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    gtip = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, tip)
    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    out = []
    for _ in range(400):
        mujoco.mj_resetData(m, d)
        for t in range(600):
            if t % 40 == 0:
                d.ctrl[:] = rng.uniform(lo, hi)
            mujoco.mj_forward(m, d)
            if t > 50 and t % 7 == 0:
                fl = [i for i in range(d.nefc) if int(d.efc_type[i]) == int(T.mjCNSTR_FRICTION_DOF)]
                lin = all(int(d.efc_state[i]) in (int(S.mjCNSTRSTATE_LINEARNEG), int(S.mjCNSTRSTATE_LINEARPOS)) for i in fl)
                touch = any(gtip in (d.contact[c].geom1, d.contact[c].geom2) for c in range(d.ncon))
                if len(fl) >= 2 and lin and touch:
                    out.append((d.qpos.copy(), d.qvel.copy(), d.ctrl.copy()))
                    if len(out) >= n:
                        return tuple(np.asarray(x, np.float32) for x in zip(*out))
            mujoco.mj_step(m, d)
    if not out:
        raise RuntimeError("no state with both frictionloss rows linear and a tip contact")
    return tuple(np.asarray(x, np.float32) for x in zip(*out))


def engine_jac(m, info, q, v, u):
    """(N, nv, nv) d qvel' / d qvel of the engine (row i: the VJP of e_i)."""
    N, nv = len(q), m.nv
    rep = lambda x: np.repeat(x, nv, 0)
    gv = np.tile(np.eye(nv, dtype=np.float32), (N, 1))
    g = E.engine_vjp(m, info, rep(q), rep(v), rep(u), np.zeros((N * nv, m.nq), np.float32), gv, 1)
    return np.asarray(g[1], np.float64).reshape(N, nv, nv)


def mjw_jac(m, q, v, u, eps, py, work):
    """(N, nv, nv) MuJoCo Warp's central differences of qvel' in qvel (float32 steps)."""
    N, nv = len(q), m.nv
    Q, V, U = [], [], []
    for i in range(N):
        for c in range(nv):
            for s in (1.0, -1.0):
                vv = v[i].astype(np.float64).copy()
                vv[c] += s * eps
                Q.append(q[i]); V.append(vv); U.append(u[i])
    o, _ = E.run_mjw(m, np.asarray(Q, np.float32), np.asarray(V, np.float32), np.asarray(U, np.float32), 1, py, work)
    v1 = o["qvel"].astype(np.float64).reshape(N, nv, 2, nv)
    dv = np.asarray(V, np.float32).astype(np.float64).reshape(N, nv, 2, nv)
    h = dv[:, :, 0, :] - dv[:, :, 1, :]
    hc = np.stack([h[:, c, c] for c in range(nv)], 1)
    return np.transpose((v1[:, :, 0] - v1[:, :, 1]) / hc[:, :, None], (0, 2, 1))


def c_jac(m, q, v, u, eps=1e-6):
    mm = m.__copy__()
    mm.opt.tolerance, mm.opt.ls_tolerance, mm.opt.iterations, mm.opt.ls_iterations = 1e-12, 1e-12, 200, 100
    d = mujoco.MjData(mm)
    out = np.zeros((len(q), m.nv, m.nv))
    for i in range(len(q)):
        for c in range(m.nv):
            r = []
            for s in (1, -1):
                mujoco.mj_resetData(mm, d)
                d.qpos[:], d.qvel[:], d.ctrl[:] = q[i], v[i].astype(np.float64), u[i]
                d.qvel[c] += s * eps
                mujoco.mj_step(mm, d)
                r.append(d.qvel.copy())
            out[i, :, c] = (r[0] - r[1]) / (2 * eps)
    return out


def rel(a, b):
    return np.linalg.norm((a - b).reshape(len(a), -1), axis=1) / np.maximum(
        np.linalg.norm(b.reshape(len(b), -1), axis=1), 1e-12)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", nargs="?", default=str(DEFAULT))
    ap.add_argument("--mjw-python", required=True, help="a Python with mujoco and mujoco_warp 3.17")
    ap.add_argument("--states", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eps", type=float, default=3e-3)
    ap.add_argument("--smooth", type=float, default=1e-2)
    ap.add_argument("--accept", type=float, default=2e-3)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    m = E.load(a.model, False)[0].model
    q, v, u = corpus(m, a.states, a.seed)
    info = E.engine_init(m)
    Je = engine_jac(m, info, q, v, u)
    with tempfile.TemporaryDirectory() as w:
        w = Path(w)
        w.chmod(0o700)
        J1 = mjw_jac(m, q, v, u, a.eps, a.mjw_python, w)
        J2 = mjw_jac(m, q, v, u, 3.3 * a.eps, a.mjw_python, w)
    Jc = c_jac(m, q, v, u)
    smooth = rel(J1, J2) <= a.smooth
    err = rel(Je, J1)[smooth]
    res = dict(model=str(Path(a.model).resolve().relative_to(HERE.parents[1])) if Path(a.model).resolve().is_relative_to(
        HERE.parents[1]) else Path(a.model).name, states=len(q), smooth=int(smooth.sum()), eps=a.eps,
        engine_vs_mjw=E.stats(err), c_vs_mjw=E.stats(rel(Jc, J1)[smooth]), engine_vs_c=E.stats(rel(Je, Jc)[smooth]),
        accept=a.accept, mujoco=mujoco.__version__)
    ok = smooth.sum() * 2 >= len(q) and err.size and float(np.median(err)) <= a.accept
    res["pass"] = bool(ok)
    s = json.dumps(res, indent=1)
    print(s)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(s)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
