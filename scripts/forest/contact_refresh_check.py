"""$DK_CONTACT_REFRESH (forest_engine.contact_refresh): the forest engine with the collision every k-th substep against
a float64 MuJoCo C reference of the same semantics, and the Metal fixture.

The reference substep (ref_substep) is mj_step's pipeline (MuJoCo 3.17 mj_fwdPosition, mj_fwdVelocity,
mj_fwdActuation, mj_fwdAcceleration, mj_fwdConstraint, mj_implicit) with mj_collision run on refresh substeps only
(s % k == 0 of each control step); on a frozen substep the previous refresh's contacts are kept (count, pairs, frames,
parameters) and each contact's distance and position are re-evaluated from its two witness points, stored in the geoms'
local frames at the refresh: a_i = x_i + R_i l_i, d = n . (a2 - a1), pos = (a1 + a2) / 2. With k = 1 it is mj_step
(checked bitwise by `selftest`).

Commands (one engine library per process: set DK_CONTACT_REFRESH and DK_ENGINE=forest in the environment):
  selftest  the reference with k = 1 against mj_step, bitwise, and with every substep "frozen" onto the contacts that
            mj_collision finds (also bitwise): the pipeline replicates mj_step
  fwd       one control step (4 substeps) from the corpus's first --nworld states: the engine at $DK_CONTACT_REFRESH
            against the reference at the same k (converged: --ref-iters Newton iterations, tolerance 1e-12) and against
            the k = 1 reference (the effect of the simplification), relative qvel' error per world
  fd        the engine's VJP of one control step against central differences (h = --eps) of the reference at the same
            k, for random cotangents of qpos' (hinges) and qvel', with respect to qpos (hinges), qvel and ctrl; a
            column whose +-h runs change the refresh's contact pairs or any row's zone is left out
  fixture   --nworld states with the engine's outputs (qpos', qvel', warm') after one control step and the reference's
            at the same k, for the Metal port (npz; --out)

  DK_ENGINE=forest DK_CONTACT_REFRESH=2 PYTHONPATH=src python scripts/forest/contact_refresh_check.py fwd \
      --out runs/contact_refresh/fwd_k2.json
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")


def K():
    from nablaengine.forest_engine import contact_refresh
    return contact_refresh.k()


def g1():
    from nablaengine import fixtures
    m, _ = fixtures.load_model()
    return m, fixtures.load_corpus(fixtures.default_corpus())


def ref_model(m, iters):
    import copy
    r = copy.deepcopy(m)
    r.opt.iterations, r.opt.tolerance, r.opt.ls_iterations = iters, 1e-12, 50
    return r


def _geom_frame(d, g):
    return d.geom_xpos[g].copy(), d.geom_xmat[g].reshape(3, 3).copy()


def record(d):
    """The witness points of d's contacts in their geoms' local frames: (ncon, 6)."""
    L = np.zeros((d.ncon, 6))
    for c in range(d.ncon):
        ct = d.contact[c]
        n = ct.frame[:3]
        for j, (g, sg) in enumerate(((ct.geom1, -1.0), (ct.geom2, 1.0))):
            x, R = _geom_frame(d, g)
            L[c, 3 * j:3 * j + 3] = R.T @ (ct.pos + sg * 0.5 * ct.dist * n - x)
    return L


def ref_substep(m, d, L, frozen):
    """One substep of the reference; frozen: re-evaluate d's kept contacts from L (no mj_collision). Returns L."""
    import mujoco
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_camlight(m, d)
    mujoco.mj_flex(m, d)
    mujoco.mj_tendon(m, d)
    mujoco.mj_crb(m, d)
    mujoco.mj_factorM(m, d)
    if frozen:
        for c in range(d.ncon):
            ct = d.contact[c]
            n = ct.frame[:3].copy()
            x1, R1 = _geom_frame(d, ct.geom1)
            x2, R2 = _geom_frame(d, ct.geom2)
            a1, a2 = x1 + R1 @ L[c, :3], x2 + R2 @ L[c, 3:]
            ct.dist = float(n @ (a2 - a1))
            ct.pos[:] = 0.5 * (a1 + a2)
    else:
        mujoco.mj_collision(m, d)
        L = record(d)
    mujoco.mj_makeConstraint(m, d)
    mujoco.mj_island(m, d)
    mujoco.mj_transmission(m, d)
    mujoco.mj_projectConstraint(m, d)
    mujoco.mj_fwdVelocity(m, d)
    mujoco.mj_fwdActuation(m, d)
    mujoco.mj_fwdAcceleration(m, d)
    mujoco.mj_fwdConstraint(m, d)
    mujoco.mj_implicit(m, d)
    return L


def ref_step(m, d, q, v, u, k, nsub=4, warm=None, sig=False):
    """One control step of the reference: (q', v'[, signature: per substep the contact pairs and row zones])."""
    d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, u
    d.qacc_warmstart[:] = 0.0 if warm is None else warm
    L, S = None, []
    for s in range(nsub):
        L = ref_substep(m, d, L, s % k != 0)
        if sig:
            n = d.nefc
            pairs = tuple((int(d.contact[c].geom1), int(d.contact[c].geom2)) for c in range(d.ncon))
            S.append((pairs, tuple((d.efc_force[:n] != 0).astype(int).tolist())))
    return (d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy()) + ((tuple(S),) if sig else ())


def _stats(x):
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return None
    return dict(n=int(x.size), median=float(np.median(x)), p90=float(np.quantile(x, 0.9)),
                p99=float(np.quantile(x, 0.99)), max=float(x.max()))


def _rel(u, v):
    return np.linalg.norm(u - v, axis=-1) / np.maximum(np.linalg.norm(v, axis=-1), 1e-6)


def j32(x):
    import jax.numpy as jnp
    return jnp.asarray(np.ascontiguousarray(x, np.float32))


def states(z, B, m=None):
    """The corpus's first B states; friction and com as the reference model has them (the foot pairs' model friction,
    no torso com offset), not the corpus's per-world values."""
    from nablaengine import fixtures
    _, meta = fixtures.load_model()
    fp = meta["foot_pairs"]
    m = m if m is not None else fixtures.load_model()[0]
    f = {float(m.pair_friction[p, 0]) for p in fp}
    assert len(f) == 1, f"foot pairs with different friction: {f}"
    return (z["qpos"][:B].astype(np.float64), z["qvel"][:B].astype(np.float64), z["ctrl"][:B].astype(np.float64),
            np.full(B, f.pop(), np.float32), np.zeros((B, 3), np.float32))


def engine(B, Q, V, U, fr, com, iterations, tape=False):
    from nablaengine import jax_ffi
    info = jax_ffi.init()
    assert info["engine"] == "forest", f"the forest engine (DK_ENGINE=forest), got {info['engine']}"
    cw = int(info["com_words"])
    c = np.zeros((B, cw), np.float32)
    c[:, :com.shape[1]] = com
    r = jax_ffi.forward(j32(Q), j32(V), j32(np.zeros_like(V)), j32(U), j32(fr), j32(c), iterations=iterations,
                        substeps=4, tape=tape)
    return info, c, r


def provenance():
    import mujoco
    sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], cwd=REPO, capture_output=True,
                                text=True).stdout.strip())
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader", "-i",
                          os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]], capture_output=True,
                         text=True).stdout.strip()
    return dict(commit=sha, dirty=dirty, gpu=gpu, mujoco=mujoco.__version__)


def cmd_selftest(a):
    import mujoco
    m, z = g1()
    d1, d2 = mujoco.MjData(m), mujoco.MjData(m)
    Q, V, U, _, _ = states(z, a.nworld)
    bad = 0
    for b in range(a.nworld):
        d1.qpos[:], d1.qvel[:], d1.ctrl[:] = Q[b], V[b], U[b]
        d1.qacc_warmstart[:] = 0.0
        for _ in range(4):
            mujoco.mj_step(m, d1)
        q, v, _ = ref_step(m, d2, Q[b], V[b], U[b], 1)
        bad += int(not (np.array_equal(q, d1.qpos) and np.array_equal(v, d1.qvel)))
        d2.qpos[:], d2.qvel[:], d2.ctrl[:] = Q[b], V[b], U[b]
        d2.qacc_warmstart[:] = 0.0
        for _ in range(4):
            dd = mujoco.MjData(m)
            dd.qpos[:] = d2.qpos
            mujoco.mj_kinematics(m, dd)
            mujoco.mj_collision(m, dd)
            mujoco.mj_kinematics(m, d2)
            mujoco.mj_collision(m, d2)
            ref_substep(m, d2, record(dd), True)
        bad += int(not (np.allclose(d2.qpos, d1.qpos, 0, 1e-12) and np.allclose(d2.qvel, d1.qvel, 0, 1e-9)))
    res = dict(cmd="selftest", nworld=a.nworld, mismatches=bad)
    out(a, res)
    return bad == 0


def cmd_fwd(a):
    import mujoco
    m, z = g1()
    k = K()
    B = a.nworld
    Q, V, U, fr, com = states(z, B)
    rm = ref_model(m, a.ref_iters)
    d = mujoco.MjData(rm)
    R = [ref_step(rm, d, Q[b], V[b], U[b], k) for b in range(B)]
    R1 = [ref_step(rm, d, Q[b], V[b], U[b], 1) for b in range(B)] if k > 1 else R
    info, _, r = engine(B, Q, V, U, fr, com, a.iterations)
    qe, ve = np.asarray(r[0], np.float64), np.asarray(r[1], np.float64)
    vk, v1 = np.stack([x[1] for x in R]), np.stack([x[1] for x in R1])
    inf = np.asarray(r[3])
    res = dict(cmd="fwd", k=k, nworld=B, iterations=a.iterations, ref_iters=a.ref_iters,
               engine_vs_ref_same_k=dict(qvel_rel=_stats(_rel(ve, vk)),
                                         qpos_maxabs=float(np.abs(qe - np.stack([x[0] for x in R])).max())),
               engine_vs_ref_k1=dict(qvel_rel=_stats(_rel(ve, v1))),
               ref_k_vs_ref_k1=dict(qvel_rel=_stats(_rel(vk, v1))),
               unsupported_worlds=int((inf[:, 3] != 0).sum()), finite=bool(np.isfinite(ve).all()),
               provenance=provenance())
    out(a, res)
    return True


def cmd_fd(a):
    import mujoco
    from nablaengine import jax_ffi
    m, z = g1()
    k = K()
    B = a.nworld
    Q, V, U, fr, com = states(z, B)
    rm = ref_model(m, a.ref_iters)
    d = mujoco.MjData(rm)
    rng = np.random.default_rng(a.seed)
    hq = [int(m.jnt_qposadr[j]) for j in range(1, m.njnt)]
    yq = np.zeros((B, m.nq))
    yq[:, hq] = rng.standard_normal((B, len(hq)))
    yv = rng.standard_normal((B, m.nv))
    cols = [("qpos", i, "q", hq[i]) for i in range(len(hq))] + [("qvel", i, "v", i) for i in range(m.nv)] + \
           [("ctrl", i, "u", i) for i in range(m.nu)]
    fd = dict(qpos=np.zeros((B, len(hq))), qvel=np.zeros((B, m.nv)), ctrl=np.zeros((B, m.nu)))
    valid = {kk: np.ones_like(v, bool) for kk, v in fd.items()}
    h = a.eps
    t0 = time.time()
    for b in range(B):
        s0 = ref_step(rm, d, Q[b], V[b], U[b], k, sig=True)[3]
        for blk, i, kind, idx in cols:
            Ls = []
            for sg in (1.0, -1.0):
                q, v, u = Q[b].copy(), V[b].copy(), U[b].copy()
                {"q": q, "v": v, "u": u}[kind][idx] += sg * h
                q1, v1, _, s1 = ref_step(rm, d, q, v, u, k, sig=True)
                Ls.append(float(yq[b] @ q1 + yv[b] @ v1))
                valid[blk][b, i] &= s1 == s0
            fd[blk][b, i] = (Ls[0] - Ls[1]) / (2 * h)
    t_fd = time.time() - t0
    info, c, r = engine(B, Q, V, U, fr, com, a.iterations, tape=True)
    g = jax_ffi.backward(r[5] if len(r) > 5 else r[4], j32(fr), j32(c), j32(yq), j32(yv), substeps=4,
                         clamp_kv=a.clamp_kv, normal=a.normal)
    eng = dict(qpos=np.asarray(g[0])[:, hq], qvel=np.asarray(g[1]), ctrl=np.asarray(g[2]))
    res = dict(cmd="fd", k=k, nworld=B, eps=h, iterations=a.iterations, ref_iters=a.ref_iters, clamp_kv=a.clamp_kv,
               normal=a.normal, adj_flag_worlds=int((np.asarray(g[3]) != 0).sum()), fd_seconds=round(t_fd, 1),
               provenance=provenance())
    for blk in fd:
        e = np.abs(eng[blk] - fd[blk]) / (np.abs(fd[blk]) + 1e-3)
        ok = valid[blk]
        res[blk] = dict(invalid_columns=int((~ok).sum()), elem_valid=_stats(e[ok]),
                        world_rel=_stats([np.linalg.norm((eng[blk][b] - fd[blk][b])[ok[b]])
                                          / max(np.linalg.norm(fd[blk][b][ok[b]]), 1e-9) for b in range(B)]))
    if a.dump:
        np.savez(a.dump, yq=yq, yv=yv, **{f"fd_{kk}": v for kk, v in fd.items()},
                 **{f"eng_{kk}": v for kk, v in eng.items()}, **{f"valid_{kk}": v for kk, v in valid.items()})
    out(a, res)
    return True


def cmd_fixture(a):
    import mujoco
    m, z = g1()
    k = K()
    B = a.nworld
    Q, V, U, fr, com = states(z, B)
    rm = ref_model(m, a.ref_iters)
    d = mujoco.MjData(rm)
    R = [ref_step(rm, d, Q[b], V[b], U[b], k) for b in range(B)]
    info, c, r = engine(B, Q, V, U, fr, com, a.iterations)
    np.savez_compressed(a.out, k=k, corpus="mf_s0", substeps=4, iterations=a.iterations, qpos=Q.astype(np.float32),
                        qvel=V.astype(np.float32), warm=np.zeros_like(V, np.float32), ctrl=U.astype(np.float32),
                        friction=fr, com=c, out_qpos=np.asarray(r[0]), out_qvel=np.asarray(r[1]),
                        out_warm=np.asarray(r[2]), out_info=np.asarray(r[3]),
                        ref_qpos=np.stack([x[0] for x in R]), ref_qvel=np.stack([x[1] for x in R]),
                        provenance=json.dumps(provenance()))
    print(json.dumps(dict(cmd="fixture", k=k, nworld=B, out=str(a.out))))
    return True


def cmd_time(a):
    """ms per control step (4 substeps, --iterations) of the forward and of forward + backward at each of --batches
    worlds (corpus states tiled), the median of --rounds rounds of --reps calls, the two alternating; with
    $DK_FOREST_PROFILE=1 also the forward's cycles per substep and world by phase (forest_engine.step PROF_PHASES)."""
    import jax
    from nablaengine import jax_ffi
    m, z = g1()
    k = K()
    info = jax_ffi.init()
    step = jax_ffi.make_step(iterations=a.iterations, substeps=4)
    res = dict(cmd="time", k=k, iterations=a.iterations, engine=info["engine"], rows=[], provenance=provenance())
    for B in [int(x) for x in a.batches.split(",")]:
        idx = np.arange(B) % len(z["qpos"])
        q, v, w, u = (j32(z[kk][idx]) for kk in ("qpos", "qvel", "qacc_warmstart", "ctrl"))
        fr = j32(z["friction"][idx])
        com = np.zeros((B, int(info["com_words"])), np.float32)
        com[:, :3] = z["com"][idx]
        com = j32(com)
        fwd = jax.jit(lambda q, v, w, u: step(q, v, w, u, fr, com))

        def loss(q, v, u):
            a_, b_, _ = step(q, v, w, u, fr, com)
            return a_.sum() + b_.sum()
        bwd = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))
        for _ in range(3):
            jax.block_until_ready(fwd(q, v, w, u))
            jax.block_until_ready(bwd(q, v, u))
        T = dict(fwd=[], fwdbwd=[])
        for _ in range(a.rounds):
            t0 = time.perf_counter()
            for _ in range(a.reps):
                r_ = fwd(q, v, w, u)
            jax.block_until_ready(r_)
            T["fwd"].append((time.perf_counter() - t0) / a.reps * 1e3)
            t0 = time.perf_counter()
            for _ in range(a.reps):
                r_ = bwd(q, v, u)
            jax.block_until_ready(r_)
            T["fwdbwd"].append((time.perf_counter() - t0) / a.reps * 1e3)
        row = dict(nworld=B, ms={kk: float(np.median(x)) for kk, x in T.items()},
                   rounds={kk: [round(t, 4) for t in x] for kk, x in T.items()})
        if jax_ffi.profile_mode():
            jax_ffi.read_profile(clear=True)
            for _ in range(a.reps):
                r_ = fwd(q, v, w, u)
            jax.block_until_ready(r_)
            P = jax_ffi.read_profile(clear=True)
            row["cycles_per_substep_world"] = {ph: c / (a.reps * 4 * B) for ph, c in P.items() if c}
        res["rows"].append(row)
        print(json.dumps(dict(nworld=B, ms=row["ms"])), flush=True)
    out(a, res)
    return True


def out(a, res):
    s = json.dumps(res, indent=1)
    print(s)
    if getattr(a, "out", None):
        p = Path(a.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(s + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("selftest", "fwd", "fd", "fixture", "time"))
    p.add_argument("--nworld", type=int, default=64)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--ref-iters", type=int, default=100)
    p.add_argument("--eps", type=float, default=1e-6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--clamp-kv", type=int, default=1)
    p.add_argument("--normal", type=int, default=0)
    p.add_argument("--dump")
    p.add_argument("--batches", default="64,1024,4096")
    p.add_argument("--rounds", type=int, default=7)
    p.add_argument("--reps", type=int, default=20)
    p.add_argument("--out")
    a = p.parse_args()
    ok = globals()["cmd_" + a.cmd](a)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
