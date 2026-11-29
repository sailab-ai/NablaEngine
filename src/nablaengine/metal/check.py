"""Check nablaengine.torch_ffi (or mlx_ffi) on this machine against MuJoCo C in float64: the G1 (the packaged model) and, with
dm_control installed, one DeepMind Control Suite task (nablaengine.envs). For each: one control step from states of
random-control rollouts (qvel relative error per world, |dv| / max(|v|, 1)) and the step's gradients along random
directions (hinges, qvel, ctrl) against central differences. Exit status 0 when every check that ran is within its
limits.

    python -m nablaengine.metal.check [--worlds 256] [--grad-worlds 16] [--task cartpole-swingup] [--api torch|mlx]

--api mlx checks nablaengine.mlx_ffi instead (Metal only; the default where torch is not installed).

The G1 model file needs mujoco 3.17 and the DMC tasks dm_control (whose mujoco may be another version), so a check
whose package is missing or of another version is skipped with a message. Runs on the current backend (Metal on an
Apple silicon Mac, else CUDA).
"""
import argparse
import sys

import numpy as np

GATE_FWD, GATE_GRAD = 1e-4, 1e-3


def _stats(x):
    x = np.asarray(x, np.float64)
    return dict(median=float(np.median(x)), max=float(x.max()))


def _sample(m, q0, nstep, B, rng, max_steps):
    import mujoco
    d = mujoco.MjData(m)
    lo, hi = m.actuator_ctrlrange.T
    lim = m.actuator_ctrllimited.astype(bool)
    mid, half = np.where(lim, 0.5 * (lo + hi), 0.0), np.where(lim, 0.5 * (hi - lo), 1.0) * 0.3
    free = bool(m.njnt) and int(m.jnt_type[0]) == int(mujoco.mjtJoint.mjJNT_FREE)
    j0 = 7 if free else 0
    Q, V, U = [], [], []
    for _ in range(B):
        mujoco.mj_resetData(m, d)
        d.qpos[:] = q0
        d.qpos[j0:] += rng.uniform(-0.1, 0.1, m.nq - j0)
        u0 = d.qpos[7:7 + m.nu].copy() if free and m.nu == m.nq - 7 else mid
        for _ in range(int(rng.integers(1, max_steps + 1))):
            d.ctrl[:] = u0 + rng.uniform(-1, 1, m.nu) * half
            for _ in range(nstep):
                mujoco.mj_step(m, d)
        Q.append(d.qpos.copy()), V.append(d.qvel.copy()), U.append(u0 + rng.uniform(-1, 1, m.nu) * half)
    return np.array(Q), np.array(V), np.array(U)


def _compare(name, m, fwd, grads, Q, V, U, nstep, grad_worlds, rng, eps):
    import mujoco
    d = mujoco.MjData(m)

    def ref(q, v, u):
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, u
        d.qacc_warmstart[:] = 0
        for _ in range(nstep):
            mujoco.mj_step(m, d)
        return d.qpos.copy(), d.qvel.copy()

    Vr = np.array([ref(*x)[1] for x in zip(Q, V, U)])
    v2 = fwd(Q, V, U)
    fwd_err = np.linalg.norm(v2 - Vr, axis=1) / np.maximum(np.linalg.norm(Vr, axis=1), 1.0)
    G = min(grad_worlds, len(Q))
    hinge = np.zeros(m.nq, bool)
    for j in range(m.njnt):
        if int(m.jnt_type[j]) in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            hinge[m.jnt_qposadr[j]] = True
    keep = np.ones(m.nq, bool)
    for j in range(m.njnt):
        a = int(m.jnt_qposadr[j])
        if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE):
            keep[a + 3:a + 7] = False
        elif int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_BALL):
            keep[a:a + 4] = False
    wa, wb = rng.standard_normal((G, m.nq)) * keep, rng.standard_normal((G, m.nv))
    dq, dv, du = rng.standard_normal((G, m.nq)) * hinge, rng.standard_normal((G, m.nv)), rng.standard_normal((G, m.nu))
    gq, gv, gu = grads(Q[:G], V[:G], U[:G], wa, wb)
    errs = {"hinge": [], "qvel": [], "ctrl": []}
    for i in range(G):
        loss = lambda q, v, u: (lambda r: float(np.dot(wa[i], r[0]) + np.dot(wb[i], r[1])))(ref(q, v, u))
        for key, g, dirn, f in (("hinge", gq, dq, lambda s: (Q[i] + s * dq[i], V[i], U[i])),
                                ("qvel", gv, dv, lambda s: (Q[i], V[i] + s * dv[i], U[i])),
                                ("ctrl", gu, du, lambda s: (Q[i], V[i], U[i] + s * du[i]))):
            if not dirn[i].any():
                continue
            fd = (loss(*f(eps)) - loss(*f(-eps))) / (2 * eps)
            errs[key].append(abs(float(np.dot(g[i], dirn[i])) - fd) / max(abs(fd), 1e-3 * np.linalg.norm(dirn[i])))
    res = dict(forward=_stats(fwd_err), finite=bool(np.isfinite(v2).all()),
               grad={k: _stats(v) for k, v in errs.items() if v})
    bad = [] if res["finite"] and res["forward"]["median"] <= GATE_FWD else [f"{name}: forward median {res['forward']['median']:.2e}"]
    bad += [f"{name}: grad {k} median {v['median']:.2e}" for k, v in res["grad"].items() if v["median"] > GATE_GRAD]
    g = "  ".join(f"{k} {v['median']:.1e}" for k, v in res["grad"].items())
    print(f"{name:18s} forward qvel median {res['forward']['median']:.1e} (max {res['forward']['max']:.1e}, "
          f"{len(Q)} states) | gradient medians {g} ({G} states)  {'FAIL' if bad else 'ok'}", flush=True)
    return bad


def _torch_api(step, dev):
    import torch
    t = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.float32, device=dev)

    def fwd(Q, V, U):
        with torch.no_grad():
            return step(t(Q), t(V), t(U))[1].cpu().numpy().astype(np.float64)

    def grads(Q, V, U, wa, wb):
        qt, vt, ut = t(Q).requires_grad_(), t(V).requires_grad_(), t(U).requires_grad_()
        q3, v3 = step(qt, vt, ut)[:2]
        L = (q3 * t(wa)).sum() + (v3 * t(wb)).sum()
        return tuple(x.cpu().numpy().astype(np.float64) for x in torch.autograd.grad(L, (qt, vt, ut)))
    return fwd, grads


def _mlx_api(step):
    import mlx.core as mx
    t = lambda x: mx.array(np.asarray(x, np.float32))

    def fwd(Q, V, U):
        return np.asarray(step(t(Q), t(V), t(U))[1]).astype(np.float64)

    def grads(Q, V, U, wa, wb):
        A, Bw = t(wa), t(wb)

        def L(q, v, u):
            q3, v3 = step(q, v, u)[:2]
            return (q3 * A).sum() + (v3 * Bw).sum()
        g = mx.grad(L, argnums=(0, 1, 2))(t(Q), t(V), t(U))
        return tuple(np.asarray(x).astype(np.float64) for x in g)
    return fwd, grads


def _metal():
    from nablaengine import _backend
    return _backend.name() == "metal"


def check_g1(a, dev):
    import mujoco
    if not mujoco.__version__.startswith("3.17."):
        print(f"G1: skipped (the packaged model needs mujoco 3.17, this is {mujoco.__version__})")
        return None
    from nablaengine import fixtures
    m, meta = fixtures.load_model(check=None)
    nsub = int(meta.get("substeps_per_control_step", 4))
    if a.api == "mlx":
        import mlx.core as mx
        from nablaengine import mlx_ffi
        info = mlx_ffi.init()
    else:
        import torch
        from nablaengine import torch_ffi
        info = torch_ffi.init(dev, clamp_kv=1) if _metal() else torch_ffi.init(dev)
    m.opt.iterations = max(int(m.opt.iterations), 50)
    m.opt.tolerance, m.opt.ls_iterations = 0, 50
    rng = np.random.default_rng(a.seed)
    q0 = m.key_qpos[0] if m.nkey else m.qpos0
    Q, V, U = _sample(m, np.array(q0), nsub, a.worlds, rng, 20)
    fric = float(m.pair_friction[meta["foot_pairs"][0], 0])
    if a.api == "mlx":
        def step(q, v, u):
            B = q.shape[0]
            return mlx_ffi.step(q, v, mx.zeros((B, m.nv)), u, mx.full((B,), fric), mx.zeros((B, info["com_words"])),
                                iterations=50, substeps=nsub, clamp_kv=1)
        fwd, grads = _mlx_api(step)
    else:
        com = torch.zeros(1, info["com_words"], device=dev)

        def step(q, v, u):
            B = q.shape[0]
            return torch_ffi.step(q, v, torch.zeros(B, m.nv, device=dev), u, torch.full((B,), fric, device=dev),
                                  com.expand(B, -1).contiguous(), iterations=50, substeps=nsub, clamp_kv=1)
        fwd, grads = _torch_api(step, dev)
    return _compare("G1" + (" (mlx)" if a.api == "mlx" else ""), m, fwd, grads, Q, V, U, nsub, a.grad_worlds, rng, 1e-5)


def check_dmc(a, dev):
    import copy
    try:
        import dm_control
    except ImportError:
        print(f"{a.task}: skipped (dm_control is not installed)")
        return None
    if a.api == "mlx":
        import mlx.core as mx
        from nablaengine import engines, mlx_ffi
        from nablaengine.envs import convert, spec as task_spec
        sp = task_spec(a.task)
        xml, assets = sp.source()
        conv = convert.to_engine(xml, assets, **sp.convert_options())
        me = conv.model
        sp.adjust_model(me)
        dt = float(conv.original.opt.timestep)
        nstep = int(round(sp.control_dt / dt)) * int(sp.refine)
        me.opt.timestep = dt / int(sp.refine)
        iters = int(sp.iterations(me))
        engines.prefer_forest(me)
        info = mlx_ffi.init(model=me, foot_pairs=[])
        m = copy.deepcopy(me)

        def step(q, v, u):
            B = q.shape[0]
            return mlx_ffi.step(q, v, mx.zeros((B, me.nv)), u, mx.ones((B,)), mx.zeros((B, int(info["com_words"]))),
                                iterations=iters, substeps=nstep)
        fwd, grads = _mlx_api(step)
    else:
        import torch
        from nablaengine import envs
        task = envs.make(a.task, backend="torch", device=dev)
        m = copy.deepcopy(task.model)
        iters = int(task.iterations)
        nstep = task.n_sub * task.refine

        def step(q, v, u):
            return task.physics(q, v, torch.zeros(q.shape[0], task.nv, device=dev), u, nstep)
        fwd, grads = _torch_api(step, dev)
    m.opt.iterations = max(int(m.opt.iterations), iters)
    rng = np.random.default_rng(a.seed)
    Q, V, U = _sample(m, m.qpos0, nstep, a.worlds, rng, 100)
    return _compare(a.task + (" (mlx)" if a.api == "mlx" else ""), m, fwd, grads, Q, V, U, nstep, a.grad_worlds, rng, 1e-6)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m nablaengine.metal.check", description=__doc__.split("\n\n")[0])
    ap.add_argument("--worlds", type=int, default=256)
    ap.add_argument("--grad-worlds", type=int, default=16)
    ap.add_argument("--task", default="cartpole-swingup", help="the DMC task (nablaengine.envs)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--api", choices=("torch", "mlx"), default=None,
                    help="the interface checked: torch_ffi (default where torch is installed) or mlx_ffi (Metal only)")
    ap.add_argument("--only", choices=("g1", "dmc"), help="one check (the CUDA backend runs each in its own process: "
                    "one library per process)")
    a = ap.parse_args(argv)
    from nablaengine import _backend
    if a.api is None:
        import importlib.util
        a.api = "torch" if importlib.util.find_spec("torch") or _backend.name() == "cuda" else "mlx"
    if a.only is None:
        print(f"backend: {_backend.name()}", flush=True)
    if a.only is None and _backend.name() == "cuda":
        import subprocess
        args = [x for x in (argv if argv is not None else sys.argv[1:])]
        codes = [subprocess.run([sys.executable, "-m", "nablaengine.metal.check", "--only", w] + args).returncode
                 for w in ("g1", "dmc")]
        ran = [c for c in codes if c != _SKIPPED]
        ok = bool(ran) and all(c == 0 for c in ran)
        if not ran:
            print("nothing checked: install mujoco 3.17 (the G1) or dm_control (the DMC task)")
        print("PASS" if ok else "FAIL")
        return 0 if ok else 1
    if a.api == "torch":
        import torch
        dev = torch.device("cpu" if _backend.name() == "metal" else "cuda")
    else:
        dev = None
    if a.only is None:
        print(f"interface: {a.api}_ffi", flush=True)
    checks = {"g1": check_g1, "dmc": check_dmc}
    ran = [r for r in (f(a, dev) for k, f in checks.items() if a.only in (None, k)) if r is not None]
    bad = [w for r in ran for w in r]
    for w in bad:
        print("FAIL:", w)
    if a.only is not None:
        return _SKIPPED if not ran else (0 if not bad else 1)
    if not ran:
        print("nothing checked: install mujoco 3.17 (the G1) or dm_control (the DMC task)")
    print("PASS" if ran and not bad else "FAIL")
    return 0 if ran and not bad else 1


_SKIPPED = 3


if __name__ == "__main__":
    sys.exit(main())
