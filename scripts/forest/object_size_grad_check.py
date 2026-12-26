"""The size gradient of object_size (PhysicsParams field, forest_engine.object_size) on a free box on a plane: the
engine's cotangent of the box's half-extents (g_params' object_size columns) against float64 central differences of
MuJoCo C with geom_size changed per world (mass and inertia unchanged, as the field's semantics).

The scene: a static floor plane and a free box (1 kg, half-extents 0.10 / 0.07 / 0.05 in the model), one explicit
plane-box pair (condim 3 or --condim, pyramidal cone), timestep 0.004 s, Newton (--noslip N: MuJoCo's noslip
post-pass with N iterations). Every world has its own half-extents (uniform in
[0.04, 0.15] m per axis; object_size_max 0.16) and one of the state sets:

  rest     flat on the floor with a random yaw, settled in MuJoCo C (4 corners in contact)
  slide    settled flat, then a horizontal velocity of 0.15-0.4 m/s and a yaw rate, one step later (3-4 corners,
           sliding friction)
  edge     tilted 5-30 degrees about one of the box's horizontal axes, the lower edge's two corners 0.5-2 mm deep,
           with a random angular and linear velocity (2 corners)
  tumble   a random tilt (10-40 degrees about a random horizontal axis), the lowest corner 0.5-2 mm deep, spinning
           (1-2 corners)

Commands (one engine library per process):

  corpus   (MuJoCo C) the states, per set --nworld worlds
  run      (JAX, or --torch the PyTorch interface) one build with object_size, torso_mass and torso_inertia (the
           model's values; com_body the box) on the corpus: one control step (SUB substeps, ITER Newton iterations)
           forward and the backward of fixed random cotangents of (qpos', qvel') in the exact gradient mode
           (clamp_kv=1, normal=0); --dump NPZ
  compare  two dumps (e.g. JAX against PyTorch, or this build against the build before the size gradient): bitwise
           equality per field; --skip-size leaves out g_params' object_size columns
  grad64   (MuJoCo C float64) a dump's size gradient against central differences, step sizes --eps (default 1e-6 and
           1e-7 m) per half-extent; columns whose contact set (the contact count of every substep) differs between the
           base and either side are discarded, worlds whose forward disagrees with C's (qvel error relative to
           max(|qvel|, 0.1 m/s) > --agree: a resting box has a qvel of order 1e-6)
           too; per set the relative error |g_k - fd_k| / max(|fd_k|, |g_k|) of the columns with |fd_k| >= SIGNIF |fd|
           (median / p90 / max; the others, e.g. a flat resting box's horizontal half-extents, whose derivative is
           ~1e-12 against the height's ~10, against |fd| instead), and per world |g - fd| / |fd| over its 3 columns

  python scripts/forest/object_size_grad_check.py corpus --out runs/object_size_grad/corpus.npz
  python scripts/forest/object_size_grad_check.py run --corpus runs/object_size_grad/corpus.npz --dump D.npz
  python scripts/forest/object_size_grad_check.py grad64 --corpus runs/object_size_grad/corpus.npz --dump D.npz
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
SETS = ("rest", "slide", "edge", "tumble")
ITER, SUB = 50, 4
SIGNIF = 1e-3
SIZE0, SMAX = (0.10, 0.07, 0.05), 0.16
XML = """<mujoco>
  <option timestep="0.004" noslip_iterations="{noslip}"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 1" contype="0" conaffinity="0"/>
    <body name="box" pos="0 0 0.2">
      <freejoint/>
      <geom name="boxg" type="box" size="{0} {1} {2}" mass="1" contype="0" conaffinity="0"/>
    </body>
  </worldbody>
  <contact><pair geom1="floor" geom2="boxg" condim="{condim}"/></contact>
</mujoco>"""
OPTS = dict(condim=3, noslip=0)
DIAGEXACT = [False]


def base_model():
    import mujoco
    m = mujoco.MjModel.from_xml_string(XML.format(*SIZE0, **OPTS))
    if DIAGEXACT[0]:
        m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_DIAGEXACT)
    return m


def ref_model(iterations=100, tol=1e-13):
    """The float64 reference: Newton converged (tolerance, ls_tolerance)."""
    m = base_model()
    m.opt.iterations, m.opt.tolerance, m.opt.ls_tolerance = iterations, tol, tol
    return m


def set_size(m, sz):
    """m (in place) with the box's half-extents sz (geom_rbound, geom_aabb with it; mass and inertia unchanged)."""
    sz = np.asarray(sz, np.float64)
    m.geom_size[1] = sz
    m.geom_rbound[1] = float(np.linalg.norm(sz))
    m.geom_aabb[1] = np.concatenate([np.zeros(3), sz])


def quat_axis(ax, ang):
    ax = np.asarray(ax, np.float64) / np.linalg.norm(ax)
    return np.r_[np.cos(ang / 2), np.sin(ang / 2) * ax]


def qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def lowest(q, sz):
    """The corners' heights relative to the centre (rotation q)."""
    import mujoco
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    R = R.reshape(3, 3)
    c = np.array([[sx, sy, sz_] for sx in (-sz[0], sz[0]) for sy in (-sz[1], sz[1]) for sz_ in (-sz[2], sz[2])])
    return (c @ R.T)[:, 2]


def state(kind, sz, rng, m, d):
    import mujoco
    mujoco.mj_resetData(m, d)
    yaw = rng.uniform(-np.pi, np.pi)
    qy = quat_axis([0, 0, 1], yaw)
    if kind in ("rest", "slide"):
        d.qpos[:3] = [rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), sz[2] - 2e-4]
        d.qpos[3:7] = qy
        for _ in range(60):
            mujoco.mj_step(m, d)
        if kind == "slide":
            a = rng.uniform(-np.pi, np.pi)
            d.qvel[:2] = rng.uniform(0.15, 0.4) * np.array([np.cos(a), np.sin(a)])
            d.qvel[5] = rng.uniform(-1.0, 1.0)
            mujoco.mj_step(m, d)
        return
    if kind == "edge":
        ax = [1, 0, 0] if rng.random() < 0.5 else [0, 1, 0]
        q = qmul(qy, quat_axis(ax, rng.choice([-1, 1]) * np.deg2rad(rng.uniform(5, 30))))
    else:
        a = rng.uniform(-np.pi, np.pi)
        q = qmul(quat_axis([np.cos(a), np.sin(a), 0], np.deg2rad(rng.uniform(10, 40))), qy)
    q /= np.linalg.norm(q)
    d.qpos[:3] = [rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), -lowest(q, sz).min() - rng.uniform(5e-4, 2e-3)]
    d.qpos[3:7] = q
    d.qvel[:3] = rng.normal(0, 0.3, 3)
    d.qvel[3:] = rng.normal(0, 2.0, 3)
    if kind == "edge":
        d.qvel[2] = -abs(d.qvel[2])


def cmd_corpus(a):
    import mujoco
    rng = np.random.default_rng(a.seed)
    m = ref_model()
    d = mujoco.MjData(m)
    out = {k: [] for k in ("qpos", "qvel", "qacc_warmstart", "size", "set", "ncon")}
    for si, kind in enumerate(SETS):
        need = {"rest": 4, "slide": 3, "edge": 2, "tumble": 1}[kind]
        for _ in range(a.nworld):
            found = False
            for nd in range(need, 0, -1):
                for _ in range(100):
                    sz = rng.uniform(0.04, 0.15, 3)
                    set_size(m, sz)
                    state(kind, sz, rng, m, d)
                    mujoco.mj_forward(m, d)
                    if d.ncon >= nd:
                        found = True
                        break
                if found:
                    break
            if not found:
                raise RuntimeError(f"corpus: no {kind} state with a contact")
            for k, v in (("qpos", d.qpos), ("qvel", d.qvel), ("qacc_warmstart", d.qacc_warmstart), ("size", sz),
                         ("set", si), ("ncon", d.ncon)):
                out[k].append(np.array(v, np.float64))
    out = {k: np.asarray(v) for k, v in out.items()}
    for k in ("qpos", "qvel", "qacc_warmstart"):
        out[k] = out[k].astype(np.float32)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print(json.dumps({s: dict(nworld=int((out["set"] == i).sum()),
                              ncon=np.bincount(out["ncon"][out["set"] == i].astype(int), minlength=5).tolist())
                      for i, s in enumerate(SETS)}))


def params():
    from nablaengine.params import PhysicsParams
    return PhysicsParams(("object_size", "torso_mass", "torso_inertia"), object_size_max=(SMAX,) * 3)


def cmd_run(a):
    z = np.load(a.corpus)
    m0 = base_model()
    P = params()
    B = len(z["qpos"])
    if a.torch:
        import torch
        from nablaengine import torch_ffi as ffi
        info = ffi.init(model=m0, foot_pairs=[], com_body="box", params=P)
        j = lambda x: torch.as_tensor(np.ascontiguousarray(x, np.float32), device="cuda")
    else:
        import jax.numpy as jnp
        from nablaengine import jax_ffi as ffi
        info = ffi.init(model=m0, foot_pairs=[], com_body="box", params=P)
        j = lambda x: jnp.asarray(np.ascontiguousarray(x, np.float32))
    cw0 = int(info["com_words"]) - int(info.get("param_words", 0))
    vals = P.defaults(m0, [], "box")
    vals["object_size"] = z["size"]
    com = np.concatenate([np.zeros((B, cw0), np.float32), P.pack(m0.nv, **vals)], 1)
    fr = j(np.ones(B))
    ctrl = np.zeros((B, m0.nu), np.float32)
    args = (j(z["qpos"]), j(z["qvel"]), j(z["qacc_warmstart"]), j(ctrl), fr, j(com))
    r = ffi.forward(*args, iterations=ITER, substeps=SUB, tape=True)
    np_ = (lambda x: x.cpu().numpy()) if a.torch else np.asarray
    q1, v1, w1, inf, tape = (np_(x) for x in r[:5])
    rng = np.random.default_rng(7)
    yq, yv = rng.standard_normal((B, m0.nq)).astype(np.float32), rng.standard_normal((B, m0.nv)).astype(np.float32)
    g = ffi.backward(r[4], fr, j(com), j(yq), j(yv), substeps=SUB, clamp_kv=1, normal=0)
    lay = P.layout(m0.nv)
    out = dict(q1=q1, v1=v1, w1=w1, info=inf, yq=yq, yv=yv, g_qpos=np_(g[0]), g_qvel=np_(g[1]), g_ctrl=np_(g[2]),
               g_info=np_(g[3]), g_params=np_(g[4]), g_friction=np_(g[5]), osz_off=lay["object_size"][0])
    np.savez(a.dump, **out)
    print(json.dumps(dict(interface="torch" if a.torch else "jax", nworld=B, engine=info["engine"],
                          flags=int((inf[:, 3] != 0).sum()), adj_flags=int((out["g_info"] != 0).sum()),
                          contacts_mean=float(inf[:, 1].mean()), dump=a.dump)))


def cmd_compare(a):
    x, y = np.load(a.a), np.load(a.b)
    res = {}
    for k in ("q1", "v1", "w1", "info", "g_qpos", "g_qvel", "g_ctrl", "g_info", "g_params", "g_friction"):
        u, v = x[k], y[k]
        if k == "g_params" and a.skip_size:
            o = int(x["osz_off"])
            keep = [i for i in range(u.shape[1]) if not o <= i < o + 3]
            u, v = u[:, keep], v[:, keep]
        eq = np.array_equal(u.view(np.uint32) if u.dtype == np.float32 else u,
                            v.view(np.uint32) if v.dtype == np.float32 else v)
        if eq:
            res[k] = "bitwise"
        else:
            d = np.abs(u.astype(np.float64) - v)
            rel = d.max() / max(float(np.abs(v).max()), 1e-30)
            res[k] = (f"differ (max abs {float(d.max()):.3g}, max rel to the field's max {rel:.3g}, worlds "
                      f"{int((~np.all(u == v, axis=tuple(range(1, u.ndim)))).sum())})")
    print(json.dumps(dict(a=a.a, b=a.b, skip_size=a.skip_size, fields=res), indent=1))


def cmd_grad64(a):
    import mujoco
    z, d = np.load(a.corpus), np.load(a.dump)
    m = ref_model()
    dd = mujoco.MjData(m)
    o = int(d["osz_off"])
    eps = [float(e) for e in a.eps.split(",")]

    def run(i, sz):
        set_size(m, sz)
        mujoco.mj_resetData(m, dd)
        dd.qpos[:], dd.qvel[:] = z["qpos"][i], z["qvel"][i]
        dd.qacc_warmstart[:] = z["qacc_warmstart"][i]
        nc = []
        for _ in range(SUB):
            mujoco.mj_step(m, dd)
            nc.append(int(dd.ncon))
        return dd.qpos.copy(), dd.qvel.copy(), tuple(nc)

    res, rows = {}, []
    for si, kind in enumerate(SETS):
        idx = np.nonzero(z["set"] == si)[0][:a.nworld]
        stats = {e: dict(col=[], small=[], vec=[], cols=0, dropped=0, zero=0) for e in eps}
        agree_bad, ncon, ags = 0, [], []
        for i in idx:
            sz0 = np.asarray(z["size"][i], np.float64)
            q1, v1, nc0 = run(i, sz0)
            ncon.append(nc0)
            ag = np.linalg.norm(d["v1"][i] - v1) / max(np.linalg.norm(v1), 0.1)
            ags.append(ag)
            if not ag <= a.agree:
                agree_bad += 1
                continue
            g = np.asarray(d["g_params"][i, o:o + 3], np.float64)
            for e in eps:
                fd, ok = np.zeros(3), np.zeros(3, bool)
                for k in range(3):
                    sp, sm = sz0.copy(), sz0.copy()
                    sp[k] += e
                    sm[k] -= e
                    qp, vp, ncp = run(i, sp)
                    qm, vm, ncm = run(i, sm)
                    ok[k] = ncp == nc0 and ncm == nc0
                    fd[k] = (d["yq"][i] @ (qp - qm) + d["yv"][i] @ (vp - vm)) / (2 * e)
                st = stats[e]
                st["cols"] += 3
                st["dropped"] += int((~ok).sum())
                nf = np.linalg.norm(fd)
                if nf == 0.0 and not np.any(g):
                    st["zero"] += 1
                    continue
                for k in np.nonzero(ok)[0]:
                    if abs(fd[k]) >= SIGNIF * nf:
                        st["col"].append(abs(g[k] - fd[k]) / max(abs(fd[k]), abs(g[k])))
                    else:
                        st["small"].append(abs(g[k] - fd[k]) / nf)
                if ok.all():
                    st["vec"].append(np.linalg.norm(g - fd) / nf)
                rows.append(dict(set=kind, world=int(i), eps=e, g=g.tolist(), fd=fd.tolist(), ok=ok.tolist()))
        r = dict(nworld=int(len(idx)), forward_disagree=agree_bad, forward_err_median=float(np.median(ags)),
                 contacts_per_substep_mean=float(np.mean(ncon)) if ncon else 0.0)
        for e, st in stats.items():
            c, v, sm = np.asarray(st["col"]), np.asarray(st["vec"]), np.asarray(st["small"])
            q = lambda x, p: float(np.quantile(x, p)) if len(x) else None
            r[f"eps={e:g}"] = dict(columns=st["cols"], dropped_contact_change=st["dropped"],
                                   worlds_without_force=st["zero"], columns_compared=int(len(c)),
                                   col_rel_median=q(c, 0.5), col_rel_p90=q(c, 0.9), col_rel_max=q(c, 1.0),
                                   small_columns=int(len(sm)), small_err_max_rel_to_norm=q(sm, 1.0),
                                   world_rel_median=q(v, 0.5), world_rel_p90=q(v, 0.9), world_rel_max=q(v, 1.0))
        res[kind] = r
        print(json.dumps({kind: r}), flush=True)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(dict(summary=res, columns=rows), indent=1))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=("corpus", "run", "compare", "grad64"))
    p.add_argument("a", nargs="?")
    p.add_argument("b", nargs="?")
    p.add_argument("--corpus", default="runs/object_size_grad/corpus.npz")
    p.add_argument("--dump")
    p.add_argument("--out")
    p.add_argument("--nworld", type=int, default=64)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--torch", action="store_true")
    p.add_argument("--skip-size", action="store_true")
    p.add_argument("--eps", default="1e-6,1e-7")
    p.add_argument("--agree", type=float, default=1e-3)
    p.add_argument("--condim", type=int, default=3, choices=(1, 3, 4, 6), help="the plane-box pair's condim")
    p.add_argument("--noslip", type=int, default=0, help="opt.noslip_iterations (the corpus, the run and grad64 alike)")
    p.add_argument("--diagexact", action="store_true", help="the exact constraint diagonal (mjENBL_DIAGEXACT)")
    a = p.parse_args()
    OPTS.update(condim=a.condim, noslip=a.noslip)
    DIAGEXACT[0] = a.diagexact
    {"corpus": cmd_corpus, "run": cmd_run, "compare": cmd_compare, "grad64": cmd_grad64}[a.cmd](a)


if __name__ == "__main__":
    main()
