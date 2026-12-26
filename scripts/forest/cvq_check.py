"""The forest split forward's queue of deferred pairs (CVQ_PER_WORLD, $DK_CVQ_PER_WORLD): no contact is lost when a
world queues more pairs than the queue holds."""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

R = 0.008


def mjcf(nfloor):
    oct_v = " ".join(f"{x} {y} {z}" for x, y, z in
                     [(R, 0, 0), (-R, 0, 0), (0, R, 0), (0, -R, 0), (0, 0, R), (0, 0, -R)])
    floor = "".join(f'<geom name="floor{k}" type="box" size="0.05 0.05 0.01" pos="{0.001 * k:.3f} 0 -0.01"/>'
                    for k in range(nfloor))
    pieces = "".join(f'<geom name="p{i}" type="mesh" mesh="oct" mass="0.01" pos="{-0.03 + 0.02 * (i % 4):.3f} '
                     f'{-0.03 + 0.02 * (i // 4):.3f} 0"/>' for i in range(16))
    return (f'<mujoco model="cvq_check"><option timestep="0.002"/><asset><mesh name="oct" vertex="{oct_v}"/></asset>'
            f'<worldbody>{floor}<body name="obj" pos="0 0 {R:.4f}"><freejoint/>{pieces}</body>'
            f'</worldbody></mujoco>')


def cmd_run(a):
    import mujoco
    import jax
    import jax.numpy as jnp
    from nablaengine import engines, jax_ffi
    from nablaengine.envs import convert
    from nablaengine.forest_engine import step as fstep
    m = convert.to_engine(mjcf(a.nfloor)).model
    engines.prefer_forest(m)
    info = jax_ffi.init(model=m, foot_pairs=[], max_contacts=128, max_rows=520)
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    B, rng = a.nworld, np.random.default_rng(0)
    q = np.tile(d.qpos, (B, 1))
    q[:, 2] += rng.uniform(-5e-4, 5e-4, B)
    v = rng.normal(0, 0.05, (B, m.nv))
    ncon_c, pairs_c = np.zeros(B, np.int64), []
    for w in range(B):
        d.qpos[:], d.qvel[:] = q[w], v[w]
        mujoco.mj_forward(m, d)
        ncon_c[w] = d.ncon
        pairs_c.append(sorted((min(c.geom1, c.geom2), max(c.geom1, c.geom2)) for c in d.contact[:d.ncon]))
    f32 = lambda x: jnp.asarray(np.asarray(x, np.float32))
    args = (f32(q), f32(v), jnp.zeros((B, m.nv), jnp.float32), jnp.zeros((B, m.nu), jnp.float32),
            jnp.ones((B,), jnp.float32), jnp.zeros((B, int(info["com_words"])), jnp.float32))
    qn, vn, wn, inf, con, tape = jax_ffi.forward(*args, substeps=1, iterations=10, tape=True, contacts=True)
    tab = jax_ffi.contact_table(con)
    pair, valid = np.asarray(tab["pair"]), np.asarray(tab["valid"])
    pairs_e = [sorted((min(int(m.pair_geom1[p]), int(m.pair_geom2[p])), max(int(m.pair_geom1[p]), int(m.pair_geom2[p])))
                      for p in pair[w][valid[w]]) for w in range(B)]

    def loss(qq, vv):
        return jnp.sum(jax_ffi.step(qq, vv, *args[2:], substeps=1, iterations=10)[1] ** 2)
    gq, gv = jax.grad(loss, argnums=(0, 1))(*args[:2])
    inf = np.asarray(inf)
    res = dict(nfloor=a.nfloor, defer_box=os.environ.get("DK_DEFER_BOX", "0"),
               cvq_per_world=fstep.cvq_per_world(m), defer_pairs=fstep.defer_pairs(m),
               unsupported_worlds=int((inf[:, 3] != 0).sum()), ncon_engine_max=int(inf[:, 1].max()),
               ncon_c_max=int(ncon_c.max()), ncon_equal=bool((inf[:, 1] == ncon_c).all()),
               pairs_equal=bool(all(e == c for e, c in zip(pairs_e, pairs_c))),
               finite=bool(all(np.isfinite(np.asarray(x)).all() for x in (qn, vn, gq, gv))))
    np.savez(a.out, qpos=np.asarray(qn), qvel=np.asarray(vn), warm=np.asarray(wn), info=inf, con=np.asarray(con),
             tape=np.asarray(tape), gq=np.asarray(gq), gv=np.asarray(gv))
    print(json.dumps(res), flush=True)
    return 0


def _run(tmp, nfloor, defer_box, cvq, nworld):
    env = dict(os.environ, DK_DEFER_BOX=str(defer_box))
    env.pop("DK_CVQ_PER_WORLD", None)
    if cvq:
        env["DK_CVQ_PER_WORLD"] = str(cvq)
    out = os.path.join(tmp, f"f{nfloor}_d{defer_box}_q{cvq or 0}.npz")
    r = subprocess.run([sys.executable, __file__, "run", "--nfloor", str(nfloor), "--nworld", str(nworld),
                        "--out", out], capture_output=True, text=True, env=env)
    line = next((ln for ln in reversed(r.stdout.splitlines()) if ln.startswith("{")), None)
    if r.returncode or line is None:
        return dict(nfloor=nfloor, defer_box=defer_box, cvq=cvq, ok=False, error=r.stderr[-600:]), None
    res = json.loads(line)
    res["ok"] = (res["unsupported_worlds"] == 0 and res["ncon_equal"] and res["pairs_equal"] and res["finite"])
    return res, out


def cmd_all(a):
    bad = 0
    with tempfile.TemporaryDirectory() as tmp:
        for db in (0, 1):
            for nfloor, cvq, want in ((1, 0, 64), (6, 0, 96), (6, 8, 8)):
                res, out = _run(tmp, nfloor, db, cvq, a.nworld)
                if res.get("ok") and res["cvq_per_world"] != want:
                    res["ok"], res["error"] = False, f"cvq_per_world {res['cvq_per_world']}, expected {want}"
                refp = os.path.join(tmp, f"f{nfloor}_d{db}_q0.npz")
                if res.get("ok") and cvq and not os.path.isfile(refp):
                    res["ok"], res["error"] = False, "the default queue's build failed: nothing to compare with"
                if res.get("ok") and cvq:
                    ref = np.load(refp)
                    got = np.load(out)
                    diff = [k for k in ref.files if ref[k].tobytes() != got[k].tobytes()]
                    res["bitwise_vs_default"] = not diff
                    if diff:
                        res["ok"], res["error"] = False, f"differs from the default queue: {diff}"
                print(json.dumps(res), flush=True)
                bad += not res.get("ok")
    print(json.dumps(dict(ok=not bad, failed=bad)))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("run")
    p.add_argument("--nfloor", type=int, default=6)
    p.add_argument("--nworld", type=int, default=64)
    p.add_argument("--out", required=True)
    p = sp.add_parser("all")
    p.add_argument("--nworld", type=int, default=64)
    a = ap.parse_args()
    sys.exit(cmd_run(a) if a.cmd == "run" else cmd_all(a))


if __name__ == "__main__":
    main()
