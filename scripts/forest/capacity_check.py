"""Large per-world capacities on the forest engine: one control step and its VJP at max_contacts above 128."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "eq"))
sys.path.insert(0, str(ROOT / "scripts" / "forest"))


def model(scene):
    import mujoco
    if scene == "g1":
        return mujoco.MjModel.from_binary_path(str(ROOT / "fixtures" / "mjlab" / "g1_train.mjb"))
    import nv128_check
    return nv128_check.load(scene)


def cmd_run(a):
    import jax
    import jax.numpy as jnp
    import connect_check as cc
    from nablaengine import engines, jax_ffi
    m = model(a.scene)
    q, v, u = cc.corpus(m, a.states, 0)
    q, v, u = (np.asarray(x, np.float32) for x in (q, v, u))
    engines.prefer_forest(m)
    from nablaengine.forest_engine import step as fstep
    mr = a.max_rows or min(4 * a.max_contacts + 64, fstep.MAX_ROWS)
    info = jax_ffi.init(model=m, foot_pairs=[], max_contacts=a.max_contacts, max_rows=mr)
    B, cw = len(q), int(info.get("com_words", 3))
    rest = (jnp.zeros((B, m.nv), jnp.float32), jnp.asarray(u), jnp.ones((B,), jnp.float32),
            jnp.zeros((B, cw), jnp.float32))

    def f(qq, vv):
        return jax_ffi.step(qq, vv, *rest, substeps=4, iterations=10)[:2]

    out = dict(scene=a.scene, nv=int(m.nv), nbody=int(m.nbody), max_contacts=a.max_contacts, max_rows=mr,
               maxcon=info.get("maxcon"), nefc=info.get("nefc"))
    try:
        o = f(jnp.asarray(q), jnp.asarray(v))
        g = jax.grad(lambda qq, vv: jnp.sum(f(qq, vv)[1] ** 2), argnums=(0, 1))(jnp.asarray(q), jnp.asarray(v))
        jax.block_until_ready(g)
        out["finite"] = bool(all(np.isfinite(np.asarray(x)).all() for x in (*o, *g)))
        out["ok"] = out["finite"]
    except Exception as e:
        out["ok"], out["error"] = False, repr(e)[:300]
    print(json.dumps(out))
    return 0 if out["ok"] else 1


def cmd_all(a):
    bad = 0
    for sc in a.scenes:
        for c in a.capacities:
            r = subprocess.run([sys.executable, __file__, "run", "--scene", sc, "--max-contacts", str(c),
                                "--states", str(a.states)], capture_output=True, text=True)
            line = next((ln for ln in reversed(r.stdout.splitlines()) if ln.startswith("{")), None)
            print(line or json.dumps(dict(scene=sc, max_contacts=c, ok=False, error=r.stderr[-300:])), flush=True)
            bad += r.returncode != 0
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("run")
    p.add_argument("--scene", default="s3")
    p.add_argument("--max-contacts", type=int, default=192)
    p.add_argument("--max-rows", type=int, default=None)
    p.add_argument("--states", type=int, default=64)
    p = sp.add_parser("all")
    p.add_argument("--scenes", nargs="+", default=["s3", "g1"])
    p.add_argument("--capacities", nargs="+", type=int, default=[128, 160, 192, 255])
    p.add_argument("--states", type=int, default=64)
    a = ap.parse_args()
    sys.exit(cmd_run(a) if a.cmd == "run" else cmd_all(a))


if __name__ == "__main__":
    main()
