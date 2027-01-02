"""$DK_ADJ_POOL (forest_engine.adj_pool): the step and its gradients with the contact geometry's VJP in kernels ahead of
k_adjoint against the default build, on the same states.

Per scene two library builds, DK_ADJ_POOL=0 and =1: the forward must be bitwise the same, the gradients of a random linear
function of the output state (with respect to qpos, qvel, ctrl and com, the per-world inputs) bitwise for sphere-box,
capsule-box and cylinder pairs, to rounding (--tol) for box-box and mesh pairs, the same bits in a second call, and the
adjoint's diagnostics equal. --reps N times the gradient call at --nworld worlds. Scenes:

  box      stacks of boxes, box-box by the separating axis (NATIVECCD off)
  capbox   capsules and spheres on boxes
  cyl      cylinders with capsules, boxes and cylinders           (cyl_ell: elliptic cone, condim 4)
  mesh     convex meshes with boxes, capsules, cylinders, meshes
  size     box and cyl's shapes with a per-world object size (PhysicsParams object_size)
  margin   cyl's shapes with contact margins
  wide     cyl with 13 bodies (78 dofs)
and, with cylinders, capsules and spheres on a box table (robot: a three-legged robot with cylinder feet carrying a
cylinder), one per build option:
  noslip        noslip_iterations 4
  surrogate     contact_surrogate, the backward with the surrogates off and on (cone_mu, impulse_clip)
  contact_grad  contact_grad, the loss also of the contact table
  diagexact     the exact constraint diagonal
  fixtures      the table a fixture placed per world
  latency       DK_FOREST_LATENCY=1
  rows          robot with frictionloss, joint limit, joint equality and tendon limit rows ahead of the contacts'
  bam           robot with the BAM servo model
  mimic         robot with fixed-ratio mimic knees
  terrain       boxes, spheres and capsules on terrain boxes and an object slot, cylinders on them (terrain_native:
                TerrainConfig mode "native", without boxes)
  object_pool   a body with a per-world box, capsule and sphere (PhysicsParams object_pool) among cylinders

  PYTHONPATH=src python scripts/forest/adj_pool_check.py                       # every scene, the comparison only
  PYTHONPATH=src python scripts/forest/adj_pool_check.py --scenes mesh --reps 20 --nworld 1024 --json out.json
Exit status 1 when a scene fails."""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

OCT = " ".join(f"{x} {y} {z}" for x, y, z in ((.05, 0, 0), (-.05, 0, 0), (0, .05, 0), (0, -.05, 0), (0, 0, .05),
                                              (0, 0, -.05), (.035, .035, .03), (-.035, -.035, -.03)))
SHAPE = dict(box='type="box" size=".05 .05 .04"', capsule='type="capsule" size=".03 .04"', sphere='type="sphere" size=".04"',
             cylinder='type="cylinder" size=".045 .04"', mesh='type="mesh" mesh="oct"')
SCENES = dict(box=("box", "box", "box", "box", "box", "box"),
              capbox=("box", "capsule", "box", "sphere", "box", "capsule"),
              cyl=("cylinder", "box", "cylinder", "capsule", "cylinder", "cylinder"),
              mesh=("box", "mesh", "cylinder", "mesh", "mesh", "capsule"))
SCENES.update(cyl_ell=SCENES["cyl"], size=("box", "cylinder", "capsule", "box", "cylinder", "capsule"),
              margin=SCENES["cyl"], wide=SCENES["cyl"] * 2 + ("cylinder",))
ROUND = ("cylinder", "capsule", "sphere", "cylinder", "cylinder", "capsule")
SCENES.update({k: ROUND for k in ("noslip", "surrogate", "contact_grad", "diagexact", "fixtures", "latency")})
SCENES.update({k: ("cylinder", "sphere", "capsule") for k in ("rows", "bam", "mimic")})
SCENES.update(terrain=("box", "cylinder", "sphere", "capsule", "cylinder", "capsule"),
              terrain_native=("capsule", "cylinder", "sphere", "sphere", "cylinder", "capsule"),
              object_pool=("cylinder", "capsule", "cylinder", "sphere", "cylinder", "cylinder"))
ROUNDING = ("box", "size", "mesh", "object_pool")  # the scenes with box-box or mesh pairs: gradients to rounding
ENV = dict(latency=dict(DK_FOREST_LATENCY="1"))
TERRAIN = ("0 0 -.05", ".5 .5 .05"), (".11 0 .003", ".05 .3 .003")  # the terrain scene's boxes: pos, size
POOL = (("p0", "box", (.05, .05, .02), (0, 0, 0)), ("p1", "capsule", (.02, .03, 0), (0, 0, .04)),
        ("p2", "sphere", (.025, 0, 0), (.03, .03, .03)))  # the object_pool scene's slots: name, type, size, pos


def robot(scene):
    """(bodies, the rest) of a torso on three legs of two hinges each, the feet cylinders."""
    rows = scene == "rows"
    legs = "".join(
        f'<body name="t{i}" pos="{.04 * np.cos(a):.5f} {.04 * np.sin(a):.5f} -.02"><joint name="hip{i}" axis="{-np.sin(a):.5f} '
        f'{np.cos(a):.5f} 0"/><geom name="t{i}" type="capsule" fromto="0 0 -.005 0 0 -.03" size=".01" mass=".03"/>'
        f'<body name="s{i}" pos="0 0 -.04"><joint name="knee{i}" axis="{-np.sin(a):.5f} {np.cos(a):.5f} 0"/>'
        f'<geom name="s{i}" type="cylinder" fromto="0 0 0 0 0 -.03" size=".014" mass=".03"/></body></body>'
        for i, a in enumerate(np.arange(3) * 2 * np.pi / 3))
    body = (f'<body name="torso" pos="0 0 .092"><freejoint/><geom name="torso" type="cylinder" size=".06 .012" mass=".3"/>'
            f'{legs}</body>')
    jnt = 'range="-.05 .05" limited="true" frictionloss=".02"' if rows else 'range="-.6 .6" limited="true"'
    act = "".join(f'<position name="{j}{i}" joint="{j}{i}" kp="2" ctrlrange="-.3 .3"/>' for i in range(3)
                  for j in ("hip", "knee"))
    rest = f"<actuator>{act}</actuator>"
    if scene in ("rows", "mimic"):
        rest += "<equality>" + "".join(f'<joint joint1="knee{i}" joint2="hip{i}" polycoef="0 -.8 0 0 0"/>'
                                       for i in range(1 if rows else 3)) + "</equality>"
    if rows:
        rest += ('<tendon><fixed name="hips" limited="true" range="-.02 .02"><joint joint="hip1" coef="1"/>'
                 '<joint joint="hip2" coef="1"/></fixed></tendon>')
    return body, rest, f'<joint damping=".05" armature=".001" {jnt}/>'


def mjcf(scene, states=False):
    """Bodies in stacks of three over a table, close enough to rest on and against each other. states: the terrain scene
    with its terrain as geoms (the model of states())."""
    opt = 'cone="elliptic"' if scene == "cyl_ell" else 'noslip_iterations="4"' if scene == "noslip" else ""
    geom = ('condim="4" friction="0.8 0.01 0.0001"' if scene == "cyl_ell" else 'friction="0.8"') + (
        ' margin="0.004"' if scene == "margin" else "")
    first, rest, joint, z0 = "", "", "", 0.05
    if scene in ("rows", "bam", "mimic"):
        first, rest, joint = robot(scene)
        z0 = 0.145  # the stack on the torso
    if scene == "object_pool":
        first = '<body name="obj" pos="0.055 0.1 0.022"><freejoint/>' + "".join(
            f'<geom name="{n}" type="{k}" size="{" ".join(str(x) for x in s if x)}" pos="{x} {y} {z}" mass="0.1"/>'
            for n, k, s, (x, y, z) in POOL) + "</body>"
    table = '<geom name="table" type="box" size=".5 .5 .05" pos="0 0 -.05"/>'
    if scene.startswith("terrain"):
        table = "".join(f'<geom name="ter{k}" type="box" pos="{p}" size="{s}"/>' for k, (p, s) in enumerate(TERRAIN)) \
            if states else '<geom name="floor" type="plane" size="1 1 .1"/>'
    if scene == "fixtures":
        fix = json.dumps([dict(name="table", root="table", export=[0, 0, -.05, 1, 0, 0, 0], geoms=["table"], sites=[], roots=[])])
        rest += f"<custom><text name='nablaengine_fixtures' data='{fix}'/></custom>"
    bodies = "".join(
        f'<body name="b{i}" pos="{0.11 * (i // 3 % 3):.3f} {0.11 * (i // 9):.3f} {z0 + 0.092 * (i % 3):.3f}"><freejoint/>'
        f'<geom name="g{i}" {SHAPE[s]} mass="0.2"/></body>' for i, s in enumerate(SCENES[scene]))
    return (f'<mujoco><option timestep="0.002" integrator="implicitfast" {opt}/><default><geom {geom} solref="0.01 1"/>{joint}'
            f'</default><asset><mesh name="oct" vertex="{OCT}"/></asset><worldbody>{table}{first}{bodies}</worldbody>{rest}'
            '</mujoco>')


def states(m, n):
    """(qpos, qvel, ctrl) of n contact-rich states: MuJoCo C rollouts from perturbed stacks, read while they settle and
    topple."""
    import mujoco
    rng, d, q, v, u = np.random.default_rng(0), mujoco.MjData(m), [], [], []
    free = [int(m.jnt_qposadr[j]) for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
    while len(q) < n:
        mujoco.mj_resetData(m, d)
        for a in free:
            d.qpos[a:a + 2] += rng.uniform(-0.012, 0.012, 2)
            r = rng.normal(size=3) * 0.06
            d.qpos[a + 3:a + 7] = np.r_[1.0, r / 2] / np.linalg.norm(np.r_[1.0, r / 2])
        d.qvel[:] = rng.normal(0, 0.1, m.nv)
        d.ctrl[:] = rng.uniform(*m.actuator_ctrlrange.T) if m.nu else 0
        for k in range(120):
            mujoco.mj_step(m, d)
            if k % 20 == 19:
                q.append(d.qpos.copy())
                v.append(d.qvel.copy())
                u.append(d.ctrl.copy())
    return np.array(q[:n]), np.array(v[:n]), np.array(u[:n])


def setup(scene):
    """(model, init()'s arguments, the backward's arguments per gradient call) of a scene."""
    import mujoco
    from nablaengine import engines
    from nablaengine.envs import convert
    from nablaengine.params import PhysicsParams
    m = convert.to_engine(mjcf(scene), native_ccd="off" if scene in ("box", "size", "object_pool", "terrain") else "source").model
    kw, calls = {}, [{}]
    if scene == "size":  # the first box's half-extents per world
        kw["params"] = PhysicsParams(("object_size",), size_geom="g0", object_size_max=(0.055, 0.055, 0.045))
    elif scene == "object_pool":
        mx = [tuple(1.1 * x for x in s) for _, _, s, _ in POOL]
        kw["params"] = PhysicsParams(("object_pool",), pool_geoms=tuple(n for n, *_ in POOL), pool_size_max=tuple(mx),
                                     pool_reach=tuple(0.02 + float(np.linalg.norm(p) + np.linalg.norm(s))
                                                      for (*_, p), s in zip(POOL, mx)))
    elif scene == "mimic":
        kw["params"] = PhysicsParams(mimic=True)
    elif scene == "bam":
        kw["actuator"] = "bam"
    elif scene == "surrogate":
        kw["contact_surrogate"], calls = True, [{}, dict(cone_mu=0.5, impulse_clip=0.01)]
    elif scene == "contact_grad":
        kw["contact_grad"] = True
    elif scene == "diagexact":
        m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_DIAGEXACT)
    elif scene.startswith("terrain"):
        from nablaengine.terrain import TerrainConfig
        kw["terrain"] = TerrainConfig(geoms=[f"g{i}" for i, s in enumerate(SCENES[scene]) if s != "cylinder"], objects=1,
                                      mode="native" if scene == "terrain_native" else "analytic")
    engines.prefer_forest(m)
    return m, dict(kw, model=m, foot_pairs=[], max_contacts=96 if scene == "wide" else 64), calls


def set_terrain(ffi):
    import mujoco
    from nablaengine.terrain import Terrain
    boxes = "".join(f'<geom type="box" pos="{p}" size="{s}"/>' for p, s in TERRAIN)
    ffi.set_terrain(Terrain.from_model(mujoco.MjModel.from_xml_string(f"<mujoco><worldbody>{boxes}</worldbody></mujoco>")))


def inputs(m, a, kw, info):
    """dict(q, v, u, com, act) of a.nworld worlds and (wq, wv) the output's weights."""
    import mujoco
    nw, rng = a.nworld, np.random.default_rng(1)
    ref = mujoco.MjModel.from_xml_string(mjcf(a.scene, states=True)) if a.scene.startswith("terrain") else m
    q, v, u = (np.tile(x, (nw // len(x) + 1, 1))[:nw] for x in states(ref, 96))
    v = v + rng.normal(0, 1e-3, v.shape)
    com, lay, P = np.zeros((nw, int(info["com_words"])), np.float32), info["com_layout"], kw.get("params")
    if a.scene == "size":
        com[:, 3:] = P.pack(m.nv, object_size=m.geom_size[m.geom("g0").id] * rng.uniform(0.95, 1.05, (nw, 3)))
    elif a.scene == "object_pool":
        s = np.array([[*s, *p, 1, 0, 0, 0, 1] for _, _, s, p in POOL], float)[None].repeat(nw, 0)
        s[..., :3] *= rng.uniform(0.95, 1.05, s[..., :3].shape)
        s[..., 3:6] += rng.uniform(-0.002, 0.002, s[..., 3:6].shape)
        s[:, 2, 10] = np.arange(nw) % 4 != 0  # the sphere: off in every fourth world
        com[:, 3:] = P.pack(m.nv, object_pool=s.reshape(nw, -1))
    elif a.scene == "fixtures":  # the table's placement: a shift of up to 2 mm and a turn of up to 0.01 rad
        com[:, 3:6] = rng.uniform(-0.002, 0.002, (nw, 3))
        com[:, 6:10] = np.c_[np.ones(nw), rng.uniform(-0.005, 0.005, (nw, 3))]
        com[:, 6:10] /= np.linalg.norm(com[:, 6:10], axis=1, keepdims=True)
    elif a.scene.startswith("terrain"):
        from nablaengine import terrain as T
        o, w = lay["objects"]
        com[:, o:o + w] = [np.ravel(T.box_object((0.0, y, 0.004), np.eye(3), (0.04, 0.05, 0.004)))
                           for y in rng.uniform(-0.03, 0.03, nw)]
    act = None
    if info.get("act_words"):
        from nablaengine.actuators import bam
        act = bam.initial_state(m.nv, nw, vin0=7.4, drop=0.1)
    x = dict(q=q, v=v, u=u, com=com, act=act)
    return ({k: None if y is None else np.asarray(y, np.float32) for k, y in x.items()}, rng.normal(size=q.shape),
            rng.normal(size=v.shape))


def contact_weights(shape):
    """The contact table's weights in the loss: small, on the forces too."""
    return np.random.default_rng(2).normal(size=tuple(shape)) * 1e-2


def same_bits(x, y):
    return all(np.array_equal(p.view(np.uint32), r.view(np.uint32)) for p, r in zip(x, y))


def result(a, f, g, again, **kw):
    np.savez(a.out, q=f[0], v=f[1], g=np.concatenate([x.reshape(len(x), -1) for x in g], 1).astype(np.float32))
    print("RESULT " + json.dumps(dict(repeatable=bool(again), **kw)))


def cmd_torch(a):
    """cmd_run through nablaengine.torch_ffi (no timing)."""
    import torch
    from nablaengine import jax_ffi, torch_ffi
    if a.scene != "bam":
        jax_ffi.VARIANTS = torch_ffi.VARIANTS = (jax_ffi.FWD_VARIANT,)
    m, kw, calls = setup(a.scene)
    info = torch_ffi.init(**kw)
    if "terrain" in kw:
        set_terrain(torch_ffi)
    x, wq, wv = inputs(m, a, kw, info)
    t = lambda y, g=False: torch.tensor(y, dtype=torch.float32, device="cuda", requires_grad=g)
    B, out, con = a.nworld, [], bool(kw.get("contact_grad"))
    for _ in range(2):
        g = []
        for c in calls:
            z = {k: t(y, True) for k, y in x.items() if y is not None}
            r = torch_ffi.step(z["q"], z["v"], t(np.zeros((B, m.nv))), z["u"], t(np.ones(B)), z["com"], substeps=a.substeps,
                               contacts=con, **dict(c, act=z["act"]) if "act" in z else c)
            loss = (t(wq) * r[0]).sum() + (t(wv) * r[1]).sum()
            if con:
                loss = loss + (t(contact_weights(r[-1].shape)) * r[-1]).sum()
            loss.backward()
            g += [y.grad.cpu().numpy() for y in z.values() if y.grad is not None]
        out.append(([r[0].detach().cpu().numpy(), r[1].detach().cpu().numpy()], g))
    result(a, *out[0], same_bits(out[0][0] + out[0][1], out[1][0] + out[1][1]),
           pool=hasattr(torch_ffi._STATE["lib"], "dk_apool_reserve"), build_s=None, ms=None, ncon=float(torch_ffi.last_contacts()["valid"].sum(-1).float().mean()), ncon_max=None,
           nv=int(m.nv), device=torch.cuda.get_device_name(), mismatch=None)


def cmd_run(a):
    import jax
    import jax.numpy as jnp
    from nablaengine import jax_ffi
    if a.scene != "bam":  # (one adjoint variant: the default gradient mode; a BAM build takes all of them)
        jax_ffi.VARIANTS = (jax_ffi.FWD_VARIANT,)
    m, kw, calls = setup(a.scene)
    t0 = time.time()
    info = jax_ffi.init(**kw)
    build = time.time() - t0
    if "terrain" in kw:
        set_terrain(jax_ffi)
    f32 = lambda x: jnp.asarray(np.asarray(x, np.float32))
    x, wq, wv = inputs(m, a, kw, info)
    x, wq, wv = {k: f32(y) for k, y in x.items() if y is not None}, f32(wq), f32(wv)
    warm, fric = jnp.zeros((a.nworld, m.nv), jnp.float32), jnp.ones((a.nworld,), jnp.float32)
    con = bool(kw.get("contact_grad"))
    wc = None

    def step(x, **c):
        return jax_ffi.step(x["q"], x["v"], warm, x["u"], fric, x["com"], substeps=a.substeps, contacts=con,
                            **dict(c, act=x["act"]) if "act" in x else c)

    def loss(x, c):
        r = step(x, **c)
        return jnp.sum(wq * r[0]) + jnp.sum(wv * r[1]) + (jnp.sum(wc * r[-1]) if con else 0.0)
    fwd = jax.jit(step)
    if con:
        wc = f32(contact_weights(np.shape(fwd(x)[-1])))
    grads = [jax.jit(lambda x, c=c: jax.grad(loss)(x, c)) for c in calls]
    leaves = lambda: [np.asarray(y) for g in grads for y in jax.tree.leaves(g(x))]
    jax_ffi.read_diagnostics()
    g = leaves()
    mismatch = int(jax_ffi.read_diagnostics().get("replay_mismatch_worlds", 0))
    again = same_bits(g, leaves())
    f = [np.asarray(y) for y in fwd(x)[:2]]
    r = jax_ffi.forward(x["q"], x["v"], warm, x["u"], fric, x["com"], substeps=1, iterations=10, contacts=True,
                        act=x.get("act"))
    ncon = np.asarray(jax_ffi.contact_table(r[-1])["valid"]).sum(-1)
    ms = {}
    for name, fn in (("grad", grads[-1]), ("forward", fwd)):
        t = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            jax.block_until_ready(fn(x))
            t.append(1e3 * (time.perf_counter() - t0))
        ms[name] = float(np.median(t)) if t else None
    result(a, f, g, again, pool=bool(info.get("adj_pool")), build_s=round(build, 1), ms=ms, ncon=float(ncon.mean()),
           ncon_max=int(ncon.max()), nv=int(m.nv), device=str(jax.devices()[0].device_kind), mismatch=mismatch)


def check(scene, a, work):
    out, r, runs = {}, {}, {}
    for pool in ("0", "1"):
        path = os.path.join(work, f"{scene}_{pool}.npz")
        p = subprocess.Popen([sys.executable, __file__, "run", "--scene", scene, "--out", path, "--nworld", str(a.nworld),
                              "--reps", str(a.reps), "--substeps", str(a.substeps)] + ["--torch"] * a.torch,
                             env={**os.environ, "DK_ENGINE": "forest", **ENV.get(scene, {}), "DK_ADJ_POOL": pool},
                             stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        runs[pool] = p, path, p.communicate() if a.reps else None  # (timed runs one after the other)
    for pool, (p, path, text) in runs.items():
        stdout, stderr = text or p.communicate()
        line = [x for x in stdout.splitlines() if x.startswith("RESULT ")]
        if p.returncode or not line:
            [q.kill() for q, *_ in runs.values()]
            return dict(scene=scene, ok=False, error=(stderr or stdout)[-1500:])
        r[pool], out[pool] = json.loads(line[0][7:]), np.load(path)
    A, B = out["0"], out["1"]
    ga, gb = A["g"], B["g"]
    rel = np.linalg.norm(ga - gb, axis=1) / np.maximum(np.linalg.norm(ga, axis=1), 1e-30)
    fwd, bits = same_bits((A["q"], A["v"]), (B["q"], B["v"])), same_bits((ga,), (gb,))
    finite = bool(np.isfinite(ga).all() and np.isfinite(gb).all())
    ok = fwd and finite and r["1"]["repeatable"] and r["1"]["pool"] and not r["0"]["pool"] and r["1"]["ncon"] > 0 and (
        r["0"]["mismatch"] == r["1"]["mismatch"]) and (
        bits if scene not in ROUNDING else float(rel.max()) <= a.tol)
    return dict(scene=scene, ok=bool(ok), forward_bitwise=fwd, grad_bitwise=bits, repeatable=r["1"]["repeatable"],
                grad_rel_max=float(rel.max()), grad_rel_median=float(np.median(rel)), finite=finite, nworld=a.nworld,
                substeps=a.substeps, ms_default=r["0"]["ms"], ms_pool=r["1"]["ms"],
                **{k: r["1"][k] for k in ("ncon", "ncon_max", "nv", "mismatch", "device")},
                build_s=[r["0"]["build_s"], r["1"]["build_s"]])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", choices=("check", "run"), default="check")
    ap.add_argument("--scenes", default=",".join(SCENES))
    ap.add_argument("--scene")
    ap.add_argument("--out")
    ap.add_argument("--nworld", type=int, default=256)
    ap.add_argument("--substeps", type=int, default=4)
    ap.add_argument("--reps", type=int, default=0)
    ap.add_argument("--tol", type=float, default=2e-5, help="box-box and mesh pairs: the largest relative difference per world")
    ap.add_argument("--torch", action="store_true", help="through the PyTorch interface")
    ap.add_argument("--json")
    a = ap.parse_args()
    if a.cmd == "run":
        return cmd_torch(a) if a.torch else cmd_run(a)
    res = []
    with tempfile.TemporaryDirectory() as work:
        for s in a.scenes.replace(":", ",").split(","):
            res.append(check(s, a, work))
            print(json.dumps(res[-1]), flush=True)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(res, f, indent=1)
    bad = [r["scene"] for r in res if not r["ok"]]
    print("FAILED: " + ", ".join(bad) if bad else f"PASSED: {len(res)} scenes")
    sys.exit(bool(bad))


if __name__ == "__main__":
    main()
