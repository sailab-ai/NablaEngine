"""Per-world actuator gains (PhysicsParams actuator_kp, actuator_kv; forest_engine.actuator_gains) on the forest engine:
forward against MuJoCo C (float64) and MuJoCo Warp with each world's gains in the model (gainprm[0], biasprm[1] = -kp,
biasprm[2] = -kv), gradients against central differences of MuJoCo C, bitwise checks and cost.

Scenes (--scene):
  arm[:euler|:euler0]  a built-in scene: two hinges and a slide on position servos (j1 with a forcerange, j2 with a
                 joint actfrcrange: both saturate) and a free box the tip pushes; :euler the Euler integrator (the
                 actuators' kv explicit), :euler0 also without joint damping (explicit Euler)
  g1             the mjlab G1 (fixtures/mjlab/g1_train.mjb) on the forest engine, its PD servos (jnt actfrcrange
                 limits); states from the corpus benchmarks/data/mf_s0.npz
  xml:PATH       an MJCF scene (e.g. a hand with an object; includes flattened) converted by
                 nablaengine.envs.convert.to_engine(invweight="geom"); MuJoCo C / MuJoCo Warp run the source scene
                 (with per-geom inverse weights the source is the engine's reference); --pyramidal sets the pyramidal
                 cone in both (the parameters refuse the elliptic one), --substeps the control step (default 4)
Gains per world: the model's kp x logU(0.75, 1.5) and kv x logU(0.5, 2.0) per actuator (--kp-range, --kv-range).

  ref      (MuJoCo C, MuJoCo Warp): --nworld states (arm / hand: MuJoCo C rollouts of random setpoints from the
           scene's start; g1: the corpus), each world's gains, ctrl drawn so that some actuators saturate
           (--ctrl-scale); one control step (--substeps) of MuJoCo C (float64, --iterations Newton, tolerance 1e-12)
           and MuJoCo Warp (float32, batched gainprm / biasprm), with each world's clamp counts
  run      (JAX; --api torch: PyTorch) the engine on REF's inputs: --mode params (one build with every world's
           gains), defaults (the params build at the model's gains in every world), plain (the build without
           parameters); outputs and the VJPs of fixed random cotangents for each --clamp-kv (dump NPZ)
  fwd      a params dump against REF: qvel relative error per world vs MuJoCo C and vs MuJoCo Warp (and MuJoCo Warp vs
           C), all worlds and the worlds with a saturated actuator
  grad     a params dump's VJP (qpos, qvel, ctrl, actuator_kp, actuator_kv) against central differences of MuJoCo C
           (float64) in random directions; a column whose +-eps runs change a clamp, a ctrl clamp or a constraint row
           (count, type, active set) is left out
  selffd   (JAX) the params build's VJP against central differences of its own forward (float32, relative step
           --eps): for the clamp_implicit options (DK_CLAMP_IMPLICIT=1 / 2), which MuJoCo C 3.17 does not have
  compare  bitwise equality of two dumps' outputs and VJPs
  refusals the unsupported actuators and builds raise ValueError (CPU; exit 1 otherwise)
  time     (JAX) forward and forward + backward per control step at --nworld worlds, params vs plain (interleaved)

  python scripts/forest/actuator_gains_check.py ref --scene arm --out runs/ag/arm_ref.npz
  python scripts/forest/actuator_gains_check.py run --scene arm --ref runs/ag/arm_ref.npz --dump runs/ag/arm_p.npz
  python scripts/forest/actuator_gains_check.py fwd --ref runs/ag/arm_ref.npz --dump runs/ag/arm_p.npz
  python scripts/forest/actuator_gains_check.py grad --scene arm --ref runs/ag/arm_ref.npz --dump runs/ag/arm_p.npz
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
os.environ.setdefault("DK_ENGINE", "forest")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
FIELDS = ("actuator_kp", "actuator_kv")

ARM = """<mujoco model="actuator_gains_arm">
  <option timestep="0.002" integrator="implicitfast"/>
  <default><geom contype="0" conaffinity="0"/></default>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 .1"/>
    <body name="l1" pos="0 0 .3">
      <joint name="j1" type="hinge" axis="0 0 1" damping=".2" armature=".01" range="-2 2" limited="true"/>
      <geom name="c1" type="capsule" fromto="0 0 0 .25 0 0" size=".03" mass="1"/>
      <body name="l2" pos=".25 0 0">
        <joint name="j2" type="hinge" axis="0 1 0" damping=".1" armature=".01" actuatorfrcrange="-3 3"/>
        <geom name="c2" type="capsule" fromto="0 0 0 .2 0 -.1" size=".025" mass=".6"/>
        <body name="l3" pos=".2 0 -.1">
          <joint name="j3" type="slide" axis="1 0 0" damping=".5" range="-.05 .05" limited="true"/>
          <geom name="tip" type="sphere" size=".03" mass=".2"/>
        </body>
      </body>
    </body>
    <body name="box" pos=".45 0 .04"><freejoint/><geom name="b" type="box" size=".04 .04 .04" mass=".3"/></body>
  </worldbody>
  <contact>
    <pair geom1="floor" geom2="b" friction=".8 .8"/>
    <pair geom1="tip" geom2="b" friction=".8 .8"/>
  </contact>
  <actuator>
    <position joint="j1" kp="30" kv="2" ctrlrange="-1.5 1.5" forcerange="-4 4"/>
    <position joint="j2" kp="20" kv="1" ctrlrange="-1 1"/>
    <position joint="j3" kp="200" kv="5" ctrlrange="-.05 .05"/>
  </actuator>
</mujoco>"""


def load(a):
    """dict(src: the MuJoCo C / MuJoCo Warp model, eng: the engine's, fp: foot pairs, cb: com_body, sub: substeps,
    corpus: the G1's states or None)."""
    import mujoco
    s = a.scene
    if s.startswith("arm"):
        xml = ARM
        if s in ("arm:euler", "arm:euler0"):
            xml = xml.replace('integrator="implicitfast"', 'integrator="Euler"')
        if s == "arm:euler0":
            for d in ('damping=".2"', 'damping=".1"', 'damping=".5"'):
                xml = xml.replace(d, 'damping="0"')
        m = mujoco.MjModel.from_xml_string(xml)
        return dict(src=m, eng=m, fp=[], cb=None, sub=4, corpus=None)
    if s == "g1":
        m = mujoco.MjModel.from_binary_path(str(REPO / "fixtures" / "mjlab" / "g1_train.mjb"))
        meta = json.loads((REPO / "fixtures" / "mjlab" / "g1_meta.json").read_text())
        z = np.load(REPO / "benchmarks" / "data" / "mf_s0.npz")
        return dict(src=m, eng=m, fp=list(meta["foot_pairs"]), cb=None, sub=4, corpus=z)
    if s.startswith("xml:"):
        src = mujoco.MjModel.from_xml_path(s[4:])
        eng = engine_model(Path(s[4:]))
        if getattr(a, "pyramidal", False):
            for x in (src, eng):
                x.opt.cone = int(mujoco.mjtCone.mjCONE_PYRAMIDAL)
        return dict(src=src, eng=eng, fp=[], cb=None, sub=4, corpus=None)
    raise SystemExit(f"--scene {s!r}: arm[:euler|:euler0], g1 or xml:PATH")


def engine_model(path):
    """The engine model of an MJCF scene file: nablaengine.envs.convert.to_engine(text, the meshdir's mesh files,
    invweight="geom") (the converted bodies' contacts keep their source inverse weights)."""
    import xml.etree.ElementTree as ET
    from nablaengine.envs import convert
    text = path.read_text()
    comp = ET.fromstring(text).find("compiler")
    base = path.parent / ((comp.get("meshdir") or comp.get("assetdir") or "") if comp is not None else "")
    assets = {str(p.relative_to(base)): p.read_bytes() for p in base.rglob("*")
              if p.is_file() and p.suffix.lower() in (".stl", ".obj", ".msh")}
    return convert.to_engine(text, assets, invweight="geom").model


def free_quat(m):
    import mujoco
    return [int(m.jnt_qposadr[j]) + 3 + k for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE
            for k in range(4)]


def set_gains(m, kp, kv):
    """m's actuators at gains kp, kv (in place; MuJoCo's position servo: gainprm[0] = kp, biasprm[1:3] = -kp, -kv)."""
    m.actuator_gainprm[:, 0] = kp
    m.actuator_biasprm[:, 1] = -np.asarray(kp)
    m.actuator_biasprm[:, 2] = -np.asarray(kv)


def model_gains(m):
    return np.array(m.actuator_gainprm[:, 0], np.float64), np.array(-m.actuator_biasprm[:, 2], np.float64)


def raw_force(m, d, kp, kv):
    """Per actuator the unclamped force at d's state and ctrl (ctrl clamped to ctrlrange) and the actuator / joint
    clamp flags, as MuJoCo's order (forcerange, then the joint's actfrcrange)."""
    lo, hi = m.actuator_ctrlrange.T
    u = np.where(m.actuator_ctrllimited.astype(bool), np.clip(d.ctrl, lo, hi), d.ctrl)
    j = m.actuator_trnid[:, 0]
    q, v = d.qpos[m.jnt_qposadr[j]], d.qvel[m.jnt_dofadr[j]]
    f = kp * (u - q) - kv * v
    fl = m.actuator_forcelimited.astype(bool)
    ac = fl & ((f <= m.actuator_forcerange[:, 0]) | (f >= m.actuator_forcerange[:, 1]))
    fc = np.where(fl, np.clip(f, m.actuator_forcerange[:, 0], m.actuator_forcerange[:, 1]), f)
    jl = m.jnt_actfrclimited[j].astype(bool)
    jc = jl & ((fc <= m.jnt_actfrcrange[j, 0]) | (fc >= m.jnt_actfrcrange[j, 1]))
    uc = m.actuator_ctrllimited.astype(bool) & (u != d.ctrl)
    return f, ac, jc, uc


def c_run(m, d, q, v, w, u, kp, kv, nsub, sig=False):
    """One control step of MuJoCo C from (q, v, u) with gains (kp, kv): (q', v'[, signature]); the signature is per
    substep the clamp flags and the constraint rows (count, types, ids, active)."""
    import mujoco
    keep = model_gains(m)
    set_gains(m, kp, kv)
    mujoco.mj_resetData(m, d)
    d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, u
    d.qacc_warmstart[:] = w
    S = []
    for _ in range(nsub):
        if sig:
            _, ac, jc, uc = raw_force(m, d, kp, kv)
        mujoco.mj_step(m, d)
        if sig:
            n = d.nefc
            S.append((ac.tobytes(), jc.tobytes(), uc.tobytes(), d.efc_type[:n].tobytes(), d.efc_id[:n].tobytes(),
                      (d.efc_force[:n] != 0).tobytes()))
    set_gains(m, *keep)
    return (d.qpos.copy(), d.qvel.copy(), S) if sig else (d.qpos.copy(), d.qvel.copy())


def ref_model(m, iterations):
    import copy
    r = copy.deepcopy(m)
    r.opt.iterations, r.opt.tolerance, r.opt.ls_tolerance, r.opt.ls_iterations = iterations, 1e-12, 1e-12, 50
    return r


def draw_gains(m, B, rng, kpr, kvr):
    kp0, kv0 = model_gains(m)
    kp = kp0 * np.exp(rng.uniform(np.log(kpr[0]), np.log(kpr[1]), (B, m.nu)))
    kv = kv0 * np.exp(rng.uniform(np.log(kvr[0]), np.log(kvr[1]), (B, m.nu)))
    return kp, kv


def cmd_ref(a):
    import mujoco
    S = load(a)
    m, sub = S["src"], a.substeps or S["sub"]
    rng = np.random.default_rng(a.seed)
    B = a.nworld
    kp, kv = draw_gains(m, B, rng, a.kp_range, a.kv_range)
    lo, hi = m.actuator_ctrlrange.T
    lim = m.actuator_ctrllimited.astype(bool)
    if S["corpus"] is not None:
        z = S["corpus"]
        Q, V, W, U = (np.asarray(z[k][:B], np.float64) for k in ("qpos", "qvel", "qacc_warmstart", "ctrl"))
        j = m.actuator_trnid[:, 0]
        U = U + a.ctrl_scale * rng.standard_normal(U.shape)
        U = np.where(lim, np.clip(U, lo, hi), U)
        del j
    else:
        d = mujoco.MjData(m)
        Q, V, W = np.zeros((B, m.nq)), np.zeros((B, m.nv)), np.zeros((B, m.nv))
        U = np.zeros((B, m.nu))
        span = np.where(lim, hi - lo, 2.0)
        mid = np.where(lim, 0.5 * (lo + hi), 0.0)
        for i in range(B):
            keep = model_gains(m)
            set_gains(m, kp[i], kv[i])
            mujoco.mj_resetData(m, d)
            d.qpos[:] = m.qpos0
            for _ in range(a.steps):
                d.ctrl[:] = mid + 0.5 * span * rng.uniform(-1, 1, m.nu)
                for _ in range(sub):
                    mujoco.mj_step(m, d)
            set_gains(m, *keep)
            Q[i], V[i], W[i] = d.qpos, d.qvel, d.qacc_warmstart
            U[i] = mid + 0.5 * span * a.ctrl_scale * rng.uniform(-1, 1, m.nu)
    Q, V, W, U = (x.astype(np.float32).astype(np.float64) for x in (Q, V, W, U))
    kp, kv = kp.astype(np.float32).astype(np.float64), kv.astype(np.float32).astype(np.float64)
    rm = ref_model(m, a.iterations)
    d = mujoco.MjData(rm)
    cq, cv = np.zeros((B, m.nq)), np.zeros((B, m.nv))
    nac, njc = np.zeros(B, int), np.zeros(B, int)
    for i in range(B):
        cq[i], cv[i], sg = c_run(rm, d, Q[i], V[i], W[i], U[i], kp[i], kv[i], sub, sig=True)
        nac[i] = max(int(np.frombuffer(x[0], bool).sum()) for x in sg)
        njc[i] = max(int(np.frombuffer(x[1], bool).sum()) for x in sg)
    out = dict(qpos=Q, qvel=V, warm=W, ctrl=U, kp=kp, kv=kv, c_qpos=cq, c_qvel=cv, sat_force=nac, sat_joint=njc,
               substeps=sub, iterations=a.iterations)
    if not a.no_mjw:
        out.update(zip(("w_qpos", "w_qvel"), mjw_run(m, Q, V, W, U, kp, kv, sub, a.iterations)))
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    np.savez(a.out, **out)
    print(json.dumps(dict(scene=a.scene, nworld=B, substeps=sub, worlds_force_saturated=int((nac > 0).sum()),
                          worlds_joint_saturated=int((njc > 0).sum()), out=a.out)))


def mjw_run(m, Q, V, W, U, kp, kv, sub, iterations):
    """One control step of MuJoCo Warp with batched gains (gainprm / biasprm per world)."""
    import copy
    import mujoco
    import warp as wp
    import mujoco_warp as mjw
    m = copy.deepcopy(m)
    m.opt.iterations = iterations
    B = len(Q)
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, mujoco.MjData(m), nworld=B, nconmax=64, njmax=256)
    g = np.tile(m.actuator_gainprm, (B, 1, 1)).astype(np.float32)
    b = np.tile(m.actuator_biasprm, (B, 1, 1)).astype(np.float32)
    g[:, :, 0], b[:, :, 1], b[:, :, 2] = kp, -kp, -kv
    mw.actuator_gainprm = wp.array(g, dtype=mw.actuator_gainprm.dtype)
    mw.actuator_biasprm = wp.array(b, dtype=mw.actuator_biasprm.dtype)
    for k, x in (("qpos", Q), ("qvel", V), ("qacc_warmstart", W), ("ctrl", U)):
        wp.copy(getattr(dw, k), wp.array(np.ascontiguousarray(x, np.float32)))
    for _ in range(sub):
        mjw.step(mw, dw)
    return dw.qpos.numpy().astype(np.float64), dw.qvel.numpy().astype(np.float64)


def j32(x):
    import jax.numpy as jnp
    return jnp.asarray(np.ascontiguousarray(x, np.float32))


def engine(S, mode, api="jax"):
    from nablaengine.params import PhysicsParams
    if api == "torch":
        from nablaengine import torch_ffi as ffi
    else:
        from nablaengine import jax_ffi as ffi
    m = S["eng"]
    P = PhysicsParams(FIELDS, nu=m.nu) if mode != "plain" else None
    kw = {"params": P} if P else {}
    info = ffi.init(model=m, foot_pairs=S["fp"], com_body=S["cb"], **kw)
    return P, info


def com_rows(S, P, info, kp, kv, mode):
    m = S["eng"]
    B = len(kp)
    if P is None:
        return np.zeros((B, int(info["com_words"])), np.float32), 0
    vals = P.defaults(m, S["fp"]) if mode == "defaults" else dict(actuator_kp=kp, actuator_kv=kv)
    pw = np.broadcast_to(P.pack(m.nv, **vals), (B, P.width(m.nv)))
    cw0 = int(info["com_words"]) - pw.shape[1]
    return np.concatenate([np.zeros((B, cw0), np.float32), pw], 1), cw0


def fric(S, B):
    m = S["eng"]
    return np.full(B, float(m.pair_friction[S["fp"][0], 0]) if S["fp"] else 0.0, np.float32)


def cmd_run(a):
    S = load(a)
    r = np.load(a.ref)
    m = S["eng"]
    B = min(a.nworld, len(r["qpos"]))
    sub, it = int(r["substeps"]), int(r["iterations"]) if a.iterations is None else a.iterations
    P, info = engine(S, a.mode, a.api)
    com, cw0 = com_rows(S, P, info, r["kp"][:B], r["kv"][:B], a.mode)
    fr = fric(S, B)
    if a.api == "torch":
        import torch
        from nablaengine import torch_ffi as ffi
        cv = lambda v: torch.as_tensor(np.ascontiguousarray(v, np.float32)).cuda()
    else:
        from nablaengine import jax_ffi as ffi
        cv = j32
    x = [cv(r[k][:B]) for k in ("qpos", "qvel", "warm", "ctrl")]
    o = ffi.forward(*x, cv(fr), cv(com), iterations=it, substeps=sub, tape=True)
    host = (lambda v: v.cpu().numpy()) if a.api == "torch" else np.asarray
    rng = np.random.default_rng(11)
    yq, yv = rng.standard_normal((B, m.nq)), rng.standard_normal((B, m.nv))
    out = dict(q1=host(o[0]), v1=host(o[1]), info=host(o[3]), yq=yq, yv=yv, cw0=cw0, mode=a.mode,
               rec_words=int(info["rec_words"]))
    for ck in a.clamp_kv:
        g = ffi.backward(o[-1], cv(fr), cv(com), cv(yq), cv(yv), substeps=sub, clamp_kv=ck, normal=a.normal,
                         **({"ctrl": x[3]} if ck == 2 else {}))
        g = [host(v) for v in g]
        for n, v in zip(("g_qpos", "g_qvel", "g_ctrl", "g_info"), g[:4]):
            out[f"{n}_kv{ck}"] = np.asarray(v)
        if len(g) > 4:
            out[f"g_params_kv{ck}"] = np.asarray(g[4])[:, :P.width(m.nv)]
    np.savez(a.dump, **out)
    print(json.dumps(dict(mode=a.mode, nworld=B, substeps=sub, flags=int((out["info"][:, 3] != 0).sum()),
                          com_words=int(info["com_words"]), rec_words=int(info["rec_words"]), dump=a.dump)))


def _rel(u, v):
    return np.linalg.norm(u - v, axis=1) / np.maximum(np.linalg.norm(v, axis=1), 1e-6)


def _st(x):
    x = np.asarray(x, np.float64)
    if x.size == 0:
        return None
    return dict(n=int(x.size), median=float(np.median(x)), p90=float(np.quantile(x, 0.9)), max=float(x.max()))


def cmd_fwd(a):
    r, x = np.load(a.ref), np.load(a.dump)
    B = len(x["v1"])
    v1, cv = x["v1"].astype(np.float64), r["c_qvel"][:B]
    sat = (r["sat_force"][:B] > 0) | (r["sat_joint"][:B] > 0)
    res = dict(nworld=B, saturated_worlds=int(sat.sum()), flags=int((x["info"][:, 3] != 0).sum()))
    e = _rel(v1, cv)
    res["engine_vs_C"] = dict(all=_st(e), saturated=_st(e[sat]),
                              qpos_abs_max=float(np.abs(x["q1"] - r["c_qpos"][:B]).max()))
    if "w_qvel" in r.files:
        ew, wc = _rel(v1, r["w_qvel"][:B]), _rel(r["w_qvel"][:B], cv)
        res["engine_vs_MJW"] = dict(all=_st(ew), saturated=_st(ew[sat]))
        res["MJW_vs_C"] = dict(all=_st(wc), saturated=_st(wc[sat]))
    _out(a, res)


def _out(a, res):
    print(json.dumps(res, indent=1))
    if getattr(a, "out", None):
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(res, indent=1))


def cmd_grad(a):
    import mujoco
    S = load(a)
    r, x = np.load(a.ref), np.load(a.dump)
    m = S["src"]
    sub = int(r["substeps"])
    rm = ref_model(m, a.iterations)
    d = mujoco.MjData(rm)
    B = min(a.nworld, len(x["v1"]))
    yq, yv = x["yq"], x["yv"]
    fq = free_quat(m)
    ck = a.clamp_kv
    gp = x[f"g_params_kv{ck}"]
    an = dict(qpos=x[f"g_qpos_kv{ck}"], qvel=x[f"g_qvel_kv{ck}"], ctrl=x[f"g_ctrl_kv{ck}"],
              actuator_kp=gp[:, :m.nu], actuator_kv=gp[:, m.nu:2 * m.nu])
    rng = np.random.default_rng(5)
    sat = (r["sat_force"] > 0) | (r["sat_joint"] > 0)
    res = dict(scene=a.scene, nworld=B, substeps=sub, clamp_kv=ck, saturated_worlds=int(sat[:B].sum()))
    rows = {k: [] for k in an}
    for i in range(B):
        base = dict(qpos=r["qpos"][i], qvel=r["qvel"][i], ctrl=r["ctrl"][i], actuator_kp=r["kp"][i],
                    actuator_kv=r["kv"][i])
        _, v0 = c_run(rm, d, base["qpos"], base["qvel"], r["warm"][i], base["ctrl"], base["actuator_kp"],
                      base["actuator_kv"], sub)
        fv = np.linalg.norm(x["v1"][i] - v0) / max(np.linalg.norm(v0), 1e-6)
        for k in an:
            u = rng.standard_normal(len(base[k]))
            if k == "qpos":
                u[fq] = 0.0
            u /= np.linalg.norm(u)
            eps = a.eps * (np.maximum(np.abs(base[k]), 1e-3) if k.startswith("actuator") else 1.0)
            run = {}
            for sgn in (1, -1):
                b2 = dict(base)
                b2[k] = base[k] + sgn * eps * u
                run[sgn] = c_run(rm, d, b2["qpos"], b2["qvel"], r["warm"][i], b2["ctrl"], b2["actuator_kp"],
                                 b2["actuator_kv"], sub, sig=True)
            valid = run[1][2] == run[-1][2]
            fd = (yq[i] @ (run[1][0] - run[-1][0]) + yv[i] @ (run[1][1] - run[-1][1])) / 2.0
            g = float(an[k][i] @ (eps * u))
            rows[k].append((abs(fd - g) / max(abs(fd), abs(g), 1e-12), valid, fv, bool(sat[i]), abs(fd)))
    for k, v in rows.items():
        e = np.array([t[0] for t in v])
        ok = np.array([t[1] and t[2] < a.agree for t in v])
        st = np.array([t[3] for t in v])
        res[k] = dict(valid_share=float(ok.mean()), all=_st(e[ok]), saturated=_st(e[ok & st]),
                      unsaturated=_st(e[ok & ~st]), fd_abs_median=float(np.median([t[4] for t in v])))
    _out(a, res)


def cmd_selffd(a):
    """The VJP against the engine's own float32 central differences (one engine build, the forward without tape)."""
    from nablaengine import jax_ffi
    S = load(a)
    r = np.load(a.ref)
    m = S["eng"]
    B = min(a.nworld, len(r["qpos"]))
    sub, it = int(r["substeps"]), int(r["iterations"])
    P, info = engine(S, "params")
    kp, kv = r["kp"][:B], r["kv"][:B]
    com, cw0 = com_rows(S, P, info, kp, kv, "params")
    fr = j32(fric(S, B))
    x = [j32(r[k][:B]) for k in ("qpos", "qvel", "warm", "ctrl")]
    o = jax_ffi.forward(*x, fr, j32(com), iterations=it, substeps=sub, tape=True)
    rng = np.random.default_rng(13)
    yq, yv = rng.standard_normal((B, m.nq)), rng.standard_normal((B, m.nv))
    res = dict(scene=a.scene, nworld=B, clamp_implicit=os.environ.get("DK_CLAMP_IMPLICIT", "0"))
    for ck in a.clamp_kv:
        g = jax_ffi.backward(o[-1], fr, j32(com), j32(yq), j32(yv), substeps=sub, clamp_kv=ck, normal=a.normal,
                             **({"ctrl": x[3]} if ck == 2 else {}))
        gp = np.asarray(g[4])
        for f, (off, w) in P.layout(m.nv).items():
            u = rng.standard_normal((B, w))
            u /= np.linalg.norm(u, axis=1, keepdims=True)
            base = com[:, cw0 + off:cw0 + off + w].astype(np.float64)
            du = a.eps * np.maximum(np.abs(base), 1e-3) * u
            L = []
            for sgn in (1, -1):
                c2 = com.copy()
                c2[:, cw0 + off:cw0 + off + w] = (base + sgn * du).astype(np.float32)
                du_eff = (c2[:, cw0 + off:cw0 + off + w].astype(np.float64) - base) * sgn
                q1, v1 = (np.asarray(t, np.float64) for t in jax_ffi.forward(*x, fr, j32(c2), iterations=it,
                                                                              substeps=sub)[:2])
                L.append(((yq * q1).sum(1) + (yv * v1).sum(1), du_eff))
            fd = (L[0][0] - L[1][0]) / 2.0
            an = (gp[:, off:off + w] * 0.5 * (L[0][1] + L[1][1])).sum(1)
            e = np.abs(fd - an) / np.maximum(np.maximum(np.abs(fd), np.abs(an)), 1e-9)
            ok = np.ones(B, bool)
            if a.filter:
                import mujoco
                rm = ref_model(S["src"], 100)
                d = mujoco.MjData(rm)
                for i in range(B):
                    g0 = dict(actuator_kp=r["kp"][i], actuator_kv=r["kv"][i])
                    sg = []
                    for sgn in (1, -1):
                        g1 = dict(g0)
                        g1[f] = g0[f] + sgn * L[0 if sgn > 0 else 1][1][i]
                        sg.append(c_run(rm, d, r["qpos"][i], r["qvel"][i], r["warm"][i], r["ctrl"][i],
                                        g1["actuator_kp"], g1["actuator_kv"], sub, sig=True)[2])
                    ok[i] = sg[0] == sg[1]
            res[f"{f}_kv{ck}"] = dict(rel=_st(e[ok]), valid_share=float(ok.mean()),
                                      fd_abs_median=float(np.median(np.abs(fd))))
    _out(a, res)


def cmd_compare(a):
    x, y = np.load(a.a), np.load(a.b)
    keys = [k for k in x.files if k in y.files and (k.startswith("g_") or k in ("q1", "v1", "info"))
            and (a.params or not k.startswith("g_params"))]
    same = {k: bool(np.array_equal(np.asarray(x[k]).view(np.uint32) if x[k].dtype == np.float32 else x[k],
                                   np.asarray(y[k]).view(np.uint32) if y[k].dtype == np.float32 else y[k]))
            for k in keys}
    diff = {k: float(np.abs(x[k].astype(np.float64) - y[k].astype(np.float64)).max()) for k in keys if not same[k]}
    res = dict(bitwise_equal=same, all=all(same.values()), max_abs_diff=diff)
    _out(a, res)
    sys.exit(0 if res["all"] else 1)


def cmd_refusals(a):
    """Each unsupported model or build raises ValueError (library_sources, CPU only); exit 1 if one does not."""
    import mujoco
    from nablaengine import engines, jax_ffi
    from nablaengine.params import PhysicsParams
    from nablaengine.motor import MotorCurve, MotorLimits
    from nablaengine.actuators import Bam
    P = lambda m: PhysicsParams(FIELDS, nu=m.nu)

    def arm(old=None, new=None, **opt):
        xml = ARM if old is None else ARM.replace(old, new)
        m = mujoco.MjModel.from_xml_string(xml)
        for k, v in opt.items():
            setattr(m.opt, k, v)
        return m
    j1 = '<position joint="j1" kp="30" kv="2" ctrlrange="-1.5 1.5" forcerange="-4 4"/>'
    cases = {
        "motor actuator": (arm(j1, '<motor joint="j1" ctrlrange="-1 1"/>'), {}),
        "velocity actuator": (arm(j1, '<velocity joint="j1" kv="2"/>'), {}),
        "general with a bias other than (0, -kp)": (arm(j1, '<general joint="j1" gainprm="30" biastype="affine" '
                                                         'biasprm="0 -20 -2"/>'), {}),
        "gear 2": (arm(j1, '<position joint="j1" kp="30" gear="2"/>'), {}),
        "elliptic cone": (arm(cone=int(mujoco.mjtCone.mjCONE_ELLIPTIC)), {}),
        "noslip": (arm(noslip_iterations=2), {}),
        "nu mismatch": (arm(), {"params": PhysicsParams(FIELDS, nu=2)}),
        "BAM servo model": (arm(), {"bam": Bam()}),
        "torque-speed limits": (arm(), {"motor": MotorLimits(curves=((r".*", MotorCurve.unitree(10.0, 10.0, 1.0,
                                                                                               20.0)),))}),
    }
    out, bad = {}, []
    for name, (m, kw) in cases.items():
        engines.prefer_forest(m)
        kw = dict(kw)
        pr = kw.pop("params", None) or P(m)
        try:
            jax_ffi.library_sources(m, [], params=pr, **kw)
            out[name] = "accepted"
            bad.append(name)
        except ValueError as e:
            out[name] = str(e)[:160]
    for name, fn in (("PhysicsParams without nu", lambda: PhysicsParams(FIELDS)),
                     ("nu without the fields", lambda: PhysicsParams(("dof_damping",), nu=3)),
                     ("pack below 0", lambda: PhysicsParams(FIELDS, nu=3).pack(9, actuator_kp=-np.ones(3),
                                                                             actuator_kv=np.ones(3)))):
        try:
            fn()
            out[name] = "accepted"
            bad.append(name)
        except ValueError as e:
            out[name] = str(e)[:160]
    g1 = mujoco.MjModel.from_binary_path(str(REPO / "fixtures" / "mjlab" / "g1_train.mjb"))
    fp = json.loads((REPO / "fixtures" / "mjlab" / "g1_meta.json").read_text())["foot_pairs"]
    engines.prefer_tree(g1)
    try:
        jax_ffi.library_sources(g1, fp, params=P(g1))
        out["tree engine"] = "accepted"
        bad.append("tree engine")
    except ValueError as e:
        out["tree engine"] = str(e)[:160]
    res = dict(refused_all=not bad, not_refused=bad, messages=out)
    _out(a, res)
    sys.exit(1 if bad else 0)


def cmd_time(a):
    import jax
    from nablaengine import jax_ffi
    S = load(a)
    r = np.load(a.ref)
    m = S["eng"]
    sub, it = int(r["substeps"]), int(r["iterations"]) if a.iterations is None else a.iterations
    if a.fields:
        from nablaengine.params import PhysicsParams
        P = PhysicsParams(tuple(a.fields), **({"nu": m.nu} if set(a.fields) & set(FIELDS) else {}))
        info = jax_ffi.init(model=m, foot_pairs=S["fp"], com_body=S["cb"], params=P)
    else:
        P, info = engine(S, "plain" if a.plain else "params")
    n0 = len(r["qpos"])
    idx = np.arange(a.nworld) % n0
    com, _ = com_rows(S, P, info, r["kp"][idx], r["kv"][idx], "defaults" if a.fields else "params")
    fr = j32(fric(S, a.nworld))
    x = [j32(r[k][idx]) for k in ("qpos", "qvel", "warm", "ctrl")]
    cj = j32(com)
    step = jax_ffi.make_step(iterations=it, substeps=sub, clamp_kv=1)
    fwd = jax.jit(lambda q, v, w, u: jax_ffi.forward(q, v, w, u, fr, cj, iterations=it, substeps=sub)[:2])

    def loss(q, v, u):
        q1, v1, _ = step(q, v, x[2], u, fr, cj)
        return (q1 ** 2).sum() + (v1 ** 2).sum()
    bwd = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))
    res = dict(scene=a.scene, nworld=a.nworld, plain=a.plain, fields=list(P.fields) if P else [], substeps=sub,
               iterations=it)
    for name, fn, args in (("fwd", fwd, (x[0], x[1], x[2], x[3])), ("fwd_bwd", bwd, (x[0], x[1], x[3]))):
        jax.block_until_ready(fn(*args))
        ts = []
        for _ in range(a.reps):
            t0 = time.perf_counter()
            jax.block_until_ready(fn(*args))
            ts.append(time.perf_counter() - t0)
        res[name + "_ms"] = float(np.median(ts) * 1e3)
    _out(a, res)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)

    def scene(p):
        p.add_argument("--scene", required=True)
        p.add_argument("--pyramidal", action="store_true", help="xml scenes: the pyramidal cone")
    p = sp.add_parser("ref")
    scene(p)
    p.add_argument("--out", required=True)
    p.add_argument("--nworld", type=int, default=128)
    p.add_argument("--substeps", type=int, default=None)
    p.add_argument("--iterations", type=int, default=50)
    p.add_argument("--steps", type=int, default=20, help="rollout control steps before the test state")
    p.add_argument("--ctrl-scale", type=float, default=1.0)
    p.add_argument("--kp-range", type=float, nargs=2, default=(0.75, 1.5))
    p.add_argument("--kv-range", type=float, nargs=2, default=(0.5, 2.0))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-mjw", action="store_true")
    p = sp.add_parser("run")
    scene(p)
    p.add_argument("--ref", required=True)
    p.add_argument("--dump", required=True)
    p.add_argument("--mode", choices=("params", "defaults", "plain"), default="params")
    p.add_argument("--nworld", type=int, default=1 << 30)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--clamp-kv", type=int, nargs="+", default=(0, 1, 2))
    p.add_argument("--normal", type=int, default=0)
    p.add_argument("--api", choices=("jax", "torch"), default="jax")
    p = sp.add_parser("fwd")
    p.add_argument("--ref", required=True)
    p.add_argument("--dump", required=True)
    p.add_argument("--out", default=None)
    p = sp.add_parser("grad")
    scene(p)
    p.add_argument("--ref", required=True)
    p.add_argument("--dump", required=True)
    p.add_argument("--nworld", type=int, default=32)
    p.add_argument("--iterations", type=int, default=100)
    p.add_argument("--eps", type=float, default=1e-6)
    p.add_argument("--clamp-kv", type=int, default=1)
    p.add_argument("--agree", type=float, default=1e-3, help="forward agreement with MuJoCo C (qvel, relative)")
    p.add_argument("--out", default=None)
    p = sp.add_parser("selffd")
    scene(p)
    p.add_argument("--ref", required=True)
    p.add_argument("--nworld", type=int, default=256)
    p.add_argument("--eps", type=float, default=1e-2)
    p.add_argument("--filter", action="store_true", help="only columns without a kink (MuJoCo C's signature)")
    p.add_argument("--clamp-kv", type=int, nargs="+", default=(1,))
    p.add_argument("--normal", type=int, default=0)
    p.add_argument("--out", default=None)
    p = sp.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    p.add_argument("--params", action="store_true", help="also g_params (two parameter builds, e.g. JAX and PyTorch)")
    p.add_argument("--out", default=None)
    p = sp.add_parser("refusals")
    p.add_argument("--out", default=None)
    p = sp.add_parser("time")
    scene(p)
    p.add_argument("--ref", required=True)
    p.add_argument("--nworld", type=int, default=4096)
    p.add_argument("--iterations", type=int, default=None)
    p.add_argument("--reps", type=int, default=30)
    p.add_argument("--plain", action="store_true")
    p.add_argument("--fields", nargs="*", default=None, help="time this field set (at the model's values) instead")
    p.add_argument("--out", default=None)
    a = ap.parse_args()
    {"ref": cmd_ref, "run": cmd_run, "fwd": cmd_fwd, "grad": cmd_grad, "selffd": cmd_selffd, "compare": cmd_compare,
     "time": cmd_time, "refusals": cmd_refusals}[a.cmd](a)


if __name__ == "__main__":
    main()
