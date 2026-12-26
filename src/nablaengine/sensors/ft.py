"""Force / torque sensors on fused bodies (nablaengine.envs.convert.to_engine): the cut wrench MuJoCo's force and
torque sensors read, computed on the host from the converted model's state."""
from dataclasses import dataclass, field

import mujoco
import numpy as np


@dataclass
class FTSensor:
    name: str
    kind: str
    site: str
    body: int
    cutoff: float
    parts: list = field(default_factory=list)
    bodies: list = field(default_factory=list)
    geoms: list = field(default_factory=list)


def specs(m0, m, sensors):
    """FTSensor of each (name, kind, site name, cutoff) in sensors: a force / torque sensor of source m0 on a site of a
    jointless body, in the converted model m (bodies and geoms by name; the same qpos layout and poses)."""
    d0, d = mujoco.MjData(m0), mujoco.MjData(m)
    d.qpos[:] = d0.qpos
    mujoco.mj_kinematics(m0, d0)
    mujoco.mj_kinematics(m, d)
    conv = lambda b: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, m0.body(b).name)
    out = []
    for name, kind, site, cutoff in sensors:
        c = int(m0.site_bodyid[mujoco.mj_name2id(m0, mujoco.mjtObj.mjOBJ_SITE, site)])
        k = c
        while k > 0 and conv(k) < 0:
            k = int(m0.body_parentid[k])
        b = conv(k)
        sub = [s for s in range(m0.nbody) if s == c or _below(m0, s, c)]
        R, x = d.xmat[b].reshape(3, 3), d.xpos[b]
        parts, bodies = [], []
        for s in sub:
            cs = conv(s)
            if cs >= 0:
                if not any(_below(m0, s, t) for t in sub if t != s and conv(t) >= 0):
                    bodies.append(cs)
                continue
            if m0.body_mass[s] <= 0 or not all(conv(t) < 0 for t in _chain(m0, s, c)):
                continue
            Ri = d0.ximat[s].reshape(3, 3)
            Iw = Ri @ np.diag(m0.body_inertia[s]) @ Ri.T
            parts.append((float(m0.body_mass[s]), R.T @ (d0.xipos[s] - x), R.T @ Iw @ R))
        gnames = {m0.geom(g).name for g in range(m0.ngeom) if int(m0.geom_bodyid[g]) in set(sub)}
        geoms = [g for g in range(m.ngeom) if m.geom(g).name in gnames]
        out.append(FTSensor(name, kind, site, b, float(cutoff), parts, bodies, geoms))
    return out


def _below(m, s, c):
    while s > 0:
        s = int(m.body_parentid[s])
        if s == c:
            return True
    return False


def _chain(m, s, c):
    out = []
    while s != c and s > 0:
        out.append(s)
        s = int(m.body_parentid[s])
    return out


def contacts_from_table(m, table, foot_pairs=()):
    """[(geom1, geom2, pos (3,), force on geom2 (3,), world)] of one world's decoded contact table (jax_ffi.contact_table
    / contact_forces.decode with 12-word contacts: pair, pos, force; rows with pair < 0 skipped), geoms by the engine's
    pair order (contact_forces.pair_geoms)."""
    from nablaengine.g1_engine import contact_forces as _cf
    pg = _cf.pair_geoms(m, foot_pairs)
    out = []
    for p, pos, f in zip(np.asarray(table["pair"]).ravel(), np.asarray(table["pos"]).reshape(-1, 3),
                         np.asarray(table["force"]).reshape(-1, 3)):
        p = int(round(float(p)))
        if p < 0 or p >= len(pg):
            continue
        out.append((int(pg[p][0]), int(pg[p][1]), np.asarray(pos, np.float64), np.asarray(f, np.float64)))
    return out


def contacts_from_mujoco(m, d):
    """The contacts of a MuJoCo C data d in contacts_from_table's form plus the contact torque on geom 2 (world; condim
    4 / 6), after mj_forward."""
    out, f6 = [], np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if c.efc_address < 0:
            continue
        mujoco.mj_contactForce(m, d, i, f6)
        fr = c.frame.reshape(3, 3).T
        fw, tw = fr @ f6[:3], fr @ f6[3:]
        out.append((int(c.geom[0]), int(c.geom[1]), c.pos.copy(), fw, tw))
    return out


def values(m, sensors, qpos, qvel, qacc, contacts=()):
    """{sensor name: (3,) float64} of the FTSensors at one state of the converted model m (qacc: the forward
    dynamics' acceleration; contacts: contacts_from_table / contacts_from_mujoco, a 5th entry the contact torque)."""
    d = mujoco.MjData(m)
    d.qpos[:], d.qvel[:], d.qacc[:] = qpos, qvel, qacc
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    mujoco.mj_comVel(m, d)
    mujoco.mj_rnePostConstraint(m, d)
    out = {}
    for s in sensors:
        b = s.body
        p0 = d.subtree_com[int(m.body_rootid[b])]
        R, x = d.xmat[b].reshape(3, 3), d.xpos[b]
        w, v = d.cvel[b, :3], d.cvel[b, 3:]
        al, a = d.cacc[b, :3], d.cacc[b, 3:]
        f, t = np.zeros(3), np.zeros(3)
        for mass, com, inert in s.parts:
            c = x + R @ com
            r = c - p0
            ac = a + np.cross(al, r) + np.cross(w, v + np.cross(w, r))
            Iw = R @ inert @ R.T
            fi = mass * ac
            f += fi
            t += np.cross(r, fi) + Iw @ al + np.cross(w, Iw @ w)
        for k in s.bodies:
            t += d.cfrc_int[k, :3]
            f += d.cfrc_int[k, 3:]
        gs = set(s.geoms)
        for con in contacts:
            g1, g2, pos, fc = con[:4]
            sg = (1.0 if g2 in gs else 0.0) - (1.0 if g1 in gs else 0.0)
            if sg:
                f -= sg * fc
                t -= sg * np.cross(pos - p0, fc)
                if len(con) > 4:
                    t -= sg * con[4]
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s.site)
        Rs, xs = d.site_xmat[sid].reshape(3, 3), d.site_xpos[sid]
        val = Rs.T @ f if s.kind == "force" else Rs.T @ (t - np.cross(xs - p0, f))
        if s.cutoff > 0:
            val = np.clip(val, -s.cutoff, s.cutoff)
        out[s.name] = val
    return out
