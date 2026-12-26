"""BAM, Rhoban's servo model (Better Actuator Models, model M6), for the XL330 servo: the engine-independent part."""

import copy
import dataclasses
import warnings
import json
import math
from pathlib import Path

import numpy as np

PARAMS_DIR = Path(__file__).resolve().parent / "bam_params"
M6_KEYS = ("kt", "R", "armature", "friction_base", "friction_stribeck", "load_friction_motor",
           "load_friction_external", "load_friction_motor_stribeck", "load_friction_external_stribeck",
           "load_friction_motor_quad", "load_friction_external_quad", "dtheta_stribeck", "alpha", "friction_viscous")
ERROR_GAIN = {"xl330": (4096 / (2 * math.pi)) / (256 * 885)}
ERROR_GAIN["xl330m288t-MG"] = ERROR_GAIN["xl330"]
FIRMWARE_MAX_CURRENT = {"xl330": 1.75}
LIMIT_FORM = {"xl330": "phase", "xl330m288t-MG": "supply"}
LIMIT_KIND = {None: 0, "phase": 1, "supply": 2}
MODEL_TEXT = "bam_joints"
FRICTION_SOLREF = (0.01, 1.0)
FRICTION_SOLIMP = (0.99, 0.9999, 0.001, 0.5, 2.0)


def load_params(params="xl330/m6"):
    """The M6 parameter dict of a BAM parameter set: "xl330/m6", "xl330m288t-MG/m6" (bundled) or a path to a BAM json
    (an XL330 M6 set: "actuator" "xl330" or "xl330m288t-MG", "model": "m6"). ValueError for another servo or model."""
    p = Path(params)
    path = PARAMS_DIR / f"{params}.json" if not p.suffix and (PARAMS_DIR / f"{params}.json").exists() else p
    if not path.exists():
        raise ValueError(f"BAM parameters {params!r}: not a bundled set ('xl330/m6', 'xl330m288t-MG/m6') or an "
                         "existing json file")
    d = json.loads(path.read_text())
    if d.get("model") != "m6" or d.get("actuator") not in LIMIT_FORM:
        raise ValueError(f"BAM parameters {params!r}: an XL330 M6 set is supported (actuator {sorted(LIMIT_FORM)}, "
                         f"model 'm6'), not actuator {d.get('actuator')!r} model {d.get('model')!r}")
    miss = [k for k in M6_KEYS if k not in d]
    if miss:
        raise ValueError(f"BAM parameters {params!r}: missing {miss}")
    out = {k: float(d[k]) for k in M6_KEYS}
    out["actuator"] = d["actuator"]
    if "current_limit" in d:
        out["current_limit"] = float(d["current_limit"])
    return out


def _current(mc, p, what):
    if mc is None:
        return None
    if mc == "firmware":
        return p["current_limit"] if "current_limit" in p else FIRMWARE_MAX_CURRENT[p["actuator"]]
    mc = float(mc)
    if not (mc > 0 and math.isfinite(mc)):
        raise ValueError(f"{what}: a positive current in A, 'firmware' or None, not {mc!r}")
    return mc


def max_current(bam, p=None):
    """The firmware current limit of bam's default servo (a nablaengine.actuators.Bam: params, max_current) in A, None
    when switched off."""
    return _current(bam.max_current, p or load_params(bam.params), f"Bam(max_current={bam.max_current!r})")


def _servo(p, imax, bam):
    vn = float(bam.vin_nom)
    kd = p["kt"] ** 2 / p["R"]
    form = None if imax is None else LIMIT_FORM[p["actuator"]]
    ilim = None if imax is None else (p["kt"] * imax if form == "phase" else kd * vn * imax)
    out = dict(kp=p["kt"] * vn * ERROR_GAIN[p["actuator"]] * float(bam.kp_fw) / p["R"], frclim=p["kt"] * vn / p["R"],
               damping=kd + p["friction_viscous"], kd=kd, armature=p["armature"], frictionloss=p["friction_base"],
               ilim=ilim, vin_nom=vn, vin_min=float(bam.vin_min))
    if form == "supply":
        out["limit"] = form
    return out


def servo(bam, p=None):
    """The engine model's servo values of bam's default servo (params, max_current) at its nominal voltage: kp, frclim
    (the force limit at duty 1), damping (KD + friction_viscous), kd (KD = kt^2 / R), armature, frictionloss
    (friction_base), ilim (the current limit's torque: kt I_max for the phase-current window; None when off),
    vin_nom, vin_min; limit "supply" for a servo with the supply-current window. Per joint: servos()."""
    p = p or load_params(bam.params)
    return _servo(p, max_current(bam, p), bam)


def _form(sv):
    return None if sv["ilim"] is None else sv.get("limit", "phase")


def _assignment(m):
    import mujoco
    tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXT, MODEL_TEXT) if m.ntext else -1
    if tid < 0:
        return None
    adr, n = int(m.text_adr[tid]), int(m.text_size[tid])
    raw = bytes(m.text_data[adr:adr + n]).split(b"\0", 1)[0].decode()
    try:
        return [tuple(e) for e in json.loads(raw)]
    except (ValueError, TypeError) as e:
        raise ValueError(f"BAM: the model's {MODEL_TEXT} text is not a json list of [regex, params, max_current]: "
                         f"{e}") from None


def model_text(entries):
    """The MODEL_TEXT json of per-joint entries (Bam.joints' forms: (regex, params, max_current), ... or a dict)."""
    from nablaengine.actuators import Bam
    return json.dumps([list(e) for e in Bam(joints=entries).joints], separators=(",", ":"))


def bind(bam, m):
    """bam (a nablaengine.actuators.Bam) bound to the MjModel m's actuated joints: Bam.joints (for "model": the
    model's assignment, MODEL_TEXT) resolved per actuator, in actuator order (= dof order, one servo per hinge), into
    bam.dofs. The same Bam object when every joint gets bam's own servo (params, max_current) and that servo has no
    supply-current window: the uniform build, byte-identical to one before per-joint servos. A bound Bam is returned
    as it is."""
    import re
    import mujoco
    if bam.dofs is not None:
        return bam
    entries = _assignment(m) if bam.joints == "model" else bam.joints
    if entries:
        from nablaengine.actuators import Bam
        entries = Bam(joints=entries).joints
    dofs = []
    for a in range(m.nu):
        if m.actuator_trntype[a] != mujoco.mjtTrn.mjTRN_JOINT:
            raise ValueError("BAM: every actuator must drive a joint (joint transmission)")
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a, 0])) or ""
        dofs.append(next(((pp, c) for r, pp, c in entries or () if re.fullmatch(r, name)),
                         (bam.params, bam.max_current)))
    for pp, c in set(dofs):
        _current(c, load_params(pp), f"BAM servo {pp!r} max_current")
    own = (bam.params, bam.max_current)
    if all(d == own for d in dofs) and _form(servo(bam)) != "supply":
        return bam
    return dataclasses.replace(bam, dofs=tuple(dofs))


def per_joint(bam):
    """True for a bound Bam with per-joint servos (the per-dof device constants), False for the uniform form."""
    return bam.dofs is not None


def servos(bam, nu):
    """The servo values (servo()'s keys) of the nu actuated joints of bam (bound: bind) as float64 arrays (nu,), ilim
    0 where off; limit: the windows' forms ("phase", "supply", None) as a list; kind: LIMIT_KIND's int per joint;
    params: the joints' M6 parameter dicts; vin_nom, vin_min scalars."""
    dofs = bam.dofs if bam.dofs is not None else ((bam.params, bam.max_current),) * int(nu)
    if len(dofs) != int(nu):
        raise ValueError(f"BAM: bound to {len(dofs)} servos, the model has {nu} actuators")
    cache, ps, svs = {}, [], []
    for pp, c in dofs:
        if (pp, c) not in cache:
            p = load_params(pp)
            cache[(pp, c)] = (p, _servo(p, _current(c, p, f"BAM servo {pp!r} max_current"), bam))
        ps.append(cache[(pp, c)][0])
        svs.append(cache[(pp, c)][1])
    out = {k: np.array([sv[k] for sv in svs], float) for k in ("kp", "frclim", "damping", "kd", "armature",
                                                                "frictionloss")}
    out["ilim"] = np.array([sv["ilim"] or 0.0 for sv in svs], float)
    out["limit"] = [_form(sv) for sv in svs]
    out["kind"] = np.array([LIMIT_KIND[f] for f in out["limit"]], int)
    out["params"] = ps
    out["vin_nom"], out["vin_min"] = float(bam.vin_nom), float(bam.vin_min)
    return out


def m6_arrays(ps):
    """The M6 parameter dicts ps (one per joint) as one dict of float64 arrays (budget's p, per joint)."""
    return {k: np.array([p[k] for p in ps], float) for k in M6_KEYS}


def act_words(nv):
    """Floats of a world's BAM state row: tau (nv), ext (nv), vin0, drop."""
    return 2 * int(nv) + 2


def layout(nv):
    """{name: (offset, width)} of a world's BAM state row."""
    nv = int(nv)
    return {"tau": (0, nv), "ext": (nv, nv), "vin0": (2 * nv, 1), "drop": (2 * nv + 1, 1)}


def initial_state(nv, batch, vin0=7.4, drop=0.0, tau=None, ext=None):
    """A (batch, act_words(nv)) float32 NumPy array of BAM state rows: zero torques (or tau / ext, (batch, nv) or
    (nv,)), the supply voltage vin0 (V) and the drop gain drop (V per N m of summed |tau|), scalars or (batch,)."""
    nv, B = int(nv), int(batch)
    a = np.zeros((B, act_words(nv)), np.float32)
    if tau is not None:
        a[:, :nv] = tau
    if ext is not None:
        a[:, nv:2 * nv] = ext
    a[:, 2 * nv] = vin0
    a[:, 2 * nv + 1] = drop
    return a


def _servo_ids(m):
    import mujoco
    act = np.arange(m.nu)
    if m.nu and (m.actuator_trntype != mujoco.mjtTrn.mjTRN_JOINT).any():
        raise ValueError("BAM: every actuator must drive a joint (joint transmission)")
    jnt = m.actuator_trnid[:, 0].copy()
    return act, jnt, m.jnt_dofadr[jnt].copy(), m.jnt_qposadr[jnt].copy()


def _servo_layout(m):
    import mujoco
    if m.njnt < 1 or m.jnt_type[0] != mujoco.mjtJoint.mjJNT_FREE or m.nu > m.nv - 6:
        return f"a free root and one servo per hinge (nu = {m.nu}, nv - 6 = {m.nv - 6})"
    _, jnt, dof, _ = _servo_ids(m)
    s1 = 6 + m.nu
    if not (dof == np.arange(6, s1)).all() or (m.jnt_type[jnt] != mujoco.mjtJoint.mjJNT_HINGE).any():
        return "the actuators must drive the hinges right after the free root, in dof order"
    rest = np.unique(m.dof_jntid[s1:])
    if (m.jnt_type[rest] != mujoco.mjtJoint.mjJNT_FREE).any():
        return (f"dofs {s1} .. {m.nv - 1} after the servos: only free joints (extra free bodies) may follow the servo "
                "hinges")
    return None


def check_model(m, bam):
    """Raise ValueError unless the MjModel m fits BAM's engine form (prepare's output): one position servo per hinge
    after a free root (in dof order) without kv, the servo values of bam (kp, the joints' force limit, damping,
    armature), a positive frictionloss on every servo dof, the friction rows' impedance, no joint stiffness, the
    pyramidal cone, no condim-4 pairs."""
    import mujoco
    bad = []
    lay = _servo_layout(m)
    if lay:
        bad.append(lay)
    else:
        _, jnt, dof, _ = _servo_ids(m)
        s1 = 6 + m.nu
        if True:
            sv = servos(bind(bam, m), m.nu)
            close = lambda a, b: np.allclose(a, b, rtol=1e-6, atol=0)
            g = lambda k: f"{sv[k][0]:.6g}" if np.ptp(sv[k]) == 0 else "per joint"
            if not close(m.actuator_gainprm[:, 0], sv["kp"]) or not close(-m.actuator_biasprm[:, 1], sv["kp"]):
                bad.append(f"actuator kp is not BAM's {g('kp')} (gainprm[0] = -biasprm[1])")
            if (m.actuator_biasprm[:, 2] != 0).any():
                bad.append("actuator kv != 0: the back-EMF belongs to dof_damping")
            if (m.actuator_forcelimited != 0).any():
                bad.append("actuator forcerange: BAM's limit is the joints' jnt_actfrcrange")
            if not (m.jnt_actfrclimited[jnt] != 0).all() or not close(m.jnt_actfrcrange[jnt, 1], sv["frclim"]) \
                    or not close(-m.jnt_actfrcrange[jnt, 0], sv["frclim"]):
                bad.append(f"jnt_actfrcrange is not +-{g('frclim')} (kt vin_nom / R)")
            if not close(m.dof_damping[6:s1], sv["damping"]):
                bad.append(f"dof_damping[6:6 + nu] is not KD + friction_viscous = {g('damping')}")
            if not close(m.dof_armature[6:s1], sv["armature"]):
                bad.append(f"dof_armature[6:6 + nu] is not the servo's {g('armature')}")
            if not (m.dof_frictionloss[6:s1] > 0).all():
                bad.append("dof_frictionloss[6:6 + nu] has zeros: every servo dof needs its friction row")
            if (m.dof_frictionloss[s1:] != 0).any():
                bad.append("frictionloss on the extra free bodies' dofs (after the servos): not with BAM")
    if (m.jnt_stiffness != 0).any():
        bad.append("joint stiffness")
    if m.nv and (not np.allclose(m.dof_solref, FRICTION_SOLREF) or not np.allclose(m.dof_solimp, FRICTION_SOLIMP)):
        bad.append(f"the friction rows' impedance (dof_solref {FRICTION_SOLREF}, dof_solimp {FRICTION_SOLIMP})")
    if m.opt.cone != mujoco.mjtCone.mjCONE_PYRAMIDAL:
        bad.append("the elliptic friction cone (not with BAM yet)")
    if m.npair and (m.pair_dim > 3).any():
        bad.append("condim-4 contact pairs (not with BAM yet)")
    if bad:
        raise ValueError("BAM: the model does not fit the servo model's engine form (actuators.bam.prepare makes one "
                         "that does): " + "; ".join(bad))


def prepare(m, bam):
    """A copy of the MjModel m with every actuator made an XL330 under bam (a nablaengine.actuators.Bam) in the
    engine's form (the module docstring): position servos kp without kv or actuator force limit, the joints' force
    limit +-frclim, BAM's damping, armature, frictionloss and friction-row impedance; mj_setConst then recomputes the
    derived constants (the inverse weights). Per-joint servos (bind) get their own values per joint. Idempotent.
    ValueError for a model whose actuators are not one per hinge after a free root (unactuated free bodies may follow
    the servo hinges: _servo_layout)."""
    import mujoco
    m = copy.deepcopy(m)
    lay = _servo_layout(m)
    if lay:
        raise ValueError("BAM: " + lay)
    act, jnt, dof, _ = _servo_ids(m)
    sv = servos(bind(bam, m), m.nu)
    g, bp = m.actuator_gainprm[act, 0], m.actuator_biasprm[act]
    other = (m.actuator_biastype[act] != mujoco.mjtBias.mjBIAS_AFFINE) | (bp[:, 1] != -g) | (g <= 0)
    if other.any():
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, int(a)) or str(int(a)) for a in act[other]]
        warnings.warn(f"BAM replaces {len(names)} actuator(s) that are not position servos (e.g. velocity servos or "
                      f"motors) with XL330 position servos: {', '.join(names[:8])}" + (" ..." if len(names) > 8 else ""),
                      RuntimeWarning, stacklevel=2)
    m.actuator_gaintype[act] = mujoco.mjtGain.mjGAIN_FIXED
    m.actuator_biastype[act] = mujoco.mjtBias.mjBIAS_AFFINE
    m.actuator_gainprm[act] = 0.0
    m.actuator_biasprm[act] = 0.0
    m.actuator_gainprm[act, 0] = sv["kp"]
    m.actuator_biasprm[act, 1] = -sv["kp"]
    m.actuator_dyntype[act] = mujoco.mjtDyn.mjDYN_NONE
    m.actuator_gear[act] = 0.0
    m.actuator_gear[act, 0] = 1.0
    m.actuator_forcelimited[act] = 0
    m.jnt_actfrclimited[jnt] = 1
    m.jnt_actfrcrange[jnt, 0], m.jnt_actfrcrange[jnt, 1] = -sv["frclim"], sv["frclim"]
    m.dof_damping[dof] = sv["damping"]
    m.dof_armature[dof] = sv["armature"]
    m.dof_frictionloss[dof] = sv["frictionloss"]
    m.dof_solref[:] = FRICTION_SOLREF
    m.dof_solimp[:] = FRICTION_SOLIMP
    mujoco.mj_setConst(m, mujoco.MjData(m))
    return m



def budget(tm, te, v, p):
    """The M6 friction budget from the previous solve's motor torque tm, external torque te and the velocity v
    (bam.mjlab.BamActuator._compute_friction_budget)."""
    sb = np.exp(-np.abs(v / p["dtheta_stribeck"]) ** p["alpha"])
    am, ae = np.abs(tm), np.abs(te)
    return (p["friction_base"] + sb * p["friction_stribeck"]
            + np.abs(te * p["load_friction_external"] - tm * p["load_friction_motor"])
            + sb * np.abs(te * p["load_friction_external_stribeck"] - tm * p["load_friction_motor_stribeck"])
            + sb * np.where(am > ae, p["load_friction_external_quad"] * ae ** 2, p["load_friction_motor_quad"] * am ** 2))


def current_window(sc, v, kd, ilim, kind):
    """(a, b): the current limit's force window per joint (kind: LIMIT_KIND's; 0: none, (-inf, inf)): phase KD v +-
    ilim (ilim = kt I_max); supply 0.5 KD v +- sqrt((0.5 KD v)^2 + sc ilim) (ilim = KD vin_nom I_max: the duty window
    (kt v +- sqrt((kt v)^2 + 4 vin R I_max)) / (2 vin) of bam's XL330SupplyCurrentLimitedActuator times kt vin / R)."""
    v, kd, ilim, kind = (np.broadcast_to(np.asarray(x, float), np.shape(v)) for x in (v, kd, ilim, kind))
    bk = kd * v
    c, r = 0.5 * bk, np.sqrt((0.5 * bk) ** 2 + sc * np.where(kind == 2, ilim, 0.0))
    a = np.where(kind == 1, bk - ilim, np.where(kind == 2, c - r, -np.inf))
    b = np.where(kind == 1, bk + ilim, np.where(kind == 2, c + r, np.inf))
    return a, b


def force_window(sc, v, sv):
    """(lo, hi) of the servo force after the current limit and the PWM limit, as one window (clamp(clamp(x, a, b),
    c, d) = clamp(x, lo, hi)): the current window (current_window; sv: servo() or servos()), then the voltage window
    +-sc frclim (applied last)."""
    c = sc * np.asarray(sv["frclim"], float)
    if "kind" in sv:
        kind = sv["kind"]
    else:
        kind = LIMIT_KIND[_form(sv)]
    if not np.any(kind):
        return -c * np.ones_like(v), c * np.ones_like(v)
    a, b = current_window(sc, v, sv["kd"], sv["ilim"] if sv["ilim"] is not None else 0.0, kind)
    lo, hi = np.maximum(a, -c), np.minimum(b, c)
    lo = np.where(a > c, c, np.where(b < -c, -c, lo))
    hi = np.where(a > c, c, np.where(b < -c, -c, hi))
    return lo, hi


class Reference:
    """The engine-form BAM servo model on MuJoCo C in float64, one world: the prepared model (prepare), every substep
    the voltage scale on kp, the current and voltage windows in jnt_actfrcrange, the friction budget in
    dof_frictionloss (from the previous solve's tau, ext), then mj_step; tau, ext from the solve. step(qpos, qvel,
    warm, ctrl, act, substeps) runs one control step from a state and returns (qpos', qvel', warm', act').
    set_params(values, com_body) sets one world's per-world parameters (nablaengine.params: torso_mass, torso_inertia,
    dof_armature, bam_friction) on the prepared model, as the engine applies them (no mj_setConst)."""

    def __init__(self, m, bam):
        import mujoco
        bam = bind(bam, m)
        self.m = prepare(m, bam)
        check_model(self.m, bam)
        self.d = mujoco.MjData(self.m)
        self.sv = servos(bam, self.m.nu)
        self.p = m6_arrays(self.sv["params"])
        self.act, self.jnt, self.dof, self.qadr = _servo_ids(self.m)
        self.kp = self.m.actuator_gainprm[self.act, 0].copy()
        self.base = {k: getattr(self.m, k).copy() for k in ("dof_armature", "body_mass", "body_inertia")}
        self.fscale = np.ones(self.m.nv)

    def set_params(self, values=None, com_body=None):
        """One world's per-world parameters ({field: values}; None or {}: the prepared model's): torso_mass and
        torso_inertia on com_body (its body_mass, body_inertia), dof_armature, bam_friction (a factor on the budget);
        the derived constants (invweight0) stay the prepared model's, as in the engine."""
        import mujoco
        values = values or {}
        bad = [k for k in values if k not in ("torso_mass", "torso_inertia", "dof_armature", "bam_friction")]
        if bad:
            raise ValueError(f"bam.Reference.set_params: {bad} not supported")
        for k, v in self.base.items():
            getattr(self.m, k)[:] = v
        self.fscale = np.ones(self.m.nv)
        if "torso_mass" in values or "torso_inertia" in values:
            b = mujoco.mj_name2id(self.m, mujoco.mjtObj.mjOBJ_BODY, com_body) if com_body else -1
            if b < 1:
                raise ValueError(f"bam.Reference.set_params: com_body {com_body!r}")
            if "torso_mass" in values:
                self.m.body_mass[b] = float(np.asarray(values["torso_mass"]).reshape(-1)[0])
            if "torso_inertia" in values:
                self.m.body_inertia[b] = np.asarray(values["torso_inertia"], np.float64).reshape(3)
        if "dof_armature" in values:
            self.m.dof_armature[:] = np.asarray(values["dof_armature"], np.float64).reshape(-1)
        if "bam_friction" in values:
            self.fscale = np.asarray(values["bam_friction"], np.float64).reshape(-1).copy()

    def substep(self, ctrl, tau, ext, vin0, drop):
        import mujoco
        m, d, sv = self.m, self.d, self.sv
        v = d.qvel[self.dof].copy()
        sc = max(vin0 - drop * np.abs(tau).sum(), sv["vin_min"]) / sv["vin_nom"]
        m.actuator_gainprm[self.act, 0] = self.kp * sc
        m.actuator_biasprm[self.act, 1] = -self.kp * sc
        lo, hi = force_window(sc, v, sv)
        m.jnt_actfrcrange[self.jnt, 0], m.jnt_actfrcrange[self.jnt, 1] = lo, hi
        m.dof_frictionloss[self.dof] = budget(tau, ext, v, self.p) * self.fscale[self.dof]
        d.ctrl[:] = ctrl
        mujoco.mj_step(m, d)
        fr = np.zeros(m.nv)
        for i in range(d.nefc):
            if d.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF:
                fr[d.efc_id[i]] += d.efc_force[i]
        ext = (-d.qfrc_bias + d.qfrc_constraint - fr)[self.dof]
        tau = d.qfrc_actuator[self.dof] - sv["kd"] * v
        return tau, ext

    def step(self, qpos, qvel, warm, ctrl, act, substeps):
        """One control step of `substeps` substeps from (qpos, qvel, warm (qacc_warmstart), ctrl, act (a state row,
        act_words(nv))): (qpos', qvel', warm', act') in float64."""
        import mujoco
        m, d, nv = self.m, self.d, self.m.nv
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.qacc_warmstart[:] = qpos, qvel, warm
        act = np.asarray(act, np.float64)
        s1 = 6 + m.nu
        tau, ext = act[6:s1].copy(), act[nv + 6:nv + s1].copy()
        vin0, drop = float(act[2 * nv]), float(act[2 * nv + 1])
        for _ in range(int(substeps)):
            tau, ext = self.substep(ctrl, tau, ext, vin0, drop)
        out = np.zeros(act_words(nv))
        out[6:s1], out[nv + 6:nv + s1], out[2 * nv], out[2 * nv + 1] = tau, ext, vin0, drop
        return d.qpos.copy(), d.qvel.copy(), d.qacc_warmstart.copy(), out



def _f(x):
    return repr(float(np.float32(x))) + "f"


PER_JOINT = (("c_bam_kd", "kd", "BAM_KD"), ("c_bam_ilim", "ilim", "BAM_ILIM"),
             ("c_bam_fbase", "friction_base", "BAM_F_BASE"), ("c_bam_fstrib", "friction_stribeck", "BAM_F_STRIB"),
             ("c_bam_lfmot", "load_friction_motor", "BAM_LF_MOT"), ("c_bam_lfext", "load_friction_external", "BAM_LF_EXT"),
             ("c_bam_lfsmot", "load_friction_motor_stribeck", "BAM_LFS_MOT"),
             ("c_bam_lfsext", "load_friction_external_stribeck", "BAM_LFS_EXT"),
             ("c_bam_qmot", "load_friction_motor_quad", "BAM_Q_MOT"), ("c_bam_qext", "load_friction_external_quad", "BAM_Q_EXT"),
             ("c_bam_rdtheta", "rdtheta", "BAM_RDTHETA"), ("c_bam_alpha", "alpha", "BAM_ALPHA"))


def per_joint_values(bam, nv, nu=None):
    """The per-joint device constants of a bound per-joint Bam on a model with nv dofs and nu servos (default nv - 6):
    {array name: float32 values (nv,)} of PER_JOINT (0 on the root's dofs 0..5 and on extra free bodies' dofs after
    the servos) and "c_bam_lim": the limit kinds (int, LIMIT_KIND)."""
    nv = int(nv)
    nu = nv - 6 if nu is None else int(nu)
    sv = servos(bam, nu)
    m6 = m6_arrays(sv["params"])
    src = dict(m6, kd=sv["kd"], ilim=sv["ilim"], rdtheta=1.0 / m6["dtheta_stribeck"])
    out = {}
    for name, k, _ in PER_JOINT:
        a = np.zeros(nv, np.float32)
        a[6:6 + nu] = src[k]
        out[name] = a
    lim = np.zeros(nv, np.int64)
    lim[6:6 + nu] = sv["kind"]
    out["c_bam_lim"] = lim
    return out


def _per_joint_header(bam, nv, nu=None):
    vals = per_joint_values(bam, nv, nu)
    sv = servos(bam, int(nv) - 6 if nu is None else int(nu))
    arr = lambda a: ", ".join(_f(x) for x in a)
    lines = [f"__device__ const float {name}[NV] = {{{arr(vals[name])}}};  // {macro} per dof" for name, _, macro in PER_JOINT]
    lines.append(f"__device__ const int c_bam_lim[NV] = {{{', '.join(str(int(x)) for x in vals['c_bam_lim'])}}};  "
                 "// the current limit per dof: 0 none, 1 phase-current window, 2 supply-current window")
    macros = "\n".join(f"#define {macro} ({name}[i])" for name, _, macro in PER_JOINT)
    any_lim = int(bool(vals["c_bam_lim"].any()))
    return f"""#define DK_BAM 1  // the BAM servo model in the kernels (nablaengine.actuators.bam)
#define BAM_PER_JOINT 1  // per-joint servos: the constants below are per-dof arrays, indexed by the dof i in scope
#define BAM_STRIDE (2 * NV + 2)  // a world's BAM state row: tau[NV], ext[NV], vin0, drop
#define BAM_VIN_NOM {_f(sv["vin_nom"])}
#define BAM_VIN_MIN {_f(sv["vin_min"])}
#define BAM_CURRENT_LIMIT {any_lim}  // a current limit on some joint (c_bam_lim: its form; BAM_ILIM its constant)
""" + "\n".join(lines) + "\n" + macros + """
#define BAM_SCALE(x) (bsc * (x))
#define BAM_FLOSS(s, i) (s).bfl[i]
// the M6 friction budget of servo dof i from the previous solve's motor torque tm and external torque te and the
// dof's velocity v (bam.mjlab.BamActuator._compute_friction_budget); bam_budget(tm, te, v) takes the dof i in scope
__device__ __forceinline__ float bam_budget_j(int i, float tm, float te, float v) {
  const float sb = expf(-powf(fabsf(v) * BAM_RDTHETA, BAM_ALPHA));
  const float am = fabsf(tm), ae = fabsf(te);
  return BAM_F_BASE + sb * BAM_F_STRIB + fabsf(te * BAM_LF_EXT - tm * BAM_LF_MOT)
         + sb * fabsf(te * BAM_LFS_EXT - tm * BAM_LFS_MOT) + sb * (am > ae ? BAM_Q_EXT * ae * ae : BAM_Q_MOT * am * am);
}
#define bam_budget(tm, te, v) bam_budget_j(i, tm, te, v)
"""


def device_header(bam, nv=None, nu=None):
    """The #defines and the friction budget's device functions of a BAM build (the M6 constants of bam's parameter
    set, its nominal and minimum voltage, the current limit). A bound per-joint Bam (bind; nv: the model's dofs):
    per-dof constant arrays c_bam_*[NV] and macros that index them with the dof i in scope (BAM_PER_JOINT); the
    uniform Bam: scalar #defines, the text before per-joint servos."""
    if bam.dofs is not None:
        if nv is None:
            raise ValueError("bam.device_header: a per-joint Bam needs the model's nv")
        return _per_joint_header(bam, nv, nu)
    p, sv = load_params(bam.params), servo(bam)
    ilim = sv["ilim"]
    return f"""#define DK_BAM 1  // the BAM servo model in the kernels (nablaengine.actuators.bam)
#define BAM_STRIDE (2 * NV + 2)  // a world's BAM state row: tau[NV], ext[NV], vin0, drop
#define BAM_VIN_NOM {_f(sv["vin_nom"])}
#define BAM_VIN_MIN {_f(sv["vin_min"])}
#define BAM_KD {_f(sv["kd"])}  // back-EMF damping kt^2 / R
#define BAM_CURRENT_LIMIT {0 if ilim is None else 1}  // the firmware current limit (window KD v +- BAM_ILIM)
#define BAM_ILIM {_f(0.0 if ilim is None else ilim)}  // kt I_max
#define BAM_F_BASE {_f(p["friction_base"])}
#define BAM_F_STRIB {_f(p["friction_stribeck"])}
#define BAM_LF_MOT {_f(p["load_friction_motor"])}
#define BAM_LF_EXT {_f(p["load_friction_external"])}
#define BAM_LFS_MOT {_f(p["load_friction_motor_stribeck"])}
#define BAM_LFS_EXT {_f(p["load_friction_external_stribeck"])}
#define BAM_Q_MOT {_f(p["load_friction_motor_quad"])}
#define BAM_Q_EXT {_f(p["load_friction_external_quad"])}
#define BAM_RDTHETA {_f(1.0 / p["dtheta_stribeck"])}
#define BAM_ALPHA {_f(p["alpha"])}
#define BAM_SCALE(x) (bsc * (x))
#define BAM_FLOSS(s, i) (s).bfl[i]
// the M6 friction budget of a servo dof from the previous solve's motor torque tm and external torque te and the
// dof's velocity v (bam.mjlab.BamActuator._compute_friction_budget)
__device__ __forceinline__ float bam_budget(float tm, float te, float v) {{
  const float sb = expf(-powf(fabsf(v) * BAM_RDTHETA, BAM_ALPHA));
  const float am = fabsf(tm), ae = fabsf(te);
  return BAM_F_BASE + sb * BAM_F_STRIB + fabsf(te * BAM_LF_EXT - tm * BAM_LF_MOT)
         + sb * fabsf(te * BAM_LFS_EXT - tm * BAM_LFS_MOT) + sb * (am > ae ? BAM_Q_EXT * ae * ae : BAM_Q_MOT * am * am);
}}
"""


def tape_words(nv):
    """Words a BAM build adds to a substep's tape record: the scale, tau[NV], ext[NV], the servo forces[NV], the
    current-limit flags[NV], to a multiple of 32."""
    return -(-(1 + 4 * int(nv)) // 32) * 32
