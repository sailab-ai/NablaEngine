"""Per-world actuator gains (PhysicsParams fields actuator_kp, actuator_kv) in the forest engine's text, applied by
world_params.apply_params on a parameter build that has one of them (other builds: the text unchanged)."""

FIELDS = ("actuator_kp", "actuator_kv")
STATE_PTR = "  const float* dampw;\n"
STATE_PTR_NEW = STATE_PTR + "  const float *akpw, *akvw;  // the world's actuator gains (forest_engine.actuator_gains)\n"
NT_PTR = "  const float* dampw;  // in Hand (world_params)\n"
NT_PTR_NEW = NT_PTR + "  const float* akvw;  // in Hand (forest_engine.actuator_gains)\n"
HAND = "  float dampw[NV];  // the world's damping (world_params)\n"
HAND_NEW = HAND + "  float akvw[NU];  // the world's actuator kv (forest_engine.actuator_gains)\n"
LOAD = "  if (lane == 0) s.dampw = s.pw + (PW_DAMP >= 0 ? PW_DAMP : 0);\n"
LOAD_NEW = LOAD + ("  if (lane == 0) { s.akpw = s.pw + (PW_AKP >= 0 ? PW_AKP : 0); s.akvw = s.pw + (PW_AKV >= 0 ? PW_AKV : 0); }"
                   "  // (forest_engine.actuator_gains)\n")
SPLIT_COPY = "g.dampw[i] = s.dampw[i];"
SPLIT_COPY_NEW = SPLIT_COPY + " if (i < NU) g.akvw[i] = s.akvw[i];"
SPLIT_PTR = "s.dampw = g.dampw;"
SPLIT_PTR_NEW = SPLIT_PTR + " s.akvw = g.akvw;"
MACROS = ("// the world's gains of dof i's actuator (forest_engine.actuator_gains; 0 for an unactuated dof)\n"
          "#define AKP(i) (ACT_OF(i) >= 0 ? s.akpw[ACT_OF(i)] : 0.f)\n"
          "#define AKV(i) (ACT_OF(i) >= 0 ? s.akvw[ACT_OF(i)] : 0.f)\n")
FWD_U = "        uclamp = u != ctrl[a];  // (the adjoint: no ctrl gradient)\n"
FWD_U_NEW = FWD_U + "        if (rec) __stcs(rec + OFF_UACT + a, u);  // (forest_engine.actuator_gains: kp's u - q)\n"
FWD_PAD = "    if (rec) {  // tape: the clamp mask (dof bits)"
FWD_PAD_NEW = ("    if (rec && i0 == 0)  // (forest_engine.actuator_gains: the padding behind the clamped ctrl)\n"
               "      for (int k = NU + lane; k < UACT_WORDS; k += 32) __stcs(rec + OFF_UACT + k, 0.f);\n" + FWD_PAD)
ADJ_STATE = "  unsigned clamp[(NV + 31) / 32];  // the record's actuator clamp mask (dof bits)\n"
ADJ_STATE_NEW = ADJ_STATE + "  float ua[NU];  // the record's clamped ctrl (forest_engine.actuator_gains)\n"
ADJ_REC = "  if (lane < (NEFC + 31) / 32) s.zone[lane] = __float_as_uint(__ldcs(rec + OFF_ZONE + lane));\n"
ADJ_REC_NEW = ("  for (int i = lane; i < NU; i += 32) s.ua[i] = __ldcs(rec + OFF_UACT + i);  // (forest_engine.actuator_gains)\n"
               + ADJ_REC)
ADJ_P = "    s.Pv[i] += @@acc:act_kv(i)@@ * (DK_ADJ_CLAMP_KV ? lt : s.lam[i]);\n"
ADJ_P_NEW = ADJ_P + """    {  // the world's gains (forest_engine.actuator_gains): f = kp (u - q) - kv qdot; implicitfast's h kv in Q
      if (PW_AKP >= 0) s.gpw[(PW_AKP >= 0 ? PW_AKP : 0) + a] += (AKP_U(a) - s.q[DQADR(i)]) * lt;
      if (PW_AKV >= 0) {
        float g = -s.v[i] * (DK_ADJ_CLAMP_KV ? lt : s.lam[i]);
#if PW_AKV_Q
        if (!((s.kvoff[i >> 5] >> (i & 31)) & 1u))
#if DK_CLAMP_IMPLICIT == 2
          g -= c_misc[0] * (-s.ny[i]) * (s.a[i] - s.at[i]) * fabsf(s.kvw[i]);
#else
          g -= c_misc[0] * (-s.ny[i]) * (s.a[i] - s.at[i]);
#endif
#endif
        s.gpw[(PW_AKV >= 0 ? PW_AKV : 0) + a] += g;
      }
    }
"""
ADJ_FADE = "      s.Pv[i] += @@acc:act_kv(i)@@ * fb;\n"
ADJ_FADE_NEW = ADJ_FADE + ("      if (PW_AKP >= 0) s.gpw[(PW_AKP >= 0 ? PW_AKP : 0) + a] += (AKP_U(a) - s.q[DQADR(i)]) * fb;"
                           "  // (forest_engine.actuator_gains)\n"
                           "      if (PW_AKV >= 0) s.gpw[(PW_AKV >= 0 ? PW_AKV : 0) + a] += -s.v[i] * fb;\n")
READS = {"act_kp": {"implicitfast": 7, "euler": 7, "explicit": 7},
         "act_kq": {"implicitfast": 4, "euler": 4, "explicit": 4},
         "act_kv": {"implicitfast": 12, "euler": 8, "explicit": 8}}


def active(params):
    return bool(params) and any(f in params.fields for f in FIELDS)


def tape_words(m, params):
    """Words each tape record gets with params (actuator_kp: the clamped ctrl, nu words padded to the record
    alignment; else 0)."""
    if not (bool(params) and "actuator_kp" in params.fields):
        return 0
    from nablaengine.forest_engine import tape
    return -(-int(m.nu) // tape.ALIGN) * tape.ALIGN


def servo_problems(m):
    """The actuators that are not position servos on the forest engine's per-dof path (gear-1 joint transmission on a
    hinge / slide, no dynamics, gaintype fixed, biastype affine, biasprm[0] = 0, biasprm[1] = -gainprm[0])."""
    import mujoco
    import numpy as np
    out = []
    for a in range(m.nu):
        name = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a) or f"#{a}"
        j = int(m.actuator_trnid[a, 0])
        why = None
        if int(m.actuator_trntype[a]) != int(mujoco.mjtTrn.mjTRN_JOINT):
            why = "not a joint transmission"
        elif int(m.jnt_type[j]) not in (int(mujoco.mjtJoint.mjJNT_HINGE), int(mujoco.mjtJoint.mjJNT_SLIDE)):
            why = "not on a hinge / slide joint"
        elif int(m.actuator_dyntype[a]) != int(mujoco.mjtDyn.mjDYN_NONE):
            why = "has activation dynamics"
        elif int(m.actuator_gaintype[a]) != int(mujoco.mjtGain.mjGAIN_FIXED):
            why = "gaintype is not fixed"
        elif int(m.actuator_biastype[a]) != int(mujoco.mjtBias.mjBIAS_AFFINE):
            why = "biastype is not affine (a motor)"
        elif not (m.actuator_biasprm[a, 0] == 0 and m.actuator_biasprm[a, 1] == -m.actuator_gainprm[a, 0]):
            why = (f"bias ({m.actuator_biasprm[a, 0]:g}, {m.actuator_biasprm[a, 1]:g}) is not (0, -gainprm[0] = "
                   f"{-m.actuator_gainprm[a, 0]:g}) (not a position servo)")
        elif not (m.actuator_gear[a, 0] == 1.0 and not np.asarray(m.actuator_gear[a, 1:]).any()):
            why = "gear is not 1"
        if why:
            out.append(f"actuator {name!r}: {why}")
    return out


def check(m, params):
    """ValueError where the fields do not apply to model m (module docstring)."""
    if not active(params):
        return
    f = [x for x in params.fields if x in FIELDS]
    if params.nu != int(m.nu):
        raise ValueError(f"PhysicsParams {f}: nu={params.nu} but the model has {m.nu} actuators (PhysicsParams(..., "
                         "nu=model.nu))")
    if int(m.nu) < 1:
        raise ValueError(f"PhysicsParams {f}: the model has no actuators")
    bad = servo_problems(m)
    if bad:
        raise ValueError(f"PhysicsParams {f}: every actuator must be a position servo (gaintype fixed, biastype affine, "
                         "biasprm = (0, -kp, -kv), gear 1, on a hinge / slide joint); " + "; ".join(bad[:6])
                         + (f"; ... ({len(bad)} actuators)" if len(bad) > 6 else ""))


def check_build(params, motor=None, bam=None):
    """ValueError for the build options the fields do not take: BAM, actuator torque-speed limits."""
    if not active(params):
        return
    f = [x for x in params.fields if x in FIELDS]
    if bam is not None:
        raise ValueError(f"PhysicsParams {f}: not with the BAM servo model (actuator='bam')")
    if motor is not None:
        raise ValueError(f"PhysicsParams {f}: not with actuator torque-speed limits (actuator= / motor_limits=) yet")


def _count(src, a, n, what):
    k = src.count(a)
    if (k != n) if n is not None else k < 1:
        raise RuntimeError(f"forest_engine.actuator_gains: {what} found {k} times, expected "
                           f"{n if n is not None else '>= 1'}")


def _load(src, n):
    from nablaengine.features import hooks
    return hooks.put(src, "world.load", LOAD_NEW[len(LOAD):], hooks.rank("world.load", "actuator_gains.ptr"), n,
                     "actuator_gains")


def apply(src, m, params, part, integ):
    """src with the per-world gain edits (params has one of FIELDS; part "engine" or "host": world_params' parts,
    after its own edits and floss's; integ: model_hooks.integrator's choice for the build). The kinematics are
    unchanged."""
    if not active(params) or part == "kinematics":
        return src
    kp, kv = "actuator_kp" in params.fields, "actuator_kv" in params.fields
    if part == "host":
        _count(src, LOAD, None, "the parameters' load")
        src = _load(src, None)
        if kv:
            from nablaengine.features import hooks
            src = hooks.put_inline(src, "split.to_hand.dof", SPLIT_COPY_NEW[len(SPLIT_COPY):],
                                   hooks.rank("split.to_hand.dof", "actuator_gains.akvw"), 1, "actuator_gains")
            src = hooks.put_inline(src, "split.from_hand.ptr", SPLIT_PTR_NEW[len(SPLIT_PTR):],
                                   hooks.rank("split.from_hand.ptr", "actuator_gains.akvw"), 1, "actuator_gains")
        return src
    lay = params.layout(m.nv)
    off = lambda f: lay[f][0] if f in lay else -1
    _count(src, LOAD, 1, "the adjoint's load")
    src = _load(src, 1)
    from nablaengine.features import hooks
    src = hooks.put_members(src, ("Sim.members", "SimP.members", "Adj.members"), STATE_PTR_NEW[len(STATE_PTR):],
                            "actuator_gains.ptr")
    for a, b, n, what in ((ADJ_P, ADJ_P_NEW, 1, "adj_compose's actuator terms"),
                          (ADJ_FADE, ADJ_FADE_NEW, 1, "adj_compose's fading block")):
        _count(src, a, n, what)
        src = src.replace(a, b)
    if kv:
        for a, b, slots in ((NT_PTR, NT_PTR_NEW, ("SimNT.hand",)), (HAND, HAND_NEW, ("Hand.members",))):
            src = hooks.put_members(src, slots, b[len(a):], "actuator_gains.ptr")
    if kp:
        for a, b, n, what in ((FWD_U, FWD_U_NEW, 1, "substep_pre's clamped ctrl"),
                              (FWD_PAD, FWD_PAD_NEW, 1, "substep_pre's clamp-mask record"),
                              (ADJ_STATE, ADJ_STATE_NEW, 1, "Adj's clamp mask"), (ADJ_REC, ADJ_REC_NEW, 1, "A0's zones")):
            _count(src, a, n, what)
            src = src.replace(a, b)
        if src.count("#define OFF_UACT ") != 1:
            raise RuntimeError("forest_engine.actuator_gains: the tape's uact block (OFF_UACT) not found once")
    from nablaengine.features import accessors
    for name, new, on in (("act_kp", "AKP({0})", kp), ("act_kq", "AKP({0})", kp), ("act_kv", "AKV({0})", kv)):
        if on:
            _count(src, accessors.acc(name, "i"), READS[name][integ], f"{name}(i) ({integ})")
            src = accessors.override(src, name, new)
    return (f"#define PW_AKP {off('actuator_kp')}  // the world's actuator kp (forest_engine.actuator_gains)\n"
            f"#define PW_AKV {off('actuator_kv')}\n#define PW_AKV_Q {int(integ == 'implicitfast')}  // kv in Q\n"
            f"#define AKP_U(a) ({'s.ua[a]' if kp else '0.f'})\n" + MACROS + src)
