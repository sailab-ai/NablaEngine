"""Per-world physics parameters (nablaengine.params.PhysicsParams) in the forest engine's text: apply() edits the engine
(adjoint.cuda_source), the host kernels (host.KERNEL) and the kinematics (kinematics.KIN_DEVICE) of a build with
parameters; a build without them is unchanged. The device code and most anchors are the G1 engine's
(g1_engine.world_params); this module holds the forest engine's differences:"""
from nablaengine.g1_engine import world_params as G

FOREST_FIELDS = ("foot_solref", "foot_solimp", "dof_damping", "dof_armature", "dof_frictionloss", "frictionloss_solref",
                 "frictionloss_solimp", "torso_mass", "torso_inertia", "foot_torsional", "object_size", "gravity",
                 "xfrc", "body_inertial", "sole_thickness", "foot_offset", "actuator_kp", "actuator_kv",
                 "bam_friction", "material_solref", "material_solimp", "material_friction", "material_solref_scale",
                 "object_pool")

ELLIPTIC_FIELDS = ("dof_damping", "dof_armature", "torso_mass", "torso_inertia", "gravity", "xfrc", "body_inertial",
                   "actuator_kp", "actuator_kv", "material_solref", "material_solimp", "material_friction",
                   "material_solref_scale")

ADJ_GCTRL = ("  for (int i = lane; i < NU; i += 32) gctrl[(size_t)w * NU + i] = s.ubar[i];\n",
             "  for (int i = lane; i < NU; i += 32) gctrl[(size_t)w * (NU + NPARAM + 1) + i] = s.ubar[i];  // (world_params)\n"
             "  __syncwarp();\n"
             "  for (int i = lane; i <= NPARAM; i += 32) gctrl[(size_t)w * (NU + NPARAM + 1) + NU + i] = s.gpw[i];\n", 1)
ADJ_COMPOSE = (G.ADJ[1][0], G.ADJ[1][1].replace("- h * y * aadv;", "- (PW_DAMP_Q ? h * y * aadv : 0.f);"), 1)
assert ADJ_COMPOSE[1] != G.ADJ[1][1]
ARMATURE_USES = ("j", "r0 + j", "i")
ARMATURE_PW = "s.pw[(PW_ARM >= 0 ? PW_ARM : 0) + {0}]"
ARMATURE_NOTE = (
    ("    s.M[TRI(j, j)] = dot3(sw, n) + dot3(sv, f) + @@acc:dof_armature(j)@@;",
     "    s.M[TRI(j, j)] = dot3(sw, n) + dot3(sv, f) + @@acc:dof_armature(j)@@;  // (world_params)", 1),
    ("        s.M[TRI(r0 + j, r0 + i)] = dot3(kw, n) + dot3(kv, f) + (i == j ? @@acc:dof_armature(r0 + j)@@ : 0.f);",
     "        s.M[TRI(r0 + j, r0 + i)] = dot3(kw, n) + dot3(kv, f) + (i == j ? @@acc:dof_armature(r0 + j)@@ : 0.f);"
     "  // (world_params)", 1),
)
PARTIALS_CALL = (
    "  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n",
    "  if (PFOOT(pair) && zone) {  // the foot pair's parameters (world_params)\n"
    "#if HAS_CONDIM4\n"
    "    contact_param_vjp4(Vv, Va, Vl, fr, mu, dim, zone, d, D, k, b, imp, contact_invw(pair, mu), sref, simp, pp, Ov, Oa,"
    " Ol, dim == 4 ? PMUS(pair) : 0.f);\n"
    "#else\n"
    "    contact_param_vjp(Vv, Va, Vl, fr, mu, dim, zone, d, D, k, b, imp, contact_invw(pair, mu), sref, simp, pp);\n"
    "#endif\n"
    "  }\n"
    "  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n", 1)
PARTIALS = (
    (G.PARTIALS[0][0], G.PARTIALS[0][1].replace(
        G.PARTIALS_DEVICE, "#if HAS_CONDIM4\n" + G.PARTIALS4_DEVICE + "#else\n" + G.PARTIALS_DEVICE + "#endif\n"), 1),
    PARTIALS_CALL,
    (G.PARTIALS[2][0], G.PARTIALS[2][1].replace("float pp[7] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};",
                                                "float pp[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};"), 1),
    G.PARTIALS[3],
    G.PARTIALS[4],
)
_KBI = G.PARTIALS_DEVICE[G.PARTIALS_DEVICE.index("  const float h = c_misc[0], tc"):
                         G.PARTIALS_DEVICE.index("  const float om = 1.f - imp")]
PARTIALS_ELL_DEVICE = r"""
// world_params (elliptic cone): d Psi / d theta of one parameter contact's frame rows, theta = (time constant, damping
// ratio, dmin, dmax, width, midpoint, f, f3) into pp[8] (added); zone: the tape's bits (bit 0 bottom, bit 1 cone)
__device__ __noinline__ void contact_param_vjp_ell(const float* Vv, const float* Va, const float* Vl, const float* fr,
                                                   float fric, int dim, unsigned zone, float d, float D, float k,
                                                   float b, float imp, const float* solref, const float* solimp,
                                                   float* pp, const float* Ov, const float* Oa, const float* Ol,
                                                   float f3) {
  float vf[4], af[4], lf[4];
  for (int j = 0; j < 3; j++) { vf[j] = dot3(fr + 3 * j, Vv); af[j] = dot3(fr + 3 * j, Va); lf[j] = dot3(fr + 3 * j, Vl); }
  vf[3] = dot3(fr, Ov); af[3] = dot3(fr, Oa); lf[3] = dot3(fr, Ol);
""" + _KBI + r"""  const bool tor = dim == 4;
  const int nk = dim < 3 ? 1 : (tor ? 4 : 3);
  float xr[4];
  for (int j = 0; j < 4; j++) xr[j] = af[j] + b * vf[j];
  xr[0] += k * imp * d;
  float cl[4] = {0.f, 0.f, 0.f, 0.f}, ca[4] = {0.f, 0.f, 0.f, 0.f}, gf = 0.f, gf3 = 0.f;
  const float s2 = RMUL(ELL_ISQ, ELL_ISQ);
  if (dim < 3) {
    if (zone & 1u) { cl[0] = D * xr[0]; ca[0] = D * lf[0]; }
  } else if (zone & 1u) {  // bottom zone: every row quadratic (tangents D / impratio^-1, torsional D_3)
    const float Dt = D / s2;
    cl[0] = D * xr[0]; cl[1] = Dt * xr[1]; cl[2] = Dt * xr[2];
    ca[0] = D * lf[0]; ca[1] = Dt * lf[1]; ca[2] = Dt * lf[2];
    if (tor) {
      const float Dr = D / RMUL(s2, RMUL(fric, fric) / RMUL(f3, f3)), p3 = Dr * xr[3] * lf[3];
      cl[3] = Dr * xr[3]; ca[3] = Dr * lf[3];
      gf = -2.f * p3 / fric; gf3 = 2.f * p3 / f3;
    }
  } else if (zone & 2u) {  // cone zone (contact_psi_vjp_ell's cl, ca)
    const float mu = fric * ELL_ISQ, mu2 = mu * mu, dm = D / (mu2 * (1.f + mu2));
    const float u1 = xr[1] * fric, u2 = xr[2] * fric, u3 = tor ? xr[3] * f3 : 0.f;
    const float T = sqrtf(u1 * u1 + u2 * u2 + u3 * u3), N = xr[0] * mu;
    if (T > 0.f && dm != 0.f) {
      const float r = N - mu * T, sv = dm * r * mu, w1 = u1 / T, w2 = u2 / T, w3 = u3 / T;
      cl[0] = sv; cl[1] = -sv * fric * w1; cl[2] = -sv * fric * w2; cl[3] = -sv * f3 * w3;
      const float v1 = w1, v2 = w2, v3 = w3, mnt = mu * N / T, td = mu2 - mnt, ff = fric * fric;
      const float C00 = dm * mu2, C01 = -dm * mu2 * fric * v1, C02 = -dm * mu2 * fric * v2, C03 = -dm * mu2 * f3 * v3;
      const float C11 = dm * ff * (mnt * v1 * v1 + td), C22 = dm * ff * (mnt * v2 * v2 + td), C12 = dm * ff * mnt * v1 * v2;
      const float C33 = tor ? dm * f3 * f3 * (mnt * v3 * v3 + td) : 0.f, C13 = dm * fric * f3 * mnt * v1 * v3,
                  C23 = dm * fric * f3 * mnt * v2 * v3;
      ca[0] = C00 * lf[0] + C01 * lf[1] + C02 * lf[2] + C03 * lf[3];
      ca[1] = C01 * lf[0] + C11 * lf[1] + C12 * lf[2] + C13 * lf[3];
      ca[2] = C02 * lf[0] + C12 * lf[1] + C22 * lf[2] + C23 * lf[3];
      ca[3] = C03 * lf[0] + C13 * lf[1] + C23 * lf[2] + C33 * lf[3];
      // Psi = P1 P2, P1 = dm mu r, P2 = l_0 - Q / T, Q = sum_j s_j u_j l_j (s = f, f, f3)
      const float Q = fric * (u1 * lf[1] + u2 * lf[2]) + f3 * u3 * lf[3], P1 = dm * mu * r, P2 = lf[0] - Q / T;
      const float dTf = fric * (xr[1] * xr[1] + xr[2] * xr[2]) / T, dTf3 = tor ? f3 * xr[3] * xr[3] / T : 0.f;
      const float ddm = -dm * (2.f / mu + 2.f * mu / (1.f + mu2)) * ELL_ISQ;
      const float drf = ELL_ISQ * (xr[0] - T) - mu * dTf, drf3 = -mu * dTf3;
      const float dQf = 2.f * fric * (xr[1] * lf[1] + xr[2] * lf[2]), dQf3 = 2.f * f3 * xr[3] * lf[3];
      gf = (ddm * mu * r + dm * ELL_ISQ * r + dm * mu * drf) * P2 - P1 * (dQf * T - Q * dTf) / (T * T);
      gf3 = tor ? dm * mu * drf3 * P2 - P1 * (dQf3 * T - Q * dTf3) / (T * T) : 0.f;
    }
  }
  float psi = 0.f;
  for (int j = 0; j < 4; j++) if (j < nk) psi += cl[j] * lf[j];
  const float dDdi = D < 1e15f && imp > 0.f && imp < 1.f ? 1.f / (imp * (1.f - imp)) : 0.f;  // (1 / D) dD / d imp
  for (int q = 0; q < 6; q++) {
    float v = psi * dDdi * di[q] + ca[0] * d * (dk[q] * imp + k * di[q]);
    for (int j = 0; j < 4; j++) if (j < nk) v += ca[j] * db[q] * vf[j];
    pp[q] += v;
  }
  pp[6] += gf;
  pp[7] += gf3;
}
"""
_CC_HEAD = ("float* dbg CC_REC_PARAM) {", "float* dbg) {", "float* dbg, float* pp) {", "float* dbg, float* pp CC_REC_PARAM) {")
_CC_CALL = ("cw, dbg CC_REC_ARG)", "cw, dbg)", "cw, dbg, pp)", "cw, dbg, pp CC_REC_ARG)")


ADJ_IMP_HEAD, ADJ_IMP_TAIL = "  adj_row_impedance(PSOLREF(pair), PSOLIMP(pair), d, ", ", ri);\n"


def foot_hooks(src):
    """G.FOOT with its adjoint anchor as src has it: adj_row_impedance's inverse weight is the pyramid's
    contact_invw(pair, mu) (G.FOOT's own anchor: the same edit), the elliptic cone's sum of the body inverse weights
    (forest_engine.elliptic) or the per-geom table's (nablaengine.model.invweight)."""
    i = src.find(ADJ_IMP_HEAD)
    if i < 0 or src.count(ADJ_IMP_HEAD) != 1:
        raise RuntimeError(f"world_params (forest): the adjoint's impedance line found {src.count(ADJ_IMP_HEAD)} times")
    j = src.index(", ri);", i)
    e = src.index("\n", j) + 1
    iw = src[i + len(ADJ_IMP_HEAD):j]
    a, b, n = G.FOOT[2]
    tail = "  adj_row_impedance(sref, simp, d, contact_invw(pair, mu), ri);\n"
    assert a == ADJ_IMP_HEAD + "contact_invw(pair, mu)" + ADJ_IMP_TAIL and b.endswith(tail)
    return G.FOOT[:2] + ((src[i:e], b[:-len(tail)] + tail.replace("contact_invw(pair, mu)", iw)[:-1]
                          + src[j + len(", ri);"):e], n),)


def partials_ell():
    """PARTIALS of an elliptic build: contact_param_vjp_ell in place of the pyramid's partials (the same pp words)."""
    call = ("  if (PFOOT(pair) && zone) {  // the foot pair's parameters (world_params)\n"
            "    contact_param_vjp_ell(Vv, Va, Vl, fr, mu, dim, zone, d, D, k, b, imp, sref, simp, pp, Ov, Oa, Ol,"
            " dim == 4 ? PMUS(pair) : 0.f);\n"
            "  }\n"
            "  cot[1] = cot[2] = cot[3] = 0.f;\n  contact_pbar_motion(Wv, Wa, Wl, Ov, Oa, Ol, cot + 1);\n")
    return ((G.PARTIALS[0][0], G.PARTIALS[0][1].replace(G.PARTIALS_DEVICE, PARTIALS_ELL_DEVICE), 1),
            (PARTIALS_CALL[0], call, 1)) + PARTIALS[2:]


def _coop_safe(src, fn):
    if _CC_HEAD[0] not in src:
        return fn(src)
    for a, b, _, _ in (_CC_HEAD, _CC_CALL):
        if src.count(a) != 1 or src.count(b) != 0:
            raise RuntimeError(f"world_params (forest): ccd_coop's {a!r} found {src.count(a)} times")
        src = src.replace(a, b)
    src = fn(src)
    for _, _, c, d in (_CC_HEAD, _CC_CALL):
        if src.count(c) != 1:
            raise RuntimeError(f"world_params (forest): {c!r} found {src.count(c)} times after the edits")
        src = src.replace(c, d)
    return src


MUS_FOOT = "(PFOOT({p}) ? s.musw : PMUS({p}))"
TORS_STATE = (
    ("  float com[3], fric;\n", "  float com[3], fric;\n  float musw;  // the foot pairs' spin friction (world_params)\n",
     3),
    ("  const float *qsm, *qacc0, *con_mu, *efc_aref;  // in Hand\n",
     "  const float *qsm, *qacc0, *con_mu, *efc_aref;  // in Hand\n  float musw;  // (world_params: foot_torsional)\n",
     1),
    ("struct Hand {\n  float M[NTRI], qsm[NV], qacc0[NV];\n",
     "struct Hand {\n  float M[NTRI], qsm[NV], qacc0[NV];\n  float musw;  // (world_params: foot_torsional)\n", 1),
)
TORS_LOAD = "  if (lane == 0) s.dampw = s.pw + (PW_DAMP >= 0 ? PW_DAMP : 0);\n"
TORS_LOAD_NEW = (TORS_LOAD + "  if (lane == 0) s.musw = fmaxf(com[(size_t)w * COM_STRIDE + PW_OFF + (PW_TORS >= 0 ? PW_TORS : 0)],"
                 " 1e-5f);  // (foot_torsional)\n")
assert G.LOAD[1].count(TORS_LOAD) == 1
TORS_SPLIT = (
    (G.SPLIT[0][1], G.SPLIT[0][1] + "  if (lane == 0) g.musw = s.musw;  // (world_params: foot_torsional)\n", 1),
    ("s.qsm = g.qsm; s.dampw = g.dampw;", "s.qsm = g.qsm; s.dampw = g.dampw; s.musw = g.musw;", 1),
)
TORS_SUM = (G.PARTIALS[4][1], G.PARTIALS[4][1].replace("for (int q = 0; q < 7; q++)", "for (int q = 0; q < 8; q++)")
            .replace("        else if (q == 6) s.gpw[NPARAM] += v;\n",
                     "        else if (q == 6) s.gpw[NPARAM] += v;\n"
                     "        else if (q == 7) s.gpw[PW_TORS >= 0 ? PW_TORS : 0] += v;  // (foot_torsional)\n"), 1)
assert TORS_SUM[1] != G.PARTIALS[4][1] and "q < 8" in TORS_SUM[1]
TORSO_FORCE = ("  float m = c_mass[b], gc = c_gcomp[b];",
               "  float m = ipos[3], gc = c_gcomp[b];  // (world_params)", 1)
TORSO_VJP_GC = ("  for (int k = 0; k < 3; k++) f1[k] = A[k] + t[k] + wwc[k];\n",
                "  for (int k = 0; k < 3; k++) f1[k] = A[k] + t[k] + wwc[k] + c_gcomp[b] * c_grav[k];  // (gravcomp)\n")
assert G.TORSO_VJP.count(TORSO_VJP_GC[0]) == 1
TORSO_ENGINE = tuple(
    TORSO_FORCE if h[0].startswith("  float m = c_mass[b];\n  for (int k = 0; k < 3; k++) F[k]")
    else (h[0], h[1].replace(G.TORSO_VJP, G.TORSO_VJP.replace(*TORSO_VJP_GC)), h[2]) if h[1].startswith(G.TORSO_VJP)
    else h for h in G.TORSO_ENGINE)
assert TORSO_FORCE in TORSO_ENGINE and sum(TORSO_VJP_GC[1] in h[1] for h in TORSO_ENGINE) == 1
LOAD_PW, LOAD_DAMPW = G.LOAD[1][len(G.LOAD[0]):].splitlines(keepends=True)
LOAD_GPW = G.LOAD_ADJ[1][len(G.LOAD[1]):]
LOAD_MUSW = TORS_LOAD_NEW[len(TORS_LOAD):]
LOAD_TORSO = G.TORSO_LOAD[1][len(G.TORSO_LOAD[0]):]
assert G.LOAD[1] == G.LOAD[0] + LOAD_PW + LOAD_DAMPW and G.LOAD_ADJ[1] == G.LOAD[1] + LOAD_GPW
assert G.TORSO_LOAD[1] == G.TORSO_LOAD[0] + LOAD_TORSO and LOAD_DAMPW == TORS_LOAD


_STATES = ("Sim.members", "SimP.members", "Adj.members")


def _members(src):
    from nablaengine.features import hooks
    k = "world_params.pw"
    for (a, b, _), slots in zip(G.STATE, (_STATES, ("SimNT.hand",), ("Hand.members",))):
        src = hooks.put_members(src, slots, b[len(a):], k)
    return src


def _tors_members(src):
    from nablaengine.features import hooks
    for (a, b, _), slots in zip(TORS_STATE, (_STATES, ("SimNT.members",), ("Hand.members",))):
        src = hooks.put_members(src, slots, b[len(a):], "world_params.musw")
    return src


def _split(src, tors):
    from nablaengine.features import hooks
    src = hooks.put_inline(src, "split.to_hand.dof", " g.dampw[i] = s.dampw[i];",
                           hooks.rank("split.to_hand.dof", "world_params.dampw"), 1, "world_params")
    src = hooks.put_inline(src, "split.from_hand.ptr", " s.dampw = g.dampw;",
                           hooks.rank("split.from_hand.ptr", "world_params.dampw"), 1, "world_params")
    if tors:
        src = hooks.put(src, "split.to_hand", "  if (lane == 0) g.musw = s.musw;  // (world_params: foot_torsional)\n",
                        hooks.rank("split.to_hand", "world_params.musw"), 1, "foot_torsional")
        src = hooks.put_inline(src, "split.from_hand.ptr", " s.musw = g.musw;",
                               hooks.rank("split.from_hand.ptr", "world_params.musw"), 1, "foot_torsional")
    return src


def _torso_load(src, n):
    from nablaengine.features import hooks
    if src.count(G.TORSO_LOAD[0]) != n:
        raise RuntimeError(f"world_params (forest): the torso's com loads found {src.count(G.TORSO_LOAD[0])} times")
    return hooks.put(src, "world.load", LOAD_TORSO, hooks.rank("world.load", "world_params.torso"), n, "torso")


KIN_LOAD = ("  if (lane < 3) s.com[lane] = com[(size_t)w * COM_STRIDE + lane];  // (fixtures: not in the kinematics "
            "outputs)\n")


def check(m, params, foot_pairs, com_body):
    """ValueError where params do not apply to forest model m (foot_pairs: the build's, com_body: init's)."""
    import mujoco
    if not params:
        return
    bad = [f for f in params.fields if f not in FOREST_FIELDS]
    if bad:
        raise ValueError(f"PhysicsParams {bad}: not on the forest engine (it has {FOREST_FIELDS})")
    if int(m.opt.cone) == int(mujoco.mjtCone.mjCONE_ELLIPTIC):
        bad = [f for f in params.fields if f not in ELLIPTIC_FIELDS]
        if bad or params.invweight0 != "model":
            raise ValueError(f"PhysicsParams {bad or ['invweight0=' + repr(params.invweight0)]} with the elliptic "
                             f"friction cone: not supported yet (the elliptic cone takes {ELLIPTIC_FIELDS})")
    if "foot_torsional" in params.fields:
        if not list(foot_pairs):
            raise ValueError("PhysicsParams foot_torsional on the forest engine: init(foot_pairs=) must name the "
                             "condim-4 contact pairs it applies to")
        if not any(int(m.pair_dim[p]) == 4 for p in foot_pairs):
            raise ValueError("PhysicsParams foot_torsional: the foot pairs have no condim-4 pair")
    if "object_size" in params.fields:
        from nablaengine.forest_engine import object_size
        object_size.check(m, params, com_body)
    if "object_pool" in params.fields:
        from nablaengine.forest_engine import object_pool
        object_pool.check(m, params, com_body)
    from nablaengine.forest_engine import world_forces, body_params, floss, actuator_gains, material
    material.check(m, params, foot_pairs)
    world_forces.check(m, params)
    floss.check(m, params)
    actuator_gains.check(m, params)
    body_params.check(m, params, foot_pairs, com_body)
    if ("foot_solref" in params.fields or "foot_solimp" in params.fields) and not list(foot_pairs):
        raise ValueError("PhysicsParams foot_solref / foot_solimp on the forest engine: init(foot_pairs=) must name the "
                         "contact pairs they apply to")
    if "torso_mass" in params.fields or "torso_inertia" in params.fields:
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, com_body) if com_body else -1
        if b < 1:
            raise ValueError("PhysicsParams torso_mass / torso_inertia on the forest engine: init(com_body=) must name "
                             f"the (moving) body they apply to (got {com_body!r})")


def damped(m, params):
    """Whether an Euler build with params solves the damped update although the model has no damping (model_hooks'
    "explicit" text replaced by "euler"): dof_damping with eulerdamp enabled."""
    from nablaengine.forest_engine import model_hooks
    import mujoco
    return (bool(params) and "dof_damping" in params.fields
            and int(m.opt.integrator) == int(mujoco.mjtIntegrator.mjINT_EULER)
            and not (m.opt.disableflags & mujoco.mjtDisableBit.mjDSBL_EULERDAMP)
            and model_hooks.integrator(m) == "explicit")


def _kin(src):
    from nablaengine.features import hooks
    if src.count(KIN_LOAD) != 1:
        raise RuntimeError("world_params (forest): the kinematics' com load not found")
    return hooks.put(src, "world.load", LOAD_TORSO, hooks.rank("world.load", "world_params.torso"), 1, "torso")


def apply(src, m, params, part, pw_off):
    """apply_params(src, m, params, part, pw_off), also on a build with motor limits (g1_engine.world_params's
    plain_compose: motor_hooks adds the record to adj_compose's signature, which ADJ_COMPOSE anchors on)."""
    if not params:
        return src
    return G.plain_compose(src, lambda s: apply_params(s, m, params, part, pw_off))


def apply_params(src, m, params, part, pw_off):
    """src with the edits of a forest build with parameters params (unchanged without); part: "engine"
    (adjoint.cuda_source, last), "host" (host.KERNEL) or "kinematics" (model_hooks' kinematics text). pw_off: the
    parameters' offset in a com row (step.com_words(m); a terrain build: forest_engine.terrain.com_words(m, terrain))."""
    if not params:
        return src
    from nablaengine.forest_engine import model_hooks
    from nablaengine.forest_engine import body_params
    from nablaengine.features import hooks as _hooks
    for a, b in G.STRIDE:
        src = src.replace(a, b)
    inertial = body_params.inertial_active(params)
    torso = "torso_mass" in params.fields or "torso_inertia" in params.fields or inertial
    if part == "kinematics":
        if not torso:
            return src
        src = src.replace("float ip[3]", "float ip[7]")
        src = G._apply(src, G.TORSO_KIN)
        for alts in (("    Mb = c_mass[b];\n", "    const float Mb = c_mass[b];\n"), ("    const float m = c_mass[b];\n",)):
            if sum(src.count(a) for a in alts) != 1:
                raise RuntimeError(f"world_params (forest): kinematics mass read {alts[0].strip()!r} not found once")
            for a in alts:
                src = src.replace(a, a.replace("c_mass[b]", "ip[3]"))
        if "c_mass[" in src:
            raise RuntimeError("world_params (forest): the kinematics read c_mass outside the torso edits")
        from nablaengine.forest_engine import kinematics as fkin
        src = fkin.mass_guard(src)
        return body_params.inertial(_kin(src), part) if inertial else _kin(src)
    tors = "foot_torsional" in params.fields
    n = 1 if part == "engine" else 3
    if src.count(G.LOAD[0]) != n:
        raise RuntimeError(f"world_params (forest): com loads found {src.count(G.LOAD[0])} times, expected {n}")
    for key, text in (("world_params.pw", LOAD_PW), ("world_params.dampw", LOAD_DAMPW)) + (
            (("world_params.gpw", LOAD_GPW),) if part == "engine" else ()) + (
            (("world_params.musw", LOAD_MUSW),) if tors else ()):
        src = _hooks.put(src, "world.load", text, _hooks.rank("world.load", key), n, key)
    from nablaengine.forest_engine import floss
    from nablaengine.forest_engine import actuator_gains
    from nablaengine.forest_engine import material
    if part == "host":
        src = _split(src, tors)
        src = material.apply(src, m, params, part)
        src = _torso_load(src, n) if torso else src
        src = body_params.inertial(src, part) if inertial else src
        src = floss.apply(src, m, params, part)
        src = actuator_gains.apply(src, m, params, part, None)
        return body_params.iw_host(src) if body_params.iw_active(params) else src
    ell = int(m.opt.cone) == 1
    integ = "euler" if damped(m, params) else model_hooks.integrator(m)
    explicit = integ == "explicit"
    lay = params.layout(m.nv)
    src = (G.header(m, params, pw_off)
           + f"#define PW_DAMP_Q {0 if explicit else 1}  // the damping in Q (world_params)\n"
           + (f"#define PW_OSIZE {lay['object_size'][0]}  // the object's size (forest_engine.object_size)\n"
              if "object_size" in lay else "")
           + (f"#define PW_OPOOL {lay['object_pool'][0]}  // the object pool's slots (forest_engine.object_pool)\n"
              if "object_pool" in lay else "")
           + (f"#define PW_BFRIC {lay['bam_friction'][0]}  // BAM's friction-budget factors (forest_engine.bam_hooks)\n"
              if "bam_friction" in lay else "")
           + (material.header(m, params, lay) if material.active(params) else "")
           + _coop_safe(_members(src), lambda t: G._apply(t, (G.ADJ[0], ADJ_COMPOSE, ADJ_GCTRL) + foot_hooks(t)
                                                 + (partials_ell() if ell else PARTIALS))))
    if tors:
        src = _tors_members(src)
        src = G._apply(src, (TORS_SUM,))
        for a in ("s.con_pair[a]", "s.con_pair[c]"):
            if f"PMUS({a})" not in src:
                raise RuntimeError(f"world_params (forest): PMUS({a}) not found (foot_torsional)")
            src = src.replace(f"PMUS({a})", MUS_FOOT.format(p=a))
        old = "dim == 4 ? PMUS(pair) : 0.f"
        if src.count(old) != 2:
            raise RuntimeError(f"world_params (forest): {old!r} found {src.count(old)} times, expected 2")
        src = src.replace(old, "dim == 4 ? " + MUS_FOOT.format(p="pair") + " : 0.f")
    if "foot_solref" in params.fields or "material_solref" in params.fields:
        src = G._apply(src, G.DIRECT_SOLREF)
    src = material.apply(src, m, params, part)
    if "dof_damping" in params.fields:
        from nablaengine.features import accessors as _acc
        nd, want = _acc.count(src, "dof_damping", "i"), {"explicit": 2, "euler": 4, "implicitfast": 5}[integ]
        if nd != want:
            raise RuntimeError(f"world_params (forest): dof_damping(i) found {nd} times, expected {want}")
        src = _acc.override(src, "dof_damping", "s.dampw[{0}]")
    if "dof_armature" in params.fields:
        from nablaengine.features import accessors as _acc
        for a in ARMATURE_USES:
            if _acc.count(src, "dof_armature", a) != 1:
                raise RuntimeError(f"world_params (forest): dof_armature({a}) found "
                                   f"{_acc.count(src, 'dof_armature', a)} times, expected 1")
        src = _acc.override(G._apply(src, ARMATURE_NOTE), "dof_armature", ARMATURE_PW)
    src = floss.apply(src, m, params, part)
    src = actuator_gains.apply(src, m, params, part, integ)
    if torso:
        src = src.replace("float ip[3]", "float ip[7]")
        src = G._apply(src, TORSO_ENGINE)
        src = _torso_load(src, 1)
        if inertial:
            src = body_params.inertial(src, part)
    return src
