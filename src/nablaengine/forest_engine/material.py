"""Per-world contact material (PhysicsParams fields material_solref, material_solref_scale, material_solimp,
material_friction on the geoms PhysicsParams(material_geoms=...)) in the forest engine's text, applied by world_params.apply_params on a parameter
build that has one of them (other builds: the text unchanged)."""
import numpy as np

FIELDS = ("material_solref", "material_solref_scale", "material_solimp", "material_friction")


def active(params):
    return bool(params) and any(f in params.fields for f in FIELDS)


def geoms(m, params):
    """The material geoms' model ids (names or ids resolved)."""
    import mujoco
    out = []
    for g in params.material_geoms:
        i = g if isinstance(g, int) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        if not 0 <= i < m.ngeom:
            raise ValueError(f"PhysicsParams material_geoms: no geom {g!r}")
        out.append(int(i))
    return out


def pairs(m, params):
    """The material pairs: every contact pair with a material geom on either side (model order)."""
    gs = set(geoms(m, params))
    return [p for p in range(m.npair) if int(m.pair_geom1[p]) in gs or int(m.pair_geom2[p]) in gs]


def check(m, params, foot_pairs):
    if not active(params):
        return
    ps = pairs(m, params)
    if not ps:
        raise ValueError(f"PhysicsParams material_geoms={params.material_geoms}: no contact pair has one of these geoms")
    both = sorted(set(ps) & set(int(p) for p in foot_pairs))
    if both:
        raise ValueError(f"PhysicsParams material fields: pairs {both[:8]} are both material pairs and foot pairs "
                         "(init's foot_pairs); give each pair to one of them")
    if "material_solref" in params.fields and "material_solref_scale" in params.fields:
        raise ValueError("PhysicsParams material_solref with material_solref_scale: not supported (material_solref "
                         "replaces the contacts' solref that the scale multiplies; scale the world's material_solref "
                         "instead)")
    if "foot_torsional" in params.fields:
        raise ValueError("PhysicsParams material fields with foot_torsional: not supported (both rewrite the spin "
                         "friction reads)")


def header(m, params, lay):
    """The material #defines and the pair bit table (prepended to the engine text)."""
    off = lambda f: lay[f][0] if f in lay else -1
    bits = np.zeros(max(1, (m.npair + 31) // 32), np.uint64)
    for p in pairs(m, params):
        bits[p >> 5] |= np.uint64(1) << np.uint64(p & 31)
    return (f"#define PW_MSOLREF {off('material_solref')}  // the contact material (forest_engine.material)\n"
            f"#define PW_MSOLIMP {off('material_solimp')}\n#define PW_MFRIC {off('material_friction')}\n"
            + (f"#define PW_MSCALE {off('material_solref_scale')}  // the material contacts' solref scale\n"
               if "material_solref_scale" in lay else "") +
            f"#define MAT_MINMU {'1e-5f' if int(m.opt.cone) == 1 else '0.f'}  // the sliding friction's floor (elliptic)\n"
            f"__device__ const unsigned c_pmat[{len(bits)}] = {{{', '.join(f'{int(b)}u' for b in bits)}}};"
            "  // the material pairs' bits\n"
            "#define PMAT(pr) ((int)((c_pmat[(pr) >> 5] >> ((pr) & 31)) & 1u))\n")


_PO = lambda f: f"({f} >= 0 ? {f} : 0)"
STATE = (
    ("  float com[3], fric;\n",
     "  float com[3], fric;\n  float matmu, matmus;  // the material's friction (forest_engine.material)\n", 3),
    ("  const float *qsm, *qacc0, *con_mu, *efc_aref;  // in Hand\n",
     "  const float *qsm, *qacc0, *con_mu, *efc_aref;  // in Hand\n  float matmu, matmus;  // (forest_engine.material)\n",
     1),
    ("struct Hand {\n  float M[NTRI], qsm[NV], qacc0[NV];\n",
     "struct Hand {\n  float M[NTRI], qsm[NV], qacc0[NV];\n  float matmu, matmus;  // (forest_engine.material)\n", 1),
)
LOAD_AT = "  if (lane == 0) s.dampw = s.pw + (PW_DAMP >= 0 ? PW_DAMP : 0);\n"
LOAD = (LOAD_AT + "  if (lane == 0) {  // the material's friction (forest_engine.material)\n"
        f"    const float* mf = com + (size_t)w * COM_STRIDE + PW_OFF + {_PO('PW_MFRIC')};\n"
        "    s.matmu = fmaxf(mf[0], MAT_MINMU); s.matmus = fmaxf(mf[1], 1e-5f);\n  }\n")
SPLIT_AT = "s.qsm = g.qsm; s.dampw = g.dampw;"
SPLIT = (("  for (int i = lane; i < NV; i += 32) { g.qsm[i] = s.qsm[i]; g.qacc0[i] = s.qacc0[i]; g.dampw[i] = s.dampw[i]; }\n",
          "  for (int i = lane; i < NV; i += 32) { g.qsm[i] = s.qsm[i]; g.qacc0[i] = s.qacc0[i]; g.dampw[i] = s.dampw[i]; }\n"
          "  if (lane == 0) { g.matmu = s.matmu; g.matmus = s.matmus; }  // (forest_engine.material)\n", 1),
         (SPLIT_AT, SPLIT_AT + " s.matmu = g.matmu; s.matmus = g.matmus;", 1))
MU = "PFOOT(pair) ? s.fric : PMU(pair)"
MU_NEW = "PMAT(pair) ? s.matmu : (PFOOT(pair) ? s.fric : PMU(pair))"
MU_CON = "  s.con_mu[c] = PFOOT(pair) ? s.fric : PMU(pair);\n"
POST_A = "    __syncwarp();\n    sort_contacts(s, lane);\n  } else {\n"
POST_ELSE = "  } else {\n"
POST_B = ("#if HAS_DEFER\n  sort_contacts(s, lane);  // (the order of the split forward's, whose k_ccd appends in no fixed "
          "order)\n#endif\n")
POST = ("  for (int c = lane; c < min(s.ncon, MAXCON); c += 32)  // the material pairs' friction (forest_engine.material)\n"
        "    if (PMAT(s.con_pair[c])) s.con_mu[c] = s.matmu;\n  __syncwarp();\n")
KB = "      float k, bb, imp;\n      kbimp(sref, simp, pos, h, &k, &bb, &imp);\n"
KB_NEW = (f"""      if (con && PMAT(s.con_pair[c])) {{  // the world's material impedance (forest_engine.material)
        if (PW_MSOLREF >= 0) sref = s.pw + {_PO('PW_MSOLREF')};
        if (PW_MSOLIMP >= 0) {{
          for (int t = 0; t < 4; t++) fsi[t] = s.pw[{_PO('PW_MSOLIMP')} + t];
          fsi[4] = simp[4];
          simp = fsi;
        }}
      }}
""" + KB)
ADJ_IMP = "  adj_row_impedance(sref, simp, d, "
ADJ_IMP_NEW = (f"""  if (PMAT(pair)) {{  // the world's material impedance (forest_engine.material)
    if (PW_MSOLREF >= 0) sref = s.pw + {_PO('PW_MSOLREF')};
    if (PW_MSOLIMP >= 0) {{
      for (int t = 0; t < 4; t++) fsi[t] = s.pw[{_PO('PW_MSOLIMP')} + t];
      fsi[4] = PSOLIMP(pair)[4];
      simp = fsi;
    }}
  }}
""" + ADJ_IMP)
_SCALE = ("{  // the world's solref scale (forest_engine.material: direct form both entries, standard the time constant)\n"
          f"@  const float sc = s.pw[{_PO('PW_MSCALE')}];\n"
          "@  fsr[0] = RMUL(sc, sref[0]);\n"
          "@  fsr[1] = sref[1] <= 0.f ? RMUL(sc, sref[1]) : sref[1];\n"
          "@  sref = fsr;\n"
          "@}\n")
KB_SCALE = ("      if (con && PMAT(s.con_pair[c])) {  // the world's material impedance (forest_engine.material)\n",
            "      float fsr[2];  // (material_solref_scale)\n"
            "      if (con && PMAT(s.con_pair[c])) {  // the world's material impedance (forest_engine.material)\n"
            "        if (PW_MSCALE >= 0) " + _SCALE.replace("@", "        "))
ADJ_SCALE = ("  if (PMAT(pair)) {  // the world's material impedance (forest_engine.material)\n",
             "  float fsr[2];  // (material_solref_scale)\n"
             "  if (PMAT(pair)) {  // the world's material impedance (forest_engine.material)\n"
             "    if (PW_MSCALE >= 0) " + _SCALE.replace("@", "    "))
PP_SCALE = ("    if (ppm && PW_MSCALE >= 0) {  // d / d s of the scaled solref (forest_engine.material)\n"
            "      const float* o = PSOLREF(pair);\n"
            "      pp[0] = pp[0] * o[0] + (o[1] <= 0.f ? pp[1] * o[1] : 0.f);\n"
            "      pp[1] = 0.f;\n"
            "    }\n")
SUM_SCALE = ("        if (q < 2 && PW_MSOLREF >= 0) s.gpw[",
             "        if (q == 0 && PW_MSCALE >= 0) s.gpw[" + _PO('PW_MSCALE') + "] += v;\n"
             "        else if (q < 2 && PW_MSOLREF >= 0) s.gpw[")
PCALL = "  if (PFOOT(pair) && zone) {  // the foot pair's parameters (world_params)\n"
PCALL_NEW = "  if ((PFOOT(pair) || PMAT(pair)) && zone) {  // the foot / material pair's parameters (world_params)\n"
PP_DECL = "    float pp[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};"
PP_DECL_NEW = PP_DECL + "  bool ppm = false;  // (the lane's contact a material pair: forest_engine.material)"
CB = "      bad = !(adj_contact_one(s, c, pair, slot, zone, cw, dbg"
CB_NEW = "      ppm = PMAT(pair);  // (forest_engine.material)\n" + CB
SUM = "      const float v = -warp_sum(pp[q]);  // (Psi's derivatives are the adjoint's P: the gradient is -P)\n"
SUM_NEW = "      const float v = -warp_sum(ppm ? 0.f : pp[q]);  // (the foot pairs': forest_engine.material)\n"
SUM_MAT = f"""    for (int q = 0; q < 8; q++) {{  // the batch's material-pair terms, in a fixed order (forest_engine.material)
      const float v = -warp_sum(ppm ? pp[q] : 0.f);
      if (lane == 0) {{
        if (q < 2 && PW_MSOLREF >= 0) s.gpw[{_PO('PW_MSOLREF')} + q] += v;
        else if (q >= 2 && q < 6 && PW_MSOLIMP >= 0) s.gpw[{_PO('PW_MSOLIMP')} + q - 2] += v;
        else if (q >= 6 && PW_MFRIC >= 0) s.gpw[{_PO('PW_MFRIC')} + q - 6] += v;
      }}
    }}
"""


def _rep(src, a, b, n, what):
    if src.count(a) != n:
        raise RuntimeError(f"forest material ({what}): anchor found {src.count(a)} times, expected {n}: {a[:80]!r}")
    return src.replace(a, b)


def apply(src, m, params, part):
    """src with the material edits (part "engine": after world_params' foot / partials / foot_torsional edits, before
    the torso fields'; "host": after its com loads and split); unchanged without a material field."""
    if not active(params):
        return src
    n = 1 if part == "engine" else 3
    from nablaengine.features import hooks
    if src.count(LOAD_AT) != n:
        raise RuntimeError(f"material: the com loads' damping pointer found {src.count(LOAD_AT)} times, expected {n}")
    src = hooks.put(src, "world.load", LOAD[len(LOAD_AT):], hooks.rank("world.load", "material.load"), n, "material")
    if part == "host":
        src = hooks.put(src, "split.to_hand", SPLIT[0][1][len(SPLIT[0][0]):], hooks.rank("split.to_hand", "material.mu"),
                        1, "material")
        return hooks.put_inline(src, "split.from_hand.ptr", SPLIT[1][1][len(SPLIT[1][0]):],
                                hooks.rank("split.from_hand.ptr", "material.mu"), 1, "material")
    for (a, b, _), slots in zip(STATE, (("Sim.members", "SimP.members", "Adj.members"), ("SimNT.members",),
                                         ("Hand.members",))):
        src = hooks.put_members(src, slots, b[len(a):], "material.mu")
    fric = "material_friction" in params.fields
    if fric:
        k = src.count(MU) - src.count(MU_CON)
        if k < 1 or src.count(MU_CON) != 1:
            raise RuntimeError(f"forest material: contact friction reads found {k} times")
        src = src.replace(MU_CON, "\0").replace(MU, MU_NEW).replace("\0", MU_CON)
        src = _rep(src, POST_A, POST_A[:-len(POST_ELSE)] + POST + POST_ELSE, 1, "con_mu pass (deferred pairs)")
        src = _rep(src, POST_B, POST_B + POST, 1, "con_mu pass")
        for a in ("PMUS(s.con_pair[c])", "PMUS(s.con_pair[a])"):
            src = src.replace(a, f"(PMAT({a[5:-1]}) ? s.matmus : {a})")
        k = src.count("PMUS(pair) : 0.f")
        if k != 2:
            raise RuntimeError(f"forest material: 'PMUS(pair) : 0.f' found {k} times, expected 2")
        src = src.replace("PMUS(pair) : 0.f", "(PMAT(pair) ? s.matmus : PMUS(pair)) : 0.f")
    src = _rep(src, KB, KB_NEW, 1, "forward impedance")
    src = _rep(src, ADJ_IMP, ADJ_IMP_NEW, 1, "adjoint impedance")
    scale = "material_solref_scale" in params.fields
    if scale:
        src = _rep(src, *KB_SCALE, 1, "forward impedance (scale)")
        src = _rep(src, *ADJ_SCALE, 1, "adjoint impedance (scale)")
    src = _rep(src, PCALL, PCALL_NEW, 1, "partials call")
    src = _rep(src, PP_DECL, PP_DECL_NEW, 1, "pp")
    src = _rep(src, CB, CB_NEW, 1, "lane flag")
    i = src.find(SUM)
    if i < 0 or src.count(SUM) != 1:
        raise RuntimeError("forest material: the foot partials' sum not found")
    j = src.rfind("    for (int q = 0; q < ", 0, i)
    mat = SUM_MAT if not scale else PP_SCALE + _rep(SUM_MAT, *SUM_SCALE, 1, "scale sum")
    return src[:j] + mat + src[j:i] + SUM_NEW + src[i + len(SUM):]
