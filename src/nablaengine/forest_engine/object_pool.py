"""Per-world primitive pool (nablaengine.params field object_pool) in the forest engine's text: a fixed set of collision
geoms on one free body (the object; boxes, capsules, spheres, each slot of a fixed type) whose size, local pose and
on flag are each world's, read from its com row (11 words per slot: size 3, pos 3, quat 4, on 1), in every place the
engine reads those geoms' size or local pose. A build without the field is unchanged. object_size's generalization
(forest_engine.object_size: its text scanner is reused here)."""
import copy
import re

import numpy as np

from nablaengine.forest_engine import object_size as _osz

FIELD = "object_pool"
WORDS = 11


def active(params):
    return bool(params) and FIELD in params.fields


def pool_ids(m, params):
    """The pool geoms' model ids in slot order (PhysicsParams.pool_geoms: names or ids)."""
    import mujoco
    out = []
    for g in params.pool_geoms:
        gid = int(g) if not isinstance(g, str) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, g)
        if not 0 <= gid < m.ngeom:
            raise ValueError(f"PhysicsParams pool_geoms: no geom {g!r}")
        out.append(gid)
    return out


def check(m, params, com_body=None, terrain=None, sole_geoms=()):
    """ValueError where object_pool does not apply to forest model m (module docstring)."""
    if not active(params):
        return
    import mujoco
    from nablaengine.forest_engine import step, midphase
    ids = pool_ids(m, params)
    cg = step.collision_geoms(m)
    types = params.pool_types()
    for g, t, name in zip(ids, types, params.pool_geoms):
        if int(m.geom_type[g]) != t:
            kind = {2: "a sphere", 3: "a capsule", 6: "a box"}[t]
            raise ValueError(f"PhysicsParams pool_geoms {name!r}: pool_size_max's row says {kind}, the geom is MuJoCo "
                             f"type {int(m.geom_type[g])}")
        if g not in cg:
            raise ValueError(f"PhysicsParams pool_geoms {name!r}: in no contact pair")
    idx = [cg.index(g) for g in ids]
    if idx != list(range(idx[0], idx[0] + len(idx))):
        raise ValueError("PhysicsParams pool_geoms: the pool's geoms must be consecutive in the engine's collision-geom "
                         "order (model order among the geoms of contact pairs), in slot order")
    bodies = {int(m.geom_bodyid[g]) for g in ids}
    if len(bodies) != 1:
        raise ValueError(f"PhysicsParams pool_geoms: on {len(bodies)} bodies (one body carries the pool)")
    b = bodies.pop()
    j = int(m.body_jntadr[b])
    if (b < 1 or int(m.body_parentid[b]) != 0 or int(m.body_jntnum[b]) != 1
            or int(m.jnt_type[j]) != int(mujoco.mjtJoint.mjJNT_FREE) or any(int(m.body_parentid[c]) == b
                                                                            for c in range(1, m.nbody))):
        raise ValueError("PhysicsParams object_pool: the pool's body must be a single free body (a free joint, parent "
                         "the world, no child bodies)")
    for p in range(m.npair):
        if (int(m.pair_geom1[p]) in ids or int(m.pair_geom2[p]) in ids) and (m.pair_margin[p] != 0
                                                                              or m.pair_gap[p] != 0):
            raise ValueError("PhysicsParams object_pool: a pool geom's contact pair has a margin or gap (not supported)")
    if midphase.enabled(m):
        raise ValueError("PhysicsParams object_pool: not with the collision mid-phase ($DK_MIDPHASE) yet")
    if "object_size" in params.fields:
        if _osz.size_geom(m, params, com_body) in ids:
            raise ValueError("PhysicsParams object_size and object_pool on the same geom")
    sg = set(sole_geoms or ())
    if sg & set(ids):
        raise ValueError("PhysicsParams object_pool: a pool geom is a sole geom (sole_thickness)")


def resolve(m, params):
    """params with pool_geoms as model ids; params itself without object_pool."""
    if not active(params):
        return params
    import dataclasses
    return dataclasses.replace(params, pool_geoms=tuple(pool_ids(m, params)))


def _extent(t, sz):
    if t == 2:
        return np.full(3, sz[0])
    if t == 3:
        return np.array([sz[0], sz[0], sz[0] + sz[1]])
    return np.asarray(sz, np.float64)


def bound_model(m, params):
    """m, or (object_pool) a copy whose pool geoms have pool_size_max's size, zero position, identity quaternion,
    pool_reach as bounding radius and their largest own box as geom_aabb: the model the build's text and constants
    come from (module docstring). params: resolve()'s."""
    if not active(params):
        return m
    mb = copy.deepcopy(m)
    for g, t, mx, r in zip(pool_ids(m, params), params.pool_types(), params.pool_size_max, params.pool_reach):
        mb.geom_size[g] = mx
        mb.geom_pos[g] = 0.0
        mb.geom_quat[g] = (1.0, 0.0, 0.0, 0.0)
        mb.geom_rbound[g] = r
        mb.geom_aabb[g] = np.concatenate([np.zeros(3), _extent(t, mx)])
    return mb


def defines(m, params, with_size):
    """#defines of the pool: NPOOL, POOL_G0 (its first geom in the engine's geom table), and the reads; with_size:
    object_size is active too (its OSZ_G and osz: GSZ / GIX take both)."""
    from nablaengine.forest_engine import step
    g0 = step.collision_geoms(m).index(pool_ids(m, params)[0])
    o_sz = "(g) == OSZ_G ? osz : " if with_size else ""
    o_ix = "(p) == osz ? OSZ_G : " if with_size else ""
    return (f"#define NPOOL {len(params.pool_geoms)}  // the object pool's slots (forest_engine.object_pool: per world, opl)\n"
            f"#define POOL_G0 {g0}  // its first geom\n"
            f"#define POOL_W {WORDS}  // words per slot: size 3, pos 3, quat 4, on 1\n"
            "#define PSL(g) ((unsigned)((g) - POOL_G0) < (unsigned)NPOOL)  // a pool geom\n"
            "#define PSLOT(g) (opl + POOL_W * ((g) - POOL_G0))  // its slot\n"
            f"#define GSZ(g) ({o_sz}PSL(g) ? PSLOT(g) : c_gsize + 3 * (g))  // a geom's size\n"
            "#define GPOS(g) (PSL(g) ? PSLOT(g) + 3 : c_gpos + 3 * (g))  // its position in the body frame\n"
            "#define GQUAT(g) (PSL(g) ? PSLOT(g) + 6 : c_gquat + 4 * (g))  // its quaternion in the body frame\n"
            "#define PON(g) (!PSL(g) || PSLOT(g)[10] != 0.f)  // it collides\n"
            "#define POOL_RB(t, p) ((t) == 1 ? (p)[0] : (t) == 2 ? (p)[0] + (p)[1] : sqrtf((p)[0] * (p)[0] + (p)[1] * "
            "(p)[1] + (p)[2] * (p)[2]))\n"
            "#define GRB(g) (PSL(g) ? POOL_RB(c_gtype[g], PSLOT(g)) : c_grbound[g])  // its bounding radius\n"
            f"#define GIX(p) ({o_ix}(p) >= opl && (p) < opl + POOL_W * NPOOL ? POOL_G0 + (int)((p) - opl) / POOL_W "
            ": (int)((p) - c_gsize) / 3)  // the geom of a size pointer\n")


_GPOS = re.compile(r"c_gpos \+ 3 \* (\w+(?:\(\w+\))?)")
_GPOS_IX = re.compile(r"c_gpos\[3 \* (\w+) \+ (\w+)\]")
_GQUAT = re.compile(r"c_gquat \+ 4 \* (\w+(?:\(\w+\))?)")
_ARG = "const float* opl, "
_OSZ_DEF = re.compile(r"#define GSZ\(g\) [^\n]*\n#define GIX\(p\) [^\n]*\n")
_PB_HEAD = ("__device__ __forceinline__ bool pair_bound(const S& s, int pr, const float* fn) {\n"
            "  int g1 = PG1(pr), g2 = PG2(pr);\n")
_PB_ON = "  if (!PON(g1) || !PON(g2)) return false;  // (object_pool: an off geom collides with nothing)\n"
_HAND = "  float gx[NGEOMC][3], gq[NGEOMC][4];  // k_pre_a's geom poses, for k_ccd\n"


def _check_left(src):
    code = re.sub(r"//[^\n]*", "", src)
    bad = [mt.group(0) for mt in re.finditer(r"\b(c_gsize|c_gpos|c_gquat)\b[^\n]{0,24}", code)
           if not re.match(r"(c_gsize|c_gpos|c_gquat)\[(\d+|NGEOMC \* \d)\]", mt.group(0))]
    if bad:
        raise RuntimeError(f"object_pool: geom size / pose reads left: {bad[:4]}")


def engine(src, m, params):
    """The final engine text with the pool's per-world geometry (module docstring); unchanged without object_pool."""
    if not active(params):
        return src
    with_size = _osz.active(params)
    if with_size:
        if len(_OSZ_DEF.findall(src)) != 1:
            raise RuntimeError("object_pool: object_size's GSZ / GIX defines not found once")
        src = _OSZ_DEF.sub("", src)
    else:
        if not _osz._GSIZE.findall(src):
            raise RuntimeError("object_pool: no size read in the engine text")
        src = _osz._GSIZE.sub(r"GSZ(\1)", src)
        src = _osz._GWORD.sub(lambda mt: f"GSZ({mt.group(1)})[{mt.group(2) or 0}]", src)
        src = _osz._GINDEX.sub(r"GIX(\1)", src)
    if not _GPOS.findall(src) or not _GQUAT.findall(src):
        raise RuntimeError("object_pool: no geom position / quaternion read in the engine text")
    src = _GPOS.sub(r"GPOS(\1)", src)
    src = _GPOS_IX.sub(r"GPOS(\1)[\2]", src)
    src = _GQUAT.sub(r"GQUAT(\1)", src)
    if src.count(_PB_HEAD) != 1:
        raise RuntimeError("object_pool: pair_bound's head not found once")
    i = src.index(_PB_HEAD) + len(_PB_HEAD)
    j = src.index("\n}\n", i)
    body = src[i:j]
    if body.count("c_grbound[g2]") != 2 or body.count("c_grbound[g1]") != 1:
        raise RuntimeError("object_pool: pair_bound's bounding radii not found")
    body = body.replace("c_grbound[g2]", "GRB(g2)").replace("c_grbound[g1]", "GRB(g1)")
    src = src[:i] + _PB_ON + body + src[j:]
    if "void terrain_box(S& s, int pair, int g, int e) {" in src:
        src = _terrain(src)
    from nablaengine.features import hooks
    if hooks.count(src, "Hand.defer"):
        if src.count(_HAND) != 1:
            raise RuntimeError("object_pool: struct Hand's geom poses found more than once")
        src = hooks.put_members(src, ("Hand.defer",), "  float opl[NPOOL * POOL_W];  // the object pool's slots "
                                "(object_pool)\n", "object_pool.opl")
    from nablaengine.features import threading
    _check_left(src)
    return defines(m, params, with_size) + threading.need(src, "opl")


_TER_HEADS = (("__device__ void terrain_box(S& s, int pair, int g, int e) {\n", "  if (!PON(g)) return;"),
              ("__device__ void terrain_hfield(S& s, int pair, int g, int j, int nbox) {\n", "  if (!PON(g)) return;"),
              ("__device__ __forceinline__ bool slot_near(S& s, int g, int e) {\n", "  if (!PON(g)) return false;"))


def _terrain(src):
    n = src.count("c_grbound[g]")
    if n < 3:
        raise RuntimeError(f"object_pool: the terrain's bounding-radius reads found {n} times")
    src = src.replace("c_grbound[g]", "GRB(g)")
    for head, gate in _TER_HEADS:
        k = src.count(head)
        if k == 0 and "slot_near" in head:
            continue
        if k != 1:
            raise RuntimeError(f"object_pool: terrain function head {head.strip()!r} found {k} times")
        src = src.replace(head, head + gate + "  // (object_pool: an off geom has no terrain contact)\n")
    return src


def host(src, engine_src):
    """The host kernels' text (k_pre_a, k_ccd) with the pool: k_pre_a hands the world's slots to k_ccd through Hand,
    k_ccd reads them (its own size reads, model_hooks.sbb_tape's) and passes them to the functions that take them
    (those of engine_src, engine()'s text)."""
    takes = {name for name, _, (pa, pb), _ in _osz.functions(engine_src) if engine_src.startswith(_ARG, pa)}
    if not takes:
        raise RuntimeError("object_pool: no function takes the pool in the engine text")
    names = takes | _osz._aliases(engine_src, takes) | _osz._aliases(src, takes)
    copy_ = ("  for (int i = lane; i < NGEOMC; i += 32) {\n    for (int t = 0; t < 3; t++) g.gx[i][t] = s.gx[i][t];\n"
             "    for (int t = 0; t < 4; t++) g.gq[i][t] = s.gq[i][t];\n  }\n")
    if "k_ccd" in src:
        from nablaengine.features import hooks
        if src.count(copy_) != 1:
            raise RuntimeError("object_pool: k_pre_a's anchor not found once")
        src = hooks.put(src, "ccd.to_hand", "  for (int i = lane; i < NPOOL * POOL_W; i += 32) g.opl[i] = "
                        "s.pw[PW_OPOOL + i];  // (object_pool)\n", hooks.rank("ccd.to_hand", "object_pool.opl"), 1,
                        "object_pool")
    for name, start, (pa, pb), body in reversed(_osz.functions(src)):
        if body is None:
            continue
        b0 = src[body[0]:body[1]]
        b = b0
        if name == "k_ccd":
            b = _osz._GSIZE.sub(r"GSZ(\1)", b)
            hd = "  Hand& g = work[w];\n"
            if b.count(hd) != 1:
                raise RuntimeError("object_pool: k_ccd's Hand not found once")
            b = b.replace(hd, hd + "  const float* opl = g.opl;  // (object_pool: k_pre_a's)\n")
        elif "GSZ(" in b or "c_gsize" in b or "c_gpos" in b or "c_gquat" in b:
            raise RuntimeError(f"object_pool: host function {name} reads a geom size or pose")
        if "c_gsize" in b or "c_gpos" in b or "c_gquat" in b:
            raise RuntimeError(f"object_pool: host function {name} reads a geom size or pose")
        b = re.sub(r"\b(" + "|".join(map(re.escape, names)) + r")(\s*\()", r"\1\2opl, ", b)
        if b != b0:
            if name != "k_ccd":
                raise RuntimeError(f"object_pool: host function {name} calls the narrowphase")
            src = src[:body[0]] + b + src[body[1]:]
    return src


_Q_POS = "  qrot(Qb, c_hq_pos + 3 * g, t);\n"
_Q_SIZE = re.compile(r"G\.s\[k\] = (c_hq_size\[3 \* g \+ k\]|hsz\[k\]);")
_Q_QUAT = "  qmul(Qb, c_hq_quat + 4 * g, q);\n"
_Q_PAIR = "    const int g1 = c_hp_g[2 * i], g2 = c_hp_g[2 * i + 1];\n"
_Q_SLOT_HEAD = "  float d = 3.4e38f;\n  for (int i = c_hs_start[k]; i < c_hs_start[k + 1]; i++) {\n"
_Q_CULL = "      if (b1 != b2 && hq_dot(e, e) <= rr * rr) {\n"


def queries(src, m, params, geoms, ns="DST_NS"):
    """A distance-query library's text (forest_engine.dist_device.apply's or a library's built on it, after
    object_size.queries) with the pool in its query geoms (geoms: the query geom ids, c_hq_*'s order): a pool geom's
    size, local position and quaternion are the world's slot (s.pw + PW_OPOOL: the query state gets pw as for
    object_size, loaded with the fixtures; ns: the slot-count macro that ends that state's last row); a pair with an
    off geom is skipped, so a slot whose pairs are all off reports no distance: the queries' far convention
    (max_distance, far = 1, no distance gradient), the points at the centre of the slot's first geom and n +z, as the
    terrain query's no-element result, with no gradient (the world body's); a query library's backward surrogate skips such pairs. Its cull keeps the
    bound model's constants (position 0, pool_reach as bounding radius: conservative). Unchanged without the field
    or when no pool geom is a query geom."""
    if not active(params):
        return src
    ids = pool_ids(m, params)
    ps = [ids.index(g) if g in ids else -1 for g in geoms]
    if all(p < 0 for p in ps):
        return src
    for a in (_Q_POS, _Q_QUAT, _Q_PAIR, _Q_SLOT_HEAD):
        if src.count(a) < 1:
            raise RuntimeError(f"object_pool (queries): anchor not found: {a[:60]!r}")
    if len(_Q_SIZE.findall(src)) != 1 or src.count(_Q_POS) != 1 or src.count(_Q_QUAT) != 1:
        raise RuntimeError("object_pool (queries): the geom setup's anchors not found once")
    tab = (f"__device__ const int c_hq_pslot[{len(ps)}] = {{{', '.join(map(str, ps))}}};  // (object_pool: the query "
           "geoms' pool slots, -1 none)\n"
           f"#define HQ_PSL(s, g) (c_hq_pslot[g] >= 0 ? (s).pw + PW_OPOOL + {WORDS} * c_hq_pslot[g] : nullptr)\n"
           f"#define HQ_ON(s, g) (c_hq_pslot[g] < 0 || (s).pw[PW_OPOOL + {WORDS} * c_hq_pslot[g] + 10] != 0.f)\n")
    i = src.index("template <class S>\n__device__ __forceinline__ void ")
    src = src[:i] + tab + src[i:]
    src = src.replace(_Q_POS, "  const float* hpo = HQ_PSL(s, g);  // (object_pool)\n"
                      "  qrot(Qb, hpo ? hpo + 3 : c_hq_pos + 3 * g, t);\n")
    src = _Q_SIZE.sub(lambda mt: f"G.s[k] = hpo ? hpo[k] : {mt.group(1)};", src)
    src = src.replace(_Q_QUAT, "  qmul(Qb, hpo ? hpo + 6 : c_hq_quat + 4 * g, q);\n")
    px = ns[:-len("_NS")].lower() + "_"
    src = src.replace(_Q_SLOT_HEAD, _Q_SLOT_HEAD.split("\n")[0] + "\n  {  // (object_pool: no pair on -> this result)\n"
                      f"    const int g0 = c_hp_g[2 * c_hs_start[k]];\n    HGeom G0;\n    {px}geom(s, g0, G0);\n"
                      "    for (int c = 0; c < 3; c++) { p1[c] = p2[c] = G0.c[c]; n[c] = c == 2 ? 1.f : 0.f; }\n"
                      "    *b1 = *b2 = 0;\n    if (gp) { gp[0] = gp[1] = g0; }\n  }\n"
                      + _Q_SLOT_HEAD.split("\n", 1)[1])
    src = src.replace(_Q_PAIR, _Q_PAIR + "    if (!HQ_ON(s, g1) || !HQ_ON(s, g2)) continue;  // (object_pool: off)\n")
    if _Q_CULL in src:
        src = src.replace(_Q_CULL, "      if (b1 != b2 && HQ_ON(s, g1) && HQ_ON(s, g2) && hq_dot(e, e) <= rr * rr) {"
                          "  // (object_pool: off)\n")
    state = _osz.QUERY_STATE.replace("@NS@", ns)
    if src.count(state) == 1:
        for a in (state, _osz.QUERY_LOAD):
            if src.count(a) != 1:
                raise RuntimeError(f"object_pool (queries): anchor found {src.count(a)} times: {a[:60]!r}")
        src = src.replace(state, state[:-3] + "  float pw[NPARAM];  // the world's parameters (object_pool)\n};\n")
        src = src.replace(_osz.QUERY_LOAD, "  for (int i = lane; i < NPARAM; i += 32) s.pw[i] = com[(size_t)w * "
                          "COM_STRIDE + PW_OFF + i];  // (object_pool)\n" + _osz.QUERY_LOAD)
    return src
