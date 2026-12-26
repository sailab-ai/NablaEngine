"""The engine's built-in features as layout declarations (nablaengine.features): their blocks in every domain, in the
frozen order of the layouts they reproduce (Block.rank). Registered on import; the modules they describe are imported
when a build is allocated, not here."""
from nablaengine.features import Block, Conflict, FeatureSpec, Own, Requirement, Use, register

REFUSED_NI, REFUSED_TECH = "refused-not-implemented", "refused-technical"


def _tw(n):
    if not callable(n):
        return n
    return lambda c: n(c.nq, c.nv, c.ntri, c.mc, c.nefc)


def _tape_field(group, name):
    from nablaengine.forest_engine import tape
    for f in getattr(tape, group):
        if f[0] == name:
            return f
    raise KeyError(name)


def _storage(c, name):
    from nablaengine.forest_engine import tape
    st = tape._storage(c.m)
    if st is None:
        return c.ntri
    return st["nnz_lh" if name == "L_H" else "nnz_lq"]


def _base_tape(name, rank, **kw):
    f = _tape_field("_FIELDS", name)
    width = (lambda c, n=name: _storage(c, n)) if name in ("L_H", "L_Q") else (
        lambda c, f=f: _tw(f[2])(c) if callable(f[2]) else f[2])
    return Block("tape", name, width, define=f[1], rank=rank, **kw)


def _group_tape(group, name, rank, **kw):
    f = _tape_field(group, name)
    return Block("tape", name, lambda c, f=f: _tw(f[2])(c) if callable(f[2]) else f[2], define=f[1], rank=rank, **kw)


def _forest(c):
    return c.forest


def _tendon_spatial(c):
    if not c.forest:
        return False
    from nablaengine.forest_engine import tendon
    return bool(tendon.applies(c.m) and tendon.spatial_build(c.m))


def _tact_width(c):
    from nablaengine.forest_engine import muscle, tendon
    nta = max(len(tendon.actuators(c.m)), 1)
    return (2 + (muscle.NDER if muscle.applies(c.m) else 0)) * nta


def _muscle(c):
    if not c.forest:
        return False
    try:
        from nablaengine.forest_engine import muscle
    except ImportError:
        return False
    return bool(muscle.applies(c.m))


def _noslip(c):
    return c.forest and int(c.m.opt.noslip_iterations) > 0


def _diagexact(c):
    if not c.forest:
        return False
    from nablaengine.forest_engine import diagexact
    return bool(diagexact.enabled(c.m))


def _dx_width(name):
    def w(c):
        from nablaengine.forest_engine import diagexact
        f = next(x for x in diagexact.tape_fields(c.m) if x[0] == name)
        return _tw(f[2])(c)
    return w


def _cr_width(c):
    from nablaengine.forest_engine import contact_refresh
    f = contact_refresh.tape_fields()[0]
    return _tw(f[2])(c)


def _fixtures(c):
    if not c.forest:
        return 0
    from nablaengine.forest_engine import step
    return step.com_words(c.m) - 3


def _bam_tape(c):
    from nablaengine.actuators import bam
    return bam.tape_words(c.nv)


def _bam_tape_text(off, w):
    return (f"#define OFF_BAM {off}  // BAM (bam_hooks): scale, tau[NV], ext[NV], act[NV], cur[NV]\n"
            f"#define BAM_TAPE_WORDS {w}\n")


def _uact_tape(c):
    from nablaengine.forest_engine import actuator_gains
    return actuator_gains.tape_words(c.m, c.params)


def _uact_tape_text(off, w):
    return (f"#define OFF_UACT {off}  // the clamped ctrl per actuator (forest_engine.actuator_gains), UACT_WORDS words\n"
            f"#define UACT_WORDS {w}\n")


def _twit(c):
    if c.forest and c.terrain is None:
        from nablaengine.forest_engine import model_hooks
        return model_hooks.sbb_tape_words() if model_hooks.sbb_tape(c.m) else 0
    if not (c.forest and c.terrain is not None):
        return 0
    from nablaengine.forest_engine import terrain
    return terrain.twit_words(c.m, c.terrain_build(), c.bam)


def _twit_text(off, w):
    from nablaengine.forest_engine import terrain
    return (f"#define OFF_TWIT {off}  // terrain box CCD entries (forest_engine.terrain): a count, then TWIT_N of TWIT_W "
            f"words\n#define TWIT_N {terrain.TWIT_N}\n#define TWIT_W {terrain.TWIT_W}\n")


def _g1_record(c):
    from nablaengine.g1_engine import tape
    return tape.rec_words(c.m, c.mc, c.tkind, c.max_rows, c.motor)


def _objects(c):
    return c.terrain is not None and int(c.terrain.objects) > 0


def _obj_words(c):
    from nablaengine import terrain
    return terrain.OBJ_WORDS * int(c.terrain.objects)


def _vel(c):
    return c.terrain is not None and c.terrain.velocity_words() > 0


def _mat(c):
    return c.terrain is not None and c.terrain.material_words() > 0


def _cspec(attr):
    return lambda c: c.cspec is not None and bool(getattr(c.cspec, attr))


BASE = [
    FeatureSpec("base.com", "the com row's COM offset of the COM-offset body (3 words; read and ignored without one)",
                lambda c: True, (Block("com", "com_offset", 3, rank=0),), engines=("forest", "tree"), builtin=True),
    FeatureSpec("base.gu", "the backward's g_ctrl row: ctrl's cotangent (nu words)",
                lambda c: True, (Block("gu", "ctrl", lambda c: c.nu, rank=0),), engines=("forest", "tree"),
                builtin=True),
    FeatureSpec("base.con", "the contact table per contact: pair, distance, position, normal",
                lambda c: True, (Block("con", "pair", 1, rank=0), Block("con", "dist", 1, rank=1),
                                 Block("con", "pos", 3, rank=2), Block("con", "normal", 3, rank=3)),
                engines=("forest", "tree"), builtin=True),
    FeatureSpec("base.info", "the forward's info words: Newton iterations, contacts, constraint rows, unsupported bits",
                lambda c: True, (Block("info", "niter", 1, rank=0), Block("info", "ncon", 1, rank=1),
                                 Block("info", "nefc", 1, rank=2), Block("info", "unsupported", 1, rank=3),
                                 Block("info_bits", "unsupported_other", 2, at=0, rank=0),
                                 Block("info_bits", "overflow_contacts", 1, at=2, rank=1),
                                 Block("info_bits", "unsupported_bit3", 1, at=3, rank=2),
                                 Block("info_bits", "overflow_rows", 1, at=4, rank=3),
                                 Block("adj_bits", "rows_skipped", 1, at=12, rank=0),
                                 Block("adj_bits", "replay_mismatch", 1, at=13, rank=1),
                                 Block("adj_bits", "nonfinite", 4, at=16, rank=3)),
                engines=("forest", "tree"), builtin=True),
    FeatureSpec("base.tape", "the forward tape's record: header, decisions, contact table, state, accelerations, the "
                "two Cholesky factors (forest_engine.tape)", _forest,
                (_base_tape("hdr", 0), _base_tape("flags", 1), _base_tape("min_nu", 2), _base_tape("reserved", 3),
                 _base_tape("clamp", 4), _base_tape("kvoff", 5), _base_tape("uclamp", 6), _base_tape("zone", 7),
                 _base_tape("con", 8), _base_tape("qpos", 20), _base_tape("qvel", 21), _base_tape("qacc", 23),
                 _base_tape("qacc_adv", 24, pads_to_next=True), _base_tape("L_H", 30, align=32, pads_to_next=True),
                 _base_tape("L_Q", 31, align=32, pads_to_next=True),
                 Block("tape_flags", "unsupported", 5, at=0, rank=0), Block("tape_flags", "refact", 1, at=8, rank=1),
                 Block("tape_flags", "nonconv", 1, at=9, rank=2), Block("tape_flags", "singular", 1, at=10, rank=3),
                 Block("tape_flags", "verify_diff", 1, at=11, rank=4), Block("tape_flags", "lq_tree", 1, at=12, rank=5),
                 Block("tape_flags", "lh_sparse", 1, at=13, rank=6), Block("tape_flags", "h_lowrank", 1, at=14, rank=7),
                 Block("tape_flags", "h_dense", 1, at=15, rank=8)),
                builtin=True),
    FeatureSpec("base.tape_tree", "the tree engine's tape record (g1_engine.tape; not allocated block by block)",
                lambda c: not c.forest, (Block("tape", "record", _g1_record, rank=0),), engines=("tree",),
                builtin=True),
]

FEATURES = [
    FeatureSpec("fixtures", "per fixture group its placement in the com row (translation 3, quaternion 4)",
                lambda c: _fixtures(c) > 0, (Block("com", "fixtures", _fixtures, rank=10),), builtin=True),
    FeatureSpec("terrain.objects", "the terrain build's object slots in the com row (15 words per slot)", _objects,
                (Block("com", "objects", _obj_words, rank=20),), engines=("forest", "tree"), builtin=True),
    FeatureSpec("terrain.object_velocity", "the object slots' motion words in the com row and their cotangents in the "
                "g_ctrl row", _vel, (Block("com", "object_velocity", lambda c: c.terrain.velocity_words(), rank=30),
                                     Block("gu", "object_velocity", lambda c: c.terrain.velocity_words(), rank=30)),
                requires=(Requirement("terrain.objects"),), engines=("forest", "tree"), builtin=True),
    FeatureSpec("terrain.object_material", "the object slots' contact materials in the com row and their cotangents "
                "in the g_ctrl row", _mat,
                (Block("com", "object_material", lambda c: c.terrain.material_words(), rank=40),
                 Block("gu", "object_material", lambda c: c.terrain.material_words(), rank=40)),
                requires=(Requirement("terrain.objects"),), engines=("forest", "tree"), builtin=True),
    FeatureSpec("params", "per-world physics parameters (nablaengine.params): their words in the com row (in "
                "PhysicsParams.fields order), their cotangents and the friction input's in the g_ctrl row",
                lambda c: bool(c.params),
                (Block("com", "params", lambda c: c.params.width(c.nv), rank=50,
                       sub=lambda c: c.params.layout(c.nv)),
                 Block("gu", "params", lambda c: c.params.width(c.nv), rank=10, sub=lambda c: c.params.layout(c.nv)),
                 Block("gu", "friction", 1, rank=20)),
                engines=("forest", "tree"), builtin=True),
    FeatureSpec("bam", "the BAM servo model: its state row (tau, ext, vin0, drop) and its tape block (scale, tau, "
                "ext, act, cur)", lambda c: c.bam is not None,
                (Block("act", "tau", lambda c: c.nv, rank=0, exclusive=True),
                 Block("act", "ext", lambda c: c.nv, rank=1, exclusive=True),
                 Block("act", "vin0", 1, rank=2, exclusive=True), Block("act", "drop", 1, rank=3, exclusive=True),
                 Block("tape", "bam", _bam_tape, align=32, define="OFF_BAM", rank=60, text=_bam_tape_text)),
                owns=(Own("actuator.force_model", "bam"), Own("dof_friction_rows", "bam"), Own("channel.act", "bam")),
                engines=("forest", "tree"), builtin=True),
    FeatureSpec("activation", "general actuators' activation state (MuJoCo's act, na words; not with BAM)",
                lambda c: c.bam is None and _muscle(c),
                (Block("act", "act", lambda c: int(c.m.na), rank=0, exclusive=True),),
                owns=(Own("channel.act", "activation"),), builtin=True),
    FeatureSpec("params.actuator_gains", "per-world actuator gains: with actuator_kp each record's clamped ctrl",
                lambda c: c.forest and c.has_param("actuator_kp"),
                (Block("tape", "uact", _uact_tape, align=32, define="OFF_UACT", rank=70, text=_uact_tape_text),),
                uses=(Use("actuator.force_model", "affine"),), builtin=True),
    FeatureSpec("params.bam_floss", "per-world frictionloss bounds and impedance (dof_frictionloss, "
                "frictionloss_solref / _solimp): the model's friction rows, per world",
                lambda c: c.forest and c.has_param("dof_frictionloss", "frictionloss_solref", "frictionloss_solimp"),
                uses=(Use("dof_friction_rows", "model"),), engines=("forest", "tree"), builtin=True),
    FeatureSpec("motor", "actuator torque-speed limits: the slopes per dof in the tape", lambda c: c.forest and c.motor,
                (_base_tape("mslope", 26, pads_to_next=True),), uses=(Use("actuator.force_model", "affine"),),
                builtin=True),
    FeatureSpec("clamp_implicit2", "DK_CLAMP_IMPLICIT=2: the fading weights per dof in the tape",
                lambda c: c.forest and c.env.get("clamp_implicit") == 2,
                (_base_tape("kvw", 25, pads_to_next=True),), builtin=True),
    FeatureSpec("spatial_text", "spatial tendon / general actuators: their forces and flags (and the muscles' "
                "derivatives) in the tape", _tendon_spatial,
                (Block("tape", "tact", _tact_width, define="OFF_TACT", rank=22),), builtin=True),
    FeatureSpec("contact_refresh", "$DK_CONTACT_REFRESH > 1: the frozen substeps' contact block in the tape",
                lambda c: c.forest and c.env.get("contact_refresh", 1) > 1,
                (Block("tape", "cfz", _cr_width, define="OFF_CFZ", rank=9),), builtin=True),
    FeatureSpec("terrain", "terrain: each contact's terrain element in the tape (and, with a contact-force table, the "
                "element word per contact)", lambda c: bool(c.tkind),
                (_group_tape("_TERRAIN_FIELDS", "telem", 10, when=_forest),
                 Block("con", "element", 1, rank=20, when=_cspec("terrain"))),
                engines=("forest", "tree"), builtin=True),
    FeatureSpec("terrain.box_geoms", "box robot geoms' terrain CCD in k_ccd ($DK_TERRAIN_DEFER_BOX, "
                "forest_engine.terrain.defer_box_geoms): the record's entries of their contacts (a count, then TWIT_N "
                "entries; the block's width rounded up to 32 words is its own)",
                lambda c: c.forest,
                (Block("tape", "twit", _twit, align=32, define="OFF_TWIT", rank=35, text=_twit_text,
                       when=lambda c: _twit(c) > 0),), builtin=True),
    FeatureSpec("terrain.native", "the native heightfield mode: each contact's prism candidate in the tape",
                lambda c: c.forest and c.tkind == "native", (_group_tape("_NATIVE_FIELDS", "taux", 11),),
                builtin=True),
    FeatureSpec("noslip", "MuJoCo's noslip pass: its record block (Newton acceleration, header, statuses, contacts, "
                "forces, chol(M))", _noslip,
                (_group_tape("_NOSLIP_FIELDS", "ns_qn", 40, align=32), _group_tape("_NOSLIP_FIELDS", "ns_hdr", 41),
                 _group_tape("_NOSLIP_FIELDS", "ns_st", 42), _group_tape("_NOSLIP_FIELDS", "ns_con", 43),
                 _group_tape("_NOSLIP_FIELDS", "ns_f", 44), _group_tape("_NOSLIP_FIELDS", "ns_df", 45),
                 _group_tape("_NOSLIP_FIELDS", "ns_jar", 46, pads_to_next=True),
                 _group_tape("_NOSLIP_FIELDS", "L_M", 47, align=32, pads_to_next=True),
                 Block("adj_bits", "noslip", 1, at=14, rank=2),
                 Block("ns_flags", "sweeps", 8, at=0, rank=0), Block("ns_flags", "nonconv", 1, at=8, rank=1),
                 Block("ns_flags", "overflow", 1, at=9, rank=2), Block("ns_flags", "skipped", 1, at=10, rank=3)),
                builtin=True),
    FeatureSpec("diagexact", "mjENBL_DIAGEXACT: the rows' exact inverse weights and chol(M) in the tape", _diagexact,
                (Block("tape", "dx_iw", _dx_width("dx_iw"), align=32, define="OFF_DXIW", rank=50, pads_to_next=True),
                 Block("tape", "dx_LM", _dx_width("dx_LM"), align=32, define="OFF_DXLM", rank=51)),
                builtin=True),
    FeatureSpec("contact_forces", "the contact table's forces (world frame, and the normal force): always on the "
                "forest engine", lambda c: c.forest or bool(c.contact_forces),
                (Block("con", "force", 3, rank=10), Block("con", "force_normal", 1, rank=11)),
                engines=("forest", "tree"), builtin=True),
    FeatureSpec("contact_frame", "the contact frame's first tangent per contact", _cspec("frame"),
                (Block("con", "tangent1", 3, rank=15),), engines=("forest", "tree"), builtin=True),
    FeatureSpec("foot_normal", "the foot side and toe-weight words per contact (foot offsets)", _cspec("foot_split"),
                (Block("con", "foot_side", 1, rank=30), Block("con", "toe_weight", 1, rank=31)), builtin=True),
    FeatureSpec("terrain.sand", "the sand fraction per foot contact", _cspec("foot_sand"),
                (Block("con", "sand_k", 1, rank=40),), builtin=True),
    FeatureSpec("capacity_diag", "the forward's capacity counts: two more info words", lambda c: c.capacity_diag,
                (Block("info", "contacts_found", 1, rank=10), Block("info", "rows_needed", 1, rank=11)),
                builtin=True),
    FeatureSpec("rollout_ext", "a rollout extension (nablaengine.rollout_ext): no layout words (its entries' "
                "arguments are its own arrays)", lambda c: False,
                conflicts=(Conflict("fused", REFUSED_TECH), Conflict("torch", REFUSED_NI)), interfaces=("jax",),
                builtin=True),
]

for _s in BASE + FEATURES:
    register(_s)
