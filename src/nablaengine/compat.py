"""Feature compatibility: one table of the feature combinations the package refuses, allows without verification or
supports, and one check that every entry point runs before it builds anything.

An entry names two or more feature keys (FEATURES: build options, engines, backends, interfaces, environment
switches, model properties); a key "!k" means "without k". check(features, where) raises Incompatible (a ValueError
and a NotImplementedError) naming every refused entry whose keys all hold, with its reason. features() derives the
active keys from an entry point's arguments; a key it cannot derive cheaply (it needs the model's deeper inspection,
a compile-time switch or a call's arguments) is absent from its result, so entries with that key are only documented
here and enforced where their guard points (Entry.guard).

  python -m nablaengine.compat --markdown          the table as docs/compatibility.md
  python -m nablaengine.compat --check FILE        exit 1 unless FILE is the table's current markdown
  python -m nablaengine.compat --check-specs       the features' declarations (nablaengine.features) against the
                                                   table: requirements, conflicts, anchor-type refusals (a report;
                                                   --strict: exit 1 on a finding)

Extensions: register_feature(key, description, derive, hint) adds a key (derive(ctx) -> bool or a detail value, ctx
the features() arguments with m, forest; hint: a PairHint, so that scripts/compat_pairs.py builds and runs the key
with every other key); register_interface(key, description, after, hint) adds an interface (an entry point's
library); register(*entries, after=ID) adds entries (after=ID: right after that entry); amend_feature(key,
description) and amend(entry_id, **fields) change a key's description or an entry's fields. All are validated like the
built-in ones. The modules of the package nablaengine.compat_ext, where an install has it, are add-ons: each one's
register(compat) is called with this module when it is imported (EXTENSIONS lists them).

Pair coverage: scripts/compat_pairs.py builds and runs every pair of derivable keys the table allows and writes
docs/results/compat_pairs.json; verified(a, b) reads a pair's record from it (None where the file or the pair is
missing), and the generated doc has a pair-coverage section from it.
"""
import dataclasses
import os
import re
import sys
import types

REFUSED_NI = "refused-not-implemented"
REFUSED_TECH = "refused-technical"
UNVERIFIED = "unverified-allowed"
SUPPORTED = "supported"
STATUSES = (REFUSED_NI, REFUSED_TECH, UNVERIFIED, SUPPORTED)
NONE_STATED = "none stated"
ENGINES = ("forest", "tree")
BACKENDS = ("cuda", "metal")
INTERFACES = ("jax", "torch", "dist_query", "dyn_query")
DOC = "docs/compatibility.md"


class Incompatible(ValueError, NotImplementedError):
    """A refused feature combination (check()); .entries: the refused Entry objects."""

    def __init__(self, message, entries=()):
        super().__init__(message)
        self.entries = tuple(entries)


@dataclasses.dataclass(frozen=True)
class Feature:
    key: str
    description: str
    derived: bool = True


@dataclasses.dataclass(frozen=True)
class Entry:
    """One feature combination. features: two or more keys ("!k": without k); status: one of STATUSES; reason: why
    (NONE_STATED where the code gives none); message: what the refusal says ({key} is replaced by that key's detail
    value, e.g. the parameter names); guard: "compat" where check() is the guard, else the file (relative to the
    package) that also refuses it; match: a fragment of that file's message; kind: "build" (init / build), "call"
    (step / backward / query arguments), "compile" (nvcc #error) or "model" (the model's own structure); anchor: the
    doc that describes it; group: the section of the generated doc."""
    id: str
    features: tuple
    status: str
    reason: str
    message: str = ""
    guard: str = "compat"
    match: str = ""
    kind: str = "build"
    anchor: str = ""
    group: str = "Other"

    @property
    def refused(self):
        return self.status in (REFUSED_NI, REFUSED_TECH)

    def keys(self):
        """The feature keys without their "!" (the ones the entry reads)."""
        return tuple(k.lstrip("!") for k in self.features)

    def scope(self):
        """{engine, backend, interface}: the values the entry names, "any" where it names none."""
        ks = set(self.keys())
        return {name: ", ".join(v for v in vals if v in ks) or "any"
                for name, vals in (("engine", ENGINES), ("backend", BACKENDS), ("interface", INTERFACES))}

    def applies(self, active):
        """Whether every key holds in active ({key: value}); False when active lacks a key the entry reads."""
        for k in self.features:
            neg = k.startswith("!")
            key = k[1:] if neg else k
            if key not in active:
                return False
            if bool(active[key]) == neg:
                return False
        return True


_F = [
    ("forest", "the forest engine (nablaengine.engines)"),
    ("tree", "the tree (G1-class) engine"),
    ("cuda", "the CUDA backend"),
    ("metal", "the Metal backend (Apple GPUs; torch_ffi is nablaengine.metal.ffi there)"),
    ("jax", "the JAX interface (jax_ffi.init)"),
    ("torch", "the PyTorch interface (torch_ffi.init / build; on Metal metal.ffi.init)"),
    ("dist_query", "the distance query library (dist_query.init / torch_init)"),
    ("dyn_query", "the general dynamics query library (dyn_query.init / torch_init)"),
    ("bam", "the BAM servo model (init(actuator='bam'))"),
    ("activation", "activation states: general actuators or muscles (forest_engine.muscle), no BAM"),
    ("motor", "actuator torque-speed limits (init(actuator=...) / motor_limits=)"),
    ("params", "per-world physics parameters (init(params=...))"),
    ("params.forest_only", "a PhysicsParams field or option the tree engine does not have (value: their names)"),
    ("params.object_size", "PhysicsParams object_size"),
    ("params.object_pool", "PhysicsParams object_pool (a per-world primitive pool on one free body)"),
    ("params.sole_thickness", "PhysicsParams sole_thickness"),
    ("params.foot_offset", "PhysicsParams foot_offset"),
    ("params.actuator_gains", "PhysicsParams actuator_kp or actuator_kv"),
    ("params.dof_armature", "PhysicsParams dof_armature"),
    ("params.bam_friction", "PhysicsParams bam_friction (the BAM friction budget's factor)"),
    ("params.bam_floss", "PhysicsParams dof_frictionloss, frictionloss_solref or frictionloss_solimp (value: their "
                         "names)"),
    ("params.dof_damping", "PhysicsParams dof_damping"),
    ("params.material", "PhysicsParams material_solref, material_solref_scale, material_solimp or material_friction "
                        "(the per-world contact material of PhysicsParams(material_geoms=...))"),
    ("params.bam_unverified", "a PhysicsParams field or option outside the BAM build's verified set (torso_mass, "
                              "torso_inertia, dof_armature, bam_friction, object_pool, sole_thickness, object_size; value: their names)"),
    ("params.invweight0.per_world", "PhysicsParams(invweight0='per_world')"),
    ("params.invweight0.per_world_mass", "PhysicsParams(invweight0='per_world_mass')"),
    ("params.invweight0.any", "PhysicsParams invweight0 other than 'model'"),
    ("terrain", "a terrain build (init(terrain=TerrainConfig(...)))"),
    ("terrain.material", "TerrainConfig.terrain_material"),
    ("terrain.sand", "TerrainConfig.terrain_sand"),
    ("terrain.objects", "TerrainConfig.objects > 0 (object slots)"),
    ("terrain.object_material", "TerrainConfig.object_material"),
    ("terrain.object_velocity", "TerrainConfig.object_velocity"),
    ("terrain.native", "TerrainConfig(mode='native') (the heightfield prisms)"),
    ("terrain.box_geoms", "a box robot geom collides with the terrain"),
    ("contact_forces", "the contact table with forces (contact_forces True / 'last' / 'substeps', or any option below "
                       "that turns it on)"),
    ("contact_forces.substeps", "contact_forces='substeps' (a table per substep)"),
    ("foot_wrench", "init(foot_wrench=...)"),
    ("contact_frame", "init(contact_frame=True)"),
    ("foot_normal", "init(foot_normal=True) (the foot / toe-weight contact words)"),
    ("contact_grad", "init(contact_grad=True) (the contact output's VJP)"),
    ("contact_surrogate", "init(contact_surrogate=True) (the backward's contact-gradient surrogates)"),
    ("noslip_pairs", "init(noslip_pairs=...)"),
    ("capacity_diag", "init(capacity_diag=True)"),
    ("rollout", "init(rollout=True) (the forward-only rollout entries)"),
    ("rollout_ext", "init(rollout=<extension>) (a rollout extension's own kernels and entries: nablaengine.rollout_ext)"),
    ("artifact", "init(artifact=...) (a prebuilt PyTorch artifact)"),
    ("fused", "$DK_FOREST_FUSED=1 (the fused forward)"),
    ("latency", "$DK_FOREST_LATENCY=1 (the latency mode: -DDK_PRE2W=1, -DDK_ADJ_WARPS=2)"),
    ("rollout_seq", "$DK_ROLLOUT_SEQ=1 (a rollout build's split-forward rollout as one launch, k_rollout_seq)"),
    ("profile", "$DK_FOREST_PROFILE=1 (the forward's phase counters)"),
    ("split_cap", "$DK_FOREST_SPLIT_CAP set (k_post's shared-memory capacity)"),
    ("contact_refresh", "$DK_CONTACT_REFRESH > 1 (collision every k-th substep)"),
    ("adj_pool", "$DK_ADJ_POOL other than 0 (the contact geometry's VJP in kernels ahead of k_adjoint)"),
    ("clamp_implicit2", "$DK_CLAMP_IMPLICIT=2"),
    ("noslip", "the model has noslip (opt.noslip_iterations > 0)"),
    ("nv_gt_64", "the model has more than 64 dofs"),
    ("frictionloss", "the model has dof frictionloss rows (dof_frictionloss > 0)"),
    ("spatial_text", "the forest engine's spatial-tendon text (a spatial tendon, or a general actuator)"),
    ("fluid", "the forest engine applies fluid forces (opt.density or opt.viscosity > 0)"),
    ("fixtures", "per-world fixture placements (the model's nablaengine_fixtures text)"),
    ("diagexact", "the constraint rows' exact diagonal (the model's mjENBL_DIAGEXACT flag, or "
                  "PhysicsParams(diagexact=True))"),    ("mimic", "fixed-ratio joint equalities as exact dof couplings (PhysicsParams(mimic=True), forest_engine.mimic)"),
]
_F_DOC = [
    ("elliptic", "the elliptic friction cone"),
    ("condim4", "condim-4 (torsional) contact pairs"),
    ("deferred_pairs", "the split forward's deferred convex pairs (meshes, $DK_DEFER_BOX)"),
    ("margins", "contact margins (pair_margin != 0)"),
    ("midphase", "the collision mid-phase"),
    ("equality", "equality constraints"),
    ("adj_debug", "-DDK_ADJ_DEBUG (a debugging build)"),
    ("dk_profile", "-DDK_PROFILE (a profiling build)"),
    ("integrator.not_implicitfast", "an integrator other than implicitfast"),
    ("multi_tree", "a model of more than one kinematic tree (e.g. a robot and a free object)"),
    ("adj_stage2", "frozen contacts: $DK_ADJ_STAGE=2 (or auto where it picks that stage)"),
    ("env.tree_only", "a tree-engine switch ($DK_TREE_CHOL, $DK_TREE_CHOL_EMIT)"),
    ("env.forest_only_model", "a forest-engine switch read only by the forest text ($DK_DEFER_BOX, $DK_MIDPHASE)"),
    ("reuse_small", "$DK_FOREST_REUSE_SMALL=1"),
    ("rollout_seq_warps", "$DK_ROLLOUT_SEQ_WARPS > 1 (k_rollout_seq's box-pair narrow phase over more warps)"),
    ("tree_chol_newton", "$DK_FOREST_TREE_CHOL=1 taking the Newton factor"),
    ("nv128_sparse_lh", "nv > 64 with the sparse L_H ($DK_NV128_HCHOL other than dense)"),
    ("params.noslip_unverified", "a PhysicsParams field outside forest_engine.noslip.PARAM_FIELDS"),
    ("noslip.foot_pairs_inside", "foot pairs inside the noslip rows (noslip_pairs)"),
    ("params.foot_fields", "the foot parameters (foot_solref, foot_solimp, foot_torsional)"),
    ("params.elliptic_unverified", "a PhysicsParams field or option outside the elliptic cone's verified set "
                                   "(forest_engine.world_params.ELLIPTIC_FIELDS, invweight0 'model'; value: their names)"),
    ("params.foot_torsional", "PhysicsParams foot_torsional"),
    ("params.gravity", "PhysicsParams gravity"),
    ("params.torso_fields", "PhysicsParams torso_mass / torso_inertia"),
    ("params.body_params", "PhysicsParams body_inertial, torso_mass or torso_inertia (per-world body inertials)"),
    ("nb_gt_32", "the model has more than 32 bodies, the world included (forest_engine.nb64)"),
    ("params.body_inertial_com_body", "PhysicsParams body_inertial on the COM-offset body"),
    ("model.iw_mass_target_not_free", "an invweight0='per_world_mass' target (the torso fields' body, body_inertial's "
                                      "bodies) that is not a free-floating single body"),
    ("model.invweight0_limits", "equality, frictionloss, limited tendons, per-geom inverse weights, more than 64 "
                                "bodies or ball joints"),
    ("model.gravcomp_off_com", "gravity compensation applied off the COM"),
    ("model.material_foot_pairs", "a material pair (PhysicsParams material_geoms) that is also a foot pair"),
    ("params.material_solref_with_scale", "PhysicsParams material_solref together with material_solref_scale"),
    ("terrain.object_geom", "the object_size geom is a terrain geom"),
    ("contact_forces.foot_sand", "the contact table's sand word (foot_normal with terrain_sand)"),
    ("model.noslip_unsupported", "elliptic cone, equality, tendons, more than 31 bodies, more than 64 dofs or islands "
                                 "off"),
    ("model.diagexact_unsupported", "for diagexact: condim 6, connect equalities, spatial tendons, more than 31 "
                                    "bodies or 64 dofs, contact margins, per-geom inverse weights, deferred convex "
                                    "pairs"),
    ("model.free_gyro_implicit", "tendon damping or an actuator on a standalone free body's dofs"),
    ("model.velocity_gain", "a general actuator with a velocity-dependent gain"),
    ("model.equality_rows", "equality rows beyond the row reserve (max_rows)"),
    ("model.elliptic_unsupported", "condim 6 (forest) / 4 (tree), anisotropic friction or solreffriction"),
    ("kinematics", "the kinematics outputs of a step / forward / backward call"),
    ("clamp_kv2", "the soft clamp, adjoint variant clamp_kv=2 (a call's argument)"),
    ("cone_mu", "cone_mu / impulse_clip arguments (a call's)"),
    ("g_contacts", "g_contacts argument (a call's)"),
    ("other_variant", "a call with another adjoint variant than init()'s"),
    ("set_terrain.material", "a terrain whose Terrain.material sets element materials or sand"),
    ("elements", "dist_query elements=True"),
    ("com_layout.fixtures", "dyn_query com_layout with per-world fixture placements"),
    ("sensors.per_world_rays", "per-world rays (camera_dr intrinsics, (B, N, 3) rays)"),
    ("sensors.grad", "a sensor gradient (grad other than 'none')"),
    ("sensors.optix", "the OptiX ray backend"),
    ("sensors.appearance", "per-world shading (appearance=)"),
    ("sensors.rgb_seg", "rgb_seg"),
    ("sensors.lidar_smoothed", "('smoothed', sigma) for the LiDAR"),
]
FEATURES = {k: Feature(k, d, True) for k, d in _F}
FEATURES.update({k: Feature(k, d, False) for k, d in _F_DOC})
_DERIVERS = {}


@dataclasses.dataclass(frozen=True)
class PairHint:
    """How scripts/compat_pairs.py turns a registered feature on in a build: models (names of its MODELS that can
    carry it; empty: any), init (jax_ffi.init / torch_ffi.init keyword arguments), env (environment switches), params
    (PhysicsParams fields) and params_kw (PhysicsParams keyword arguments), terrain (TerrainConfig keyword arguments);
    model_property: the key is a property of the model (the models listed have it), no option turns it on; out: the
    key's pairs are enumerated and left out of the runs, with this reason."""
    models: tuple = ()
    init: dict = dataclasses.field(default_factory=dict)
    env: dict = dataclasses.field(default_factory=dict)
    params: tuple = ()
    params_kw: dict = dataclasses.field(default_factory=dict)
    terrain: dict = dataclasses.field(default_factory=dict)
    model_property: bool = False
    out: str = ""


PAIR_HINTS = {}


def register_feature(key, description, derive=None, hint=None):
    """Add a feature key. derive(ctx) -> its value (bool or a detail; ctx: features()' arguments with m and forest);
    None: documented only (entries with it are not enforced by check() at the entry points). hint: a PairHint (needs
    derive): the key joins scripts/compat_pairs.py's pair plan."""
    if key in FEATURES:
        raise ValueError(f"compat: feature {key!r} exists")
    if not re.fullmatch(r"[a-z][a-z0-9_.]*", key):
        raise ValueError(f"compat: feature key {key!r}: lower case letters, digits, '_' and '.'")
    if hint is not None and (derive is None or not isinstance(hint, PairHint)):
        raise ValueError(f"compat: feature {key!r}: a hint is a PairHint of a derived key (derive given)")
    FEATURES[key] = Feature(key, description, derive is not None)
    if derive is not None:
        _DERIVERS[key] = derive
    if hint is not None:
        PAIR_HINTS[key] = hint


def register_interface(key, description, after=None, hint=None):
    """Add an interface key (one of INTERFACES: compat.features(interface=key)), placed right after the key after
    (None: last), in INTERFACES and in the documented key order. hint: a PairHint (e.g. PairHint(out=reason))."""
    global INTERFACES
    if key in FEATURES:
        raise ValueError(f"compat: feature {key!r} exists")
    if not re.fullmatch(r"[a-z][a-z0-9_]*", key):
        raise ValueError(f"compat: interface key {key!r}: lower case letters, digits and '_'")
    if after is not None and after not in INTERFACES:
        raise ValueError(f"compat: interface {key!r}: after {after!r} is not an interface")
    if hint is not None and not isinstance(hint, PairHint):
        raise ValueError(f"compat: interface {key!r}: a hint is a PairHint")
    at = len(INTERFACES) if after is None else INTERFACES.index(after) + 1
    INTERFACES = INTERFACES[:at] + (key,) + INTERFACES[at:]
    items = list(FEATURES.items())
    at = len(items) if after is None else [k for k, _ in items].index(after) + 1
    items.insert(at, (key, Feature(key, description, True)))
    FEATURES.clear()
    FEATURES.update(items)
    if hint is not None:
        PAIR_HINTS[key] = hint


def amend_feature(key, description):
    """Replace an existing key's description."""
    if key not in FEATURES:
        raise ValueError(f"compat: feature {key!r} does not exist")
    FEATURES[key] = dataclasses.replace(FEATURES[key], description=description)


_FWD = "this model goes to the G1 engine; engines.prefer_forest or DK_ENGINE=forest"
_COM = "its gradients are com's cotangent, which the BAM step's VJP does not return"
_ACT0 = "its adjoint has no cotangents for these inputs"
_REFRESH = "its text hooks do not find their anchors in the other feature's text (a build-time assertion)"
_E = []


def _add(group, *rows):
    for r in rows:
        _E.append(Entry(*r[:4], **dict(r[4] if len(r) > 4 else {}), group=group))


_add("Engine routing",
     ("tree+params_forest_only", ("tree", "params.forest_only"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams {params.forest_only}: the forest engine only (this model goes to the G1 engine; route "
                   "it with nablaengine.engines.prefer_forest)", anchor="docs/api.md")),
     ("tree+terrain_material", ("tree", "terrain.material"), REFUSED_NI, NONE_STATED,
      dict(message=f"TerrainConfig.terrain_material: the forest engine only ({_FWD})", anchor="docs/terrain.md")),
     ("tree+object_material", ("tree", "terrain.object_material"), REFUSED_NI, NONE_STATED,
      dict(message=f"TerrainConfig.object_material: the forest engine only ({_FWD})", anchor="docs/terrain.md")),
     ("tree+object_velocity", ("tree", "terrain.object_velocity"), REFUSED_NI, NONE_STATED,
      dict(message=f"TerrainConfig.object_velocity: the forest engine only ({_FWD})", anchor="docs/terrain.md")),
     ("tree+terrain_sand", ("tree", "terrain.sand"), REFUSED_NI, "the sand elements scale the foot offsets",
      dict(message="TerrainConfig.terrain_sand: the forest engine with the foot_offset parameter "
                   "(PhysicsParams((\"foot_offset\", ...)): the sand elements scale its offsets)",
           anchor="docs/terrain.md")),
     ("tree+contact_surrogate", ("tree", "contact_surrogate"), REFUSED_NI, NONE_STATED,
      dict(message="contact_surrogate: the forest engine only (this model goes to the G1 engine)",
           anchor="docs/api.md")),
     ("tree+noslip_pairs", ("tree", "noslip_pairs"), REFUSED_NI, "the tree engine refuses noslip itself (H24b)",
      dict(message="noslip_pairs: the forest engine only (this model goes to the G1 engine)")),
     ("tree+contact_grad", ("tree", "contact_grad"), REFUSED_NI, NONE_STATED,
      dict(message=f"contact_grad: the forest engine only ({_FWD})", anchor="docs/api.md")),
     ("tree+capacity_diag", ("tree", "capacity_diag"), REFUSED_NI, NONE_STATED,
      dict(message=f"capacity_diag: the forest engine only ({_FWD})", anchor="docs/api.md")),
     ("tree+foot_normal", ("tree", "foot_normal"), REFUSED_NI, NONE_STATED,
      dict(message="foot_normal (the foot_split words): the forest engine only (this model goes to the tree engine)",
           guard="g1_engine/contact_forces.py", match="foot_normal (the foot_split words): the forest engine only")),
     ("tree+rollout", ("tree", "rollout"), REFUSED_NI, NONE_STATED,
      dict(message="init(rollout=True): the forest engine only (this model goes to the tree engine; route it with "
                   "nablaengine.engines.prefer_forest or DK_ENGINE=forest)", anchor="docs/api.md")),
     ("tree+fused", ("tree", "fused"), REFUSED_NI, NONE_STATED,
      dict(message="$DK_FOREST_FUSED=1 (the fused forward): the forest engine only (this model goes to the tree "
                   "engine; route it with nablaengine.engines.prefer_forest or DK_ENGINE=forest, or unset it)",
           anchor="docs/configuration.md")),
     ("tree+latency", ("tree", "latency"), SUPPORTED, "a forest-engine switch: the tree engine ignores it",
      dict(anchor="docs/configuration.md")),
     ("tree+profile", ("tree", "profile"), SUPPORTED, "a forest-engine switch: the tree engine ignores it "
      "(jax_ffi.read_profile says so)", dict(anchor="docs/configuration.md")),
     ("tree+split_cap", ("tree", "split_cap"), SUPPORTED, "a forest-engine switch: the tree engine ignores it",
      dict(anchor="docs/configuration.md")),
     ("tree+contact_refresh", ("tree", "contact_refresh"), SUPPORTED,
      "a forest-engine switch: the tree engine ignores it", dict(anchor="docs/configuration.md")),
     ("tree+adj_pool", ("tree", "adj_pool"), SUPPORTED, "a forest-engine switch: the tree engine ignores it",
      dict(anchor="docs/configuration.md")),
     ("forest+tree_switches", ("forest", "env.tree_only"), SUPPORTED, "a tree-engine switch: the forest engine ignores "
      "it", dict(anchor="docs/engines.md")),
     ("tree+forest_switches", ("tree", "env.forest_only_model"), SUPPORTED, "a forest-engine switch: the tree engine "
      "ignores it", dict(anchor="docs/engines.md")),
     ("tree+dist_query", ("tree", "dist_query"), REFUSED_NI, NONE_STATED,
      dict(message="the forest engine's models only")),
     ("tree+dyn_query", ("tree", "dyn_query"), REFUSED_NI, NONE_STATED,
      dict(message="the forest engine's model checks (capability scope 'forest')", guard="engines.py",
           match="def require_forest")),
     )

_add("Actuators: BAM, activation states, torque-speed limits",
     ("tree+bam+terrain", ("tree", "bam", "terrain"), REFUSED_NI, NONE_STATED,
      dict(message=f"actuator='bam' with a terrain build: the forest engine only ({_FWD})", anchor="docs/actuators.md")),
     ("forest+bam+terrain", ("forest", "bam", "terrain"), SUPPORTED, "the forest engine's BAM hooks compose with its "
      "terrain text", dict(anchor="docs/terrain.md")),
     ("forest+bam+terrain_material", ("forest", "bam", "terrain.material"), SUPPORTED, "material edits and BAM hooks "
      "touch different lines and record words", dict(anchor="docs/terrain.md")),
     ("tree+bam+params", ("tree", "bam", "params"), REFUSED_NI, NONE_STATED,
      dict(message=f"actuator='bam' with per-world parameters (params=): the forest engine only ({_FWD})",
           anchor="docs/actuators.md")),
     ("forest+bam+params", ("forest", "bam", "params", "!params.bam_unverified", "!params.bam_floss",
                            "!params.dof_damping", "!params.actuator_gains"), SUPPORTED,
      "torso_mass, torso_inertia, dof_armature and bam_friction (a development check on a Microduck BAM model); object_pool "
      "(scripts/compat_pairs.py, the md_pool scene), sole_thickness and object_size (compat_pairs.py one --model md / "
      "md_box)",
      dict(anchor="docs/actuators.md")),
     ("bam+params_unverified", ("bam", "params.bam_unverified"), REFUSED_NI, "not verified",
      dict(message="PhysicsParams {params.bam_unverified} with the BAM servo model (actuator='bam'): a BAM build takes "
                   "torso_mass, torso_inertia, dof_armature, bam_friction, object_pool, sole_thickness and object_size", anchor="docs/actuators.md")),
     ("bam+params_frictionloss", ("bam", "params.bam_floss"), REFUSED_TECH,
      "BAM owns the servo dofs' friction rows: their bound is BAM's friction budget, rewritten every substep, and "
      "their impedance is BAM's",
      dict(message="PhysicsParams {params.bam_floss} with the BAM servo model (actuator='bam'): use bam_friction, a "
                   "factor on BAM's friction budget", anchor="docs/actuators.md")),
     ("bam+params_damping", ("bam", "params.dof_damping"), REFUSED_TECH,
      "a servo dof's damping is BAM's back-EMF KD plus its viscous friction; the servo force, its current window and "
      "the motor torque read KD as a constant, so a per-world damping would change one without the other",
      dict(message="PhysicsParams dof_damping with the BAM servo model (actuator='bam')", anchor="docs/actuators.md")),
     ("bam+actuator_gains", ("bam", "params.actuator_gains"), REFUSED_NI,
      "BAM's servo gain is its motor model's (kt, R, the error gain, kp_fw), scaled by the supply every substep",
      dict(message="PhysicsParams actuator_kp / actuator_kv: not with the BAM servo model (actuator='bam')",
           guard="forest_engine/actuator_gains.py", match="not with the BAM servo model (actuator='bam')")),
     ("bam_friction+no_bam", ("params.bam_friction", "!bam"), REFUSED_TECH,
      "bam_friction scales the BAM servo model's friction budget",
      dict(message="PhysicsParams bam_friction: a BAM build only (init(actuator='bam'))", anchor="docs/actuators.md")),
     ("tree+bam+contact_forces", ("tree", "bam", "contact_forces"), REFUSED_NI, NONE_STATED,
      dict(message="actuator='bam' is not available with contact_forces on the G1 engine yet",
           anchor="docs/actuators.md")),
     ("forest+bam+contact_forces", ("forest", "bam", "contact_forces", "!contact_forces.substeps", "!foot_wrench",
                                    "!contact_frame"), SUPPORTED, "the forest engine's plain table (True / 'last')",
      dict(anchor="docs/actuators.md")),
     ("bam+contact_substeps", ("bam", "contact_forces.substeps"), SUPPORTED, "verified with the BAM reference (scripts/compat_pairs.py one --model md --options bam,contact_forces.substeps)",
      dict(anchor="docs/actuators.md")),
     ("bam+foot_wrench", ("bam", "foot_wrench"), SUPPORTED, "verified with the BAM reference (scripts/compat_pairs.py one --model md --options bam,foot_wrench)",
      dict(anchor="docs/actuators.md")),
     ("bam+contact_frame", ("bam", "contact_frame"), SUPPORTED, "verified with the BAM reference (scripts/compat_pairs.py one --model md --options bam,contact_frame)",
      dict(anchor="docs/actuators.md")),
     ("bam+clamp_implicit2", ("bam", "clamp_implicit2"), REFUSED_NI, NONE_STATED,
      dict(message="actuator='bam' is not available with DK_CLAMP_IMPLICIT=2 yet", guard="forest_engine/bam_hooks.py",
           match="BAM (bam_hooks): not with DK_CLAMP_IMPLICIT=2", anchor="docs/actuators.md")),
     ("bam+object_velocity", ("bam", "terrain.object_velocity"), REFUSED_TECH, _COM,
      dict(message="TerrainConfig.object_velocity: not with the BAM servo model", anchor="docs/terrain.md")),
     ("bam+object_material", ("bam", "terrain.object_material"), REFUSED_TECH, _COM,
      dict(message="TerrainConfig.object_material: not with the BAM servo model", anchor="docs/terrain.md")),
     ("bam+motor", ("bam", "motor"), REFUSED_NI, NONE_STATED,
      dict(message="actuator: BAM together with torque-speed limits in one build is not supported",
           guard="actuators/__init__.py", match="BAM together with torque-speed limits in one build")),
     ("bam+contact_grad", ("bam", "contact_grad"), REFUSED_TECH,
      "the actuator-state step's VJP takes no contact-output cotangent",
      dict(message="contact_grad: not with the BAM servo model", guard="forest_engine/contact_vjp.py",
           match="contact_grad: not with the BAM servo model")),
     ("bam+contact_surrogate", ("bam", "contact_surrogate"), REFUSED_NI,
      "the actuator-state adjoint does not take the surrogates' cone_mu / impulse_clip",
      dict(message="actuator='bam' is not available with contact_surrogate=True yet", anchor="docs/actuators.md")),
     ("bam+noslip", ("forest", "bam", "noslip"), REFUSED_NI, "not verified",
      dict(message="noslip (opt.noslip_iterations > 0): not with bam", guard="forest_engine/adjoint.py",
           match="(\"bam\", bam)")),
     ("bam+fluid", ("bam", "fluid"), REFUSED_TECH, "the BAM step's second sweep has no fluid term",
      dict(message="fluid forces (forest_engine.fluid): the BAM servo model", guard="forest_engine/fluid.py",
           match="the BAM servo model (its second sweep has no fluid term)")),
     ("forest+bam+deferred_pairs", ("forest", "bam", "deferred_pairs"), REFUSED_NI, NONE_STATED,
      dict(message="BAM on the forest engine: not with the split forward's deferred pairs (meshes, $DK_DEFER_BOX)",
           guard="forest_engine/bam_hooks.py", match="not with the split forward's deferred pairs", kind="model")),
     ("forest+bam+nv_gt_64", ("forest", "bam", "nv_gt_64"), REFUSED_NI, NONE_STATED,
      dict(message="BAM on the forest engine: at most 64 dofs", guard="forest_engine/bam_hooks.py",
           match="BAM on the forest engine: at most 64 dofs", kind="model")),
     ("bam+elliptic", ("bam", "elliptic"), REFUSED_NI, NONE_STATED,
      dict(message="the elliptic friction cone (not with BAM yet)", guard="actuators/bam.py",
           match="the model does not fit the servo model's engine form", kind="model")),
     ("bam+condim4", ("bam", "condim4"), REFUSED_NI, NONE_STATED,
      dict(message="condim-4 contact pairs (not with BAM yet)", guard="actuators/bam.py",
           match="the model does not fit the servo model's engine form", kind="model")),
     ("tree+bam+adj_debug", ("tree", "bam", "adj_debug"), REFUSED_NI, "not implemented",
      dict(message="the DK_ADJ_DEBUG record is not implemented", guard="g1_engine/bam_hooks.py",
           match="the DK_ADJ_DEBUG record is not implemented", kind="compile")),
     ("bam+kinematics", ("bam", "kinematics"), REFUSED_NI, NONE_STATED,
      dict(message="kinematics=True is not available with an actuator state (BAM, activation states) yet",
           guard="jax_ffi.py", match="kinematics=True is not available with an actuator state", kind="call")),
     ("activation+kinematics", ("activation", "kinematics"), REFUSED_NI, NONE_STATED,
      dict(message="kinematics=True is not available with an actuator state (BAM, activation states) yet",
           guard="jax_ffi.py", match="kinematics=True is not available with an actuator state", kind="call")),
     ("bam+clamp_kv2", ("bam", "clamp_kv2"), REFUSED_TECH, "the BAM servo force has no kv",
      dict(message="the soft clamp 2 (clamp_kv=2) is not available with an actuator state", guard="jax_ffi.py",
           match="the soft clamp 2 (clamp_kv=2) is not available with an actuator", kind="call")),
     ("activation+clamp_kv2", ("activation", "clamp_kv2"), REFUSED_NI, "the actuator-state adjoint has no clamp_kv=2 "
      "variant", dict(message="the soft clamp 2 (clamp_kv=2) is not available with an actuator state",
                      guard="jax_ffi.py", match="the soft clamp 2 (clamp_kv=2) is not available with an actuator",
                      kind="call")),
     ("bam+rollout", ("bam", "rollout"), REFUSED_NI, NONE_STATED,
      dict(message="init(rollout=True): not with an actuator state (BAM, activation states)", anchor="docs/api.md")),
     ("activation+rollout", ("activation", "rollout"), REFUSED_NI, NONE_STATED,
      dict(message="init(rollout=True): not with an actuator state (BAM, activation states)", anchor="docs/api.md")),
     ("activation+params", ("activation", "params"), REFUSED_NI, _ACT0,
      dict(message="a model with activation states (general actuators / muscles) is not available with per-world "
                   "parameters (params=) yet", anchor="docs/equality.md")),
     ("activation+contact_grad", ("activation", "contact_grad"), REFUSED_NI, _ACT0,
      dict(message="a model with activation states (general actuators / muscles) is not available with "
                   "contact_grad=True yet", anchor="docs/equality.md")),
     ("activation+contact_surrogate", ("activation", "contact_surrogate"), REFUSED_NI, _ACT0,
      dict(message="a model with activation states (general actuators / muscles) is not available with "
                   "contact_surrogate=True yet", anchor="docs/equality.md")),
     ("activation+object_velocity", ("activation", "terrain.object_velocity"), REFUSED_NI, _ACT0,
      dict(message="a model with activation states (general actuators / muscles) is not available with "
                   "TerrainConfig.object_velocity yet", anchor="docs/equality.md")),
     ("activation+object_material", ("activation", "terrain.object_material"), REFUSED_NI, _ACT0,
      dict(message="a model with activation states (general actuators / muscles) is not available with "
                   "TerrainConfig.object_material yet", anchor="docs/equality.md")),
     ("metal+activation", ("metal", "activation"), REFUSED_NI, "their state rows are not wired on Metal",
      dict(message="models with activation states (general actuators / muscles) are not available on Metal yet",
           anchor="docs/equality.md")),
     ("motor+clamp_implicit2", ("motor", "clamp_implicit2"), REFUSED_TECH,
      "its fading weights use the jnt_actfrcrange bound",
      dict(message="motor limits with DK_CLAMP_IMPLICIT=2: not supported", guard="g1_engine/motor_hooks.py",
           match="motor limits with DK_CLAMP_IMPLICIT=2: not supported")),
     ("motor+actuator_gains", ("motor", "params.actuator_gains"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams actuator_kp / actuator_kv: not with actuator torque-speed limits (actuator= / "
                   "motor_limits=) yet", guard="forest_engine/actuator_gains.py",
           match="not with actuator torque-speed limits (actuator= / motor_limits=) yet")),
     ("motor+noslip", ("forest", "motor", "noslip"), REFUSED_NI, "not verified",
      dict(message="noslip (opt.noslip_iterations > 0): not with motor", guard="forest_engine/adjoint.py",
           match="(\"motor\", motor)")),
     ("dist_query+activation", ("dist_query", "activation"), REFUSED_NI, NONE_STATED,
      dict(message="not with an actuator model (activation states) yet")),
     )

_add("Terrain",
     ("terrain_native+box_geoms", ("terrain.native", "terrain.box_geoms"), REFUSED_TECH,
      "the native mode's prisms collide spheres and capsules",
      dict(message="box robot geoms against the terrain: the analytic heightfield mode only (TerrainConfig("
                   "mode='analytic'))", guard="forest_engine/terrain.py",
           match="box robot geoms against the terrain: the analytic heightfield mode only", anchor="docs/terrain.md")),
     ("object_velocity+no_objects", ("terrain.object_velocity", "!terrain.objects"), REFUSED_TECH,
      "the velocities are the object slots'", dict(message="TerrainConfig.object_velocity: needs object slots "
                                                   "(objects > 0)", guard="terrain.py", match="needs object slots")),
     ("object_material+no_objects", ("terrain.object_material", "!terrain.objects"), REFUSED_TECH,
      "the materials are the object slots'", dict(message="TerrainConfig.object_material: needs object slots "
                                                  "(objects > 0)", guard="terrain.py", match="needs object slots")),
     ("terrain_sand+no_foot_offset", ("terrain.sand", "!params.foot_offset"), REFUSED_TECH,
      "the sand elements scale the foot offsets",
      dict(message="TerrainConfig.terrain_sand: the forest engine with the foot_offset parameter "
                   "(PhysicsParams((\"foot_offset\", ...)): the sand elements scale its offsets)",
           anchor="docs/terrain.md")),
     ("contact_surrogate+object_material", ("contact_surrogate", "terrain.object_material"), REFUSED_NI, NONE_STATED,
      dict(message="contact_surrogate: not with TerrainConfig.object_material", anchor="docs/terrain.md")),
     ("contact_surrogate+object_velocity", ("contact_surrogate", "terrain.object_velocity"), REFUSED_TECH,
      "the surrogate's contact VJP has no slot velocity",
      dict(message="contact_surrogate: not with TerrainConfig.object_velocity", anchor="docs/terrain.md")),
     ("contact_surrogate+terrain", ("forest", "contact_surrogate", "terrain"), REFUSED_NI,
      "the surrogate backward gives non-finite gradients on a terrain, and its text hooks collide with the material "
      "and native terrain text",
      dict(message="contact_surrogate: not with a terrain build (terrain=) yet", anchor="docs/terrain.md")),
     ("object_size+terrain_native", ("params.object_size", "terrain.native"), REFUSED_NI,
      "object_size's gradient hooks do not find the VJP call of the native terrain text",
      dict(message="PhysicsParams object_size: not with the native terrain mode (TerrainConfig(mode='native')) yet",
           anchor="docs/terrain.md")),
     ("terrain_material+condim4", ("terrain.material", "condim4"), REFUSED_NI, NONE_STATED,
      dict(message="TerrainConfig.terrain_material: not with condim-4 (torsional) contact pairs",
           guard="forest_engine/terrain.py", match="not with condim-4 (torsional) contact pairs", kind="model")),
     ("object_material+condim4", ("terrain.object_material", "condim4"), REFUSED_NI, NONE_STATED,
      dict(message="TerrainConfig.object_material: not with condim-4 (torsional) contact pairs",
           guard="forest_engine/terrain.py", match="not with condim-4 (torsional) contact pairs", kind="model")),
     ("terrain_material+elliptic", ("terrain.material", "elliptic"), REFUSED_NI, NONE_STATED,
      dict(message="TerrainConfig.terrain_material: the pyramidal cone only", guard="forest_engine/terrain.py",
           match="the pyramidal cone only", kind="model")),
     ("object_material+elliptic", ("terrain.object_material", "elliptic"), REFUSED_NI, NONE_STATED,
      dict(message="TerrainConfig.object_material: the pyramidal cone only", guard="forest_engine/terrain.py",
           match="the pyramidal cone only", kind="model")),
     ("tree+condim4+terrain", ("tree", "condim4", "terrain"), REFUSED_NI, NONE_STATED,
      dict(message="condim-4 contacts in a terrain build: not supported yet", guard="g1_engine/condim4.py",
           match="condim-4 contacts in a terrain build: not supported yet", kind="model")),
     ("noslip+terrain", ("forest", "noslip", "terrain"), REFUSED_NI, "not verified",
      dict(message="noslip (opt.noslip_iterations > 0): not with terrain", guard="forest_engine/adjoint.py",
           match="(\"terrain\", terrain)")),
     ("margins+terrain", ("margins", "terrain"), REFUSED_NI, NONE_STATED,
      dict(message="contact margins (pair_margin != 0): not with a terrain build", guard="forest_engine/margin.py",
           match="contact margins (pair_margin != 0): not with", kind="model")),
     ("contact_refresh+terrain", ("forest", "contact_refresh", "terrain"), REFUSED_NI, "not implemented",
      dict(message="$DK_CONTACT_REFRESH: not with terrain", guard="forest_engine/contact_refresh.py",
           match="(\"terrain\", terrain is not None)", anchor="docs/configuration.md")),
     ("sole_thickness+terrain", ("params.sole_thickness", "terrain"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams sole_thickness: not in a terrain build yet", guard="forest_engine/body_params.py",
           match="PhysicsParams sole_thickness: not in a terrain build yet")),
     ("object_size+terrain_object_geom", ("params.object_size", "terrain.object_geom"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams object_size: the object geom against the terrain is not supported",
           guard="forest_engine/object_size.py", match="the object geom against the terrain is not supported",
           kind="model")),
     ("foot_sand+no_foot_normal", ("contact_forces.foot_sand", "!foot_normal"), REFUSED_TECH,
      "the sand word belongs to the foot split", dict(message="foot_sand: needs foot_split (foot_normal) in a terrain "
                                                      "build", guard="g1_engine/contact_forces.py",
                                                      match="foot_sand: needs foot_split (foot_normal)")),
     ("set_terrain_material+no_terrain_material", ("set_terrain.material", "!terrain.material"), REFUSED_TECH,
      "the build has no element materials",
      dict(message="Terrain.material sets element materials: the build needs TerrainConfig(terrain_material=True)",
           guard="jax_ffi.py", match="Terrain.material sets element materials", kind="call")),
     ("dist_query+terrain+params", ("dist_query", "terrain", "params"), REFUSED_NI,
      "as the engine's object_size against the terrain",
      dict(message="per-world parameters (params=) with a terrain build (terrain=) are not "
                   "supported")),
     ("dist_query+terrain_sand", ("dist_query", "terrain.sand"), REFUSED_NI, NONE_STATED,
      dict(message="TerrainConfig.terrain_sand is not supported in this build")),
     ("elements+no_terrain", ("elements", "!terrain"), REFUSED_TECH, "the elements are the terrain's",
      dict(message="elements=True needs a terrain build", guard="dist_query.py",
           match="elements=True needs a terrain build", kind="call")),
     ("metal+terrain+other_variant", ("metal", "terrain", "other_variant"), REFUSED_NI, NONE_STATED,
      dict(message="another adjoint variant than init()'s in a terrain build", guard="metal/ffi.py",
           match="another adjoint variant than init()'s in a terrain build", kind="call", anchor="docs/api_torch.md")),
     ("forest+contact_forces+terrain", ("forest", "contact_forces", "terrain"), SUPPORTED,
      "the forest terrain build writes the element word", dict(anchor="docs/api.md")),
     ("forest+terrain+multi_tree", ("forest", "terrain", "multi_tree"), SUPPORTED,
      "the G1 and a free box, analytic mode, object slots: contact sets and qvel against MuJoCo Warp per contact class, "
      "VJP against float64 MuJoCo C", dict(anchor="docs/terrain.md")),
     ("multi_tree+terrain_native", ("multi_tree", "terrain.native"), UNVERIFIED,
      "not measured (free spheres / capsules on native heightfield prisms); box geoms are refused "
      "(terrain_native+box_geoms)", dict(anchor="docs/terrain.md")),
     ("multi_tree+object_velocity", ("multi_tree", "terrain.object_velocity"), UNVERIFIED,
      "moving slots against a free object not measured", dict(anchor="docs/terrain.md")),
     ("forest+terrain+nv_gt_64", ("forest", "terrain", "nv_gt_64"), UNVERIFIED,
      "not run (the nv > 64 text with the terrain hooks; e.g. a G1 with Dex3 hands and two free objects)",
      dict(anchor="docs/terrain.md")),
     )

_add("Per-world parameters",
     ("tree+params+elliptic", ("tree", "params", "elliptic"), REFUSED_NI, NONE_STATED,
      dict(message="per-world physics parameters with the elliptic friction cone: not supported yet",
           guard="g1_engine/world_params.py", match="with the elliptic friction cone: not supported yet",
           kind="model")),
     ("forest+params_unverified+elliptic", ("forest", "params.elliptic_unverified", "elliptic"), REFUSED_NI,
      "not verified",
      dict(message="PhysicsParams {params.elliptic_unverified} with the elliptic friction cone: not supported yet",
           guard="forest_engine/world_params.py", match="friction cone: not supported yet (the elliptic cone takes",
           kind="model", anchor="docs/api.md")),
     ("forest+params+elliptic", ("forest", "params", "elliptic", "!params.elliptic_unverified"), SUPPORTED,
      "the fields of forest_engine.world_params.ELLIPTIC_FIELDS: forward against MuJoCo Warp (batched model fields) and "
      "MuJoCo C, gradients against MuJoCo C central differences (a development check: Allegro + cube and a synthetic "
      "scene)", dict(anchor="docs/api.md")),
     ("material+terrain", ("params.material", "terrain"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams material fields: not in a terrain build", anchor="docs/api.md")),
     ("material+contact_surrogate", ("params.material", "contact_surrogate"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams material fields: not with contact_surrogate", anchor="docs/api.md")),
     ("material+contact_grad", ("params.material", "contact_grad"), SUPPORTED,
      "the material pairs' forces and parameter partials in the contact VJP (a development check, synthetic scene)", dict(anchor="docs/api.md")),
     ("material+bam", ("params.material", "bam"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams material fields: not with the BAM servo model", anchor="docs/api.md")),
     ("material+metal", ("params.material", "metal"), REFUSED_NI, "not translated or run on Apple GPUs",
      dict(message="PhysicsParams material fields: not on the Metal backend", anchor="docs/api.md")),
     ("material+dist_query", ("params.material", "dist_query"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams material fields: not in the query libraries", anchor="docs/api.md")),
     ("material+foot_torsional", ("params.material", "params.foot_torsional"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams material fields with foot_torsional: not supported",
           guard="forest_engine/material.py", match="material fields with foot_torsional: not supported",
           kind="model")),
     ("material+solref_with_scale", ("params.material", "params.material_solref_with_scale"), REFUSED_TECH,
      "material_solref replaces the contacts' own solref, which the scale multiplies (scale the world's "
      "material_solref instead)",
      dict(message="PhysicsParams material_solref with material_solref_scale: not supported",
           guard="forest_engine/material.py", match="material_solref with material_solref_scale: not supported",
           anchor="docs/api.md")),
     ("material+foot_pairs", ("params.material", "model.material_foot_pairs"), REFUSED_TECH,
      "the friction input and the foot fields act on the foot pairs",
      dict(message="PhysicsParams material fields: a pair both a material pair and a foot pair",
           guard="forest_engine/material.py", match="are both material pairs and foot pairs", kind="model")),
     ("noslip+params_unverified", ("noslip", "params.noslip_unverified"), REFUSED_NI,
      "their lam1 terms of the second pass are missing",
      dict(message="noslip: PhysicsParams ... not supported", guard="forest_engine/noslip.py",
           match="PARAM_FIELDS", kind="model")),
     ("noslip+foot_params_inside", ("noslip", "params.foot_fields", "noslip.foot_pairs_inside"), REFUSED_TECH,
      "the parameter partials are the main pass's alone",
      dict(message="the foot parameters need the foot pairs outside the noslip rows", guard="forest_engine/noslip.py",
           match="outside the noslip rows", kind="model")),
     ("noslip+surrogate+params", ("forest", "noslip", "contact_surrogate", "params"), REFUSED_NI, "not verified",
      dict(message="noslip (opt.noslip_iterations > 0): not with surrogate with params",
           guard="forest_engine/adjoint.py", match="surrogate with params")),
     ("foot_offset+contact_surrogate", ("params.foot_offset", "contact_surrogate"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams foot_offset: not with contact_surrogate", guard="forest_engine/foot_offset.py",
           match="PhysicsParams foot_offset: not with contact_surrogate")),
     ("foot_offset+noslip", ("params.foot_offset", "noslip"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams foot_offset: not with the noslip pass (opt.noslip_iterations > 0)",
           guard="forest_engine/foot_offset.py", match="PhysicsParams foot_offset: not with the noslip pass")),
     ("forest+foot_normal+no_foot_offset", ("forest", "foot_normal", "!params.foot_offset"), REFUSED_TECH,
      "its feet, heel / toe line and axis define the split",
      dict(message="foot_normal: needs the foot_offset parameter in the build (PhysicsParams)", anchor="docs/api.md")),
     ("forest+nb_gt_32+body_params", ("forest", "nb_gt_32", "params.body_params"), SUPPORTED,
      "per-world body inertials on the more-than-32-body text (scripts/forest/body_params_check.py --box2: a params "
      "build against the variants' own builds, parameter gradients against float64 MuJoCo C central differences)",
      dict(anchor="docs/api.md")),
     ("object_pool+terrain", ("params.object_pool", "terrain"), SUPPORTED,
      "the pool's geoms against static object slots and terrain boxes (scripts/forest/object_pool_check.py --slots: "
      "bitwise the per-object builds)", dict(anchor="docs/api.md")),
     ("object_pool+contact_grad", ("params.object_pool", "contact_grad"), SUPPORTED,
      "the contact output's VJP with the pool's geoms (scripts/forest/object_pool_check.py run --contact-grad: "
      "bitwise the per-object builds)", dict(anchor="docs/api.md")),
     ("object_pool+material", ("params.object_pool", "terrain.material"), REFUSED_NI, "not verified with the pool",
      dict(message="PhysicsParams object_pool: not with TerrainConfig.terrain_material yet", anchor="docs/api.md")),
     ("object_pool+sand", ("params.object_pool", "terrain.sand"), REFUSED_NI, "not verified with the pool",
      dict(message="PhysicsParams object_pool: not with TerrainConfig.terrain_sand yet", anchor="docs/api.md")),
     ("object_pool+object_velocity", ("params.object_pool", "terrain.object_velocity"), REFUSED_NI, "not verified with the pool",
      dict(message="PhysicsParams object_pool: not with TerrainConfig.object_velocity yet", anchor="docs/api.md")),
     ("object_pool+object_material", ("params.object_pool", "terrain.object_material"), REFUSED_NI, "not verified with the pool",
      dict(message="PhysicsParams object_pool: not with TerrainConfig.object_material yet", anchor="docs/api.md")),
     ("object_pool+native", ("params.object_pool", "terrain.native"), REFUSED_NI, "not verified with the pool",
      dict(message="PhysicsParams object_pool: not with TerrainConfig(mode='native') yet", anchor="docs/api.md")),
     ("object_pool+midphase", ("params.object_pool", "midphase"), REFUSED_TECH,
      "the mid-phase's node spheres are fixed in a geom's frame from the model's geom positions",
      dict(message="PhysicsParams object_pool: not with the collision mid-phase",
           guard="forest_engine/object_pool.py", match="not with the collision mid-phase", kind="model",
           anchor="docs/api.md")),
     ("object_pool+metal", ("params.object_pool", "metal"), REFUSED_NI, "not verified on Metal",
      dict(message="PhysicsParams object_pool: not on the Metal backend yet", anchor="docs/api.md")),
     ("object_pool+contact_surrogate", ("params.object_pool", "contact_surrogate"), REFUSED_NI, "not verified",
      dict(message="PhysicsParams object_pool: not with contact_surrogate yet", anchor="docs/api.md")),
     ("object_pool+noslip", ("params.object_pool", "noslip"), REFUSED_NI, "not verified",
      dict(message="PhysicsParams object_pool: not with the noslip pass yet", anchor="docs/api.md")),
     ("sole_thickness+midphase", ("params.sole_thickness", "midphase"), REFUSED_TECH,
      "its bounds are the model's geom positions",
      dict(message="PhysicsParams sole_thickness: not with the collision mid-phase",
           guard="forest_engine/body_params.py", match="PhysicsParams sole_thickness: not with the collision mid-phase",
           kind="model")),
     ("invweight0_per_world+contact_surrogate", ("params.invweight0.per_world", "contact_surrogate"), REFUSED_TECH,
      "the invweight0 derivative takes the exact rows' active set, the surrogates relax it",
      dict(message="PhysicsParams invweight0='per_world' with contact_surrogate: not supported",
           guard="forest_engine/body_params.py", match="invweight0='per_world' with contact_surrogate")),
     ("invweight0_per_world+model_limits", ("params.invweight0.per_world", "model.invweight0_limits"), REFUSED_NI,
      "partly stated (e.g. frictionloss rows' invweight0 path has no gradient yet)",
      dict(message="PhysicsParams invweight0='per_world': not with equality constraints / frictionloss / limited "
                   "tendons / per-geom inverse weights / more than 64 bodies / ball joints",
           guard="forest_engine/body_params.py", match="invweight0='per_world': not with equality", kind="model")),
     ("invweight0_per_world_mass+dof_armature", ("params.invweight0.per_world_mass", "params.dof_armature"),
      REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams invweight0='per_world_mass': not with dof_armature (use 'per_world')",
           guard="forest_engine/body_params.py", match="not with dof_armature (use 'per_world')")),
     ("invweight0_per_world_mass+target_not_free", ("params.invweight0.per_world_mass",
                                                    "model.iw_mass_target_not_free"), REFUSED_TECH,
      "1 / m is a body's exact inverse weight only for a free-floating single body",
      dict(message="PhysicsParams invweight0='per_world_mass': a target is not a free-floating single body (free "
                   "joint, parent the world, no child bodies, zero armature); use invweight0='per_world'",
           guard="forest_engine/body_params.py", match="is not a free-floating single body", kind="model")),
     ("nv_gt_64+dof_armature", ("forest", "nv_gt_64", "params.dof_armature"), REFUSED_NI,
      "the more-than-64-dof text hooks do not find the mass-matrix rows dof_armature edits",
      dict(message="PhysicsParams dof_armature: not with more than 64 dofs (forest_engine.nv128) yet")),
     ("body_inertial_com_body+torso_fields", ("params.body_inertial_com_body", "params.torso_fields"), REFUSED_TECH,
      "the torso fields write the same body",
      dict(message="PhysicsParams body_inertial: the COM-offset body is also the torso fields' body",
           guard="forest_engine/body_params.py", match="is also the torso fields' body", kind="model")),
     ("gravity+gravcomp_off_com", ("params.gravity", "model.gravcomp_off_com"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams gravity: not with gravcomp applied off the COM", guard="forest_engine/world_forces.py",
           match="not with gravcomp applied off the COM", kind="model")),
     ("foot_torsional+no_condim4", ("params.foot_torsional", "!condim4"), REFUSED_TECH,
      "the torsional friction is a condim-4 pair's",
      dict(message="PhysicsParams foot_torsional: the foot pairs have no condim-4 pair",
           guard="forest_engine/world_params.py", match="the foot pairs have no condim-4 pair", kind="model")),
     ("dist_query+sole_thickness", ("dist_query", "params.sole_thickness"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams sole_thickness / invweight0='per_world' are not supported "
                   "in this build yet")),
     ("dist_query+invweight0", ("dist_query", "params.invweight0.any"), REFUSED_NI, NONE_STATED,
      dict(message="PhysicsParams sole_thickness / invweight0='per_world' are not supported "
                   "in this build yet")),
     ("dyn_query+fixtures", ("dyn_query", "fixtures"), REFUSED_NI, NONE_STATED,
      dict(message="models with per-world fixture placements are not supported")),
     ("dyn_query+com_layout_fixtures", ("dyn_query", "com_layout.fixtures"), REFUSED_NI, NONE_STATED,
      dict(message="com_layout with per-world fixture placements is not supported",
           guard="dyn_query.py", match="com_layout with per-world fixture placements is not supported", kind="call")),
     ("fixtures+kinematics", ("fixtures", "kinematics"), REFUSED_NI, NONE_STATED,
      dict(message="the kinematics outputs of a model with per-world fixture placements are not available",
           guard="jax_ffi.py", match="the kinematics outputs of a model with per-world fixture placements",
           kind="call")),
     )

_add("Backends and interfaces",
     ("metal+jax", ("metal", "jax"), REFUSED_TECH, "JAX has no Apple GPU backend",
      dict(message="JAX is not supported on Apple GPUs; use nablaengine.torch_ffi (an ImportError)", guard="jax_ffi.py",
           match="JAX is not supported on Apple GPUs")),
     ("metal+rollout", ("metal", "rollout"), REFUSED_NI, NONE_STATED,
      dict(message="the Metal init() has no rollout argument (a TypeError)", guard="metal/ffi.py",
           match="foot_normal=False, capacity_diag=False, clamp_kv=0")),
     ("metal+artifact", ("metal", "artifact"), REFUSED_TECH, "the Metal build is made from the model",
      dict(message="no artifacts (the build is made from the model)")),
     ("metal+latency", ("forest", "metal", "latency"), REFUSED_TECH, "one SIMD group per world on Metal",
      dict(message="the forest engine's two-warp modes (DK_PRE2W, DK_ADJ_WARPS 2): one SIMD group per world on Metal",
           guard="metal/to_metal.py", match="one SIMD group per world on Metal", anchor="docs/configuration.md")),
     ("metal+dist_query", ("metal", "dist_query"), REFUSED_NI, "the Metal backend has no query library",
      dict(message="the CUDA backend only")),
     ("metal+dyn_query", ("metal", "dyn_query"), REFUSED_NI, "the Metal backend has no query library",
      dict(message="the CUDA backend only")),
     ("metal+contact_refresh", ("metal", "contact_refresh"), UNVERIFIED,
      "the CUDA source with the refresh edits is translated; not run on Apple GPUs",
      dict(anchor="docs/configuration.md")),
     )

_add("Forward modes and switches",
     ("fused+latency", ("fused", "latency"), REFUSED_TECH, "the latency mode is the split forward's",
      dict(message="$DK_FOREST_FUSED=1 (the fused forward): not with $DK_FOREST_LATENCY=1 (the split forward's latency "
                   "mode); set one of them", anchor="docs/configuration.md")),
     ("fused+noslip", ("fused", "noslip"), REFUSED_TECH, "the fused forward does not run the noslip pass",
      dict(message="$DK_FOREST_FUSED=1 (the fused forward): not with noslip (opt.noslip_iterations > 0); unset it",
           anchor="docs/configuration.md")),
     ("fused+noslip_pairs", ("fused", "noslip_pairs"), REFUSED_TECH, "the fused forward does not run the noslip pass",
      dict(message="$DK_FOREST_FUSED=1 (the fused forward): not with noslip_pairs; unset it",
           anchor="docs/configuration.md")),
     ("fused+nv_gt_64", ("fused", "nv_gt_64"), REFUSED_TECH, "forest_engine.nv128 builds the split forward only",
      dict(message="$DK_FOREST_FUSED=1 (the fused forward): at most 64 dofs; unset it",
           anchor="docs/configuration.md")),
     ("fused+split_cap", ("fused", "split_cap"), REFUSED_TECH, "the split capacity is k_post's; the fused forward has "
      "no k_post", dict(message="$DK_FOREST_SPLIT_CAP: not with $DK_FOREST_FUSED=1; unset one of them",
                        anchor="docs/configuration.md")),
     ("latency+deferred_pairs", ("latency", "deferred_pairs"), SUPPORTED, "k_pre collides them itself (-DCV_DEFER=0)",
      dict(anchor="docs/configuration.md")),
     ("fused+rollout_seq", ("fused", "rollout", "rollout_seq"), REFUSED_TECH, "the fused rollout is already one launch "
      "(k_rollout); k_rollout_seq runs the split forward's halves",
      dict(message="$DK_ROLLOUT_SEQ=1: the split forward's; with $DK_FOREST_FUSED=1 the rollout is already one launch "
                   "(k_rollout); unset one of them", guard="rollout.py",
           match="the split forward's; with $DK_FOREST_FUSED=1 the rollout is already one", anchor="docs/api.md")),
     ("rollout_seq+deferred_pairs", ("rollout", "rollout_seq", "deferred_pairs"), SUPPORTED,
      "k_rollout_seq collides them in the block (as the latency mode's k_pre)", dict(anchor="docs/api.md")),
     ("fused+rollout_ext", ("fused", "rollout_ext"), REFUSED_TECH, "the extension API is the split forward's "
      "(dk_ext_seq_step, dk_forward_split)",
      dict(message="init(rollout=<extension>): the split forward's; not with $DK_FOREST_FUSED=1",
           anchor="docs/api.md")),
     ("torch+rollout_ext", ("torch", "rollout_ext"), REFUSED_NI, NONE_STATED,
      dict(message="torch_ffi.init(rollout=<extension>): rollout extensions are JAX only (XLA FFI handlers)",
           anchor="docs/api.md")),
     ("rollout_ext+!rollout_seq", ("rollout_ext", "!rollout_seq"), SUPPORTED,
      "DK_EXT_SEQ 0: no dk_ext_seq_step; the extension takes dk_forward_split's per-step launches",
      dict(anchor="docs/api.md")),
     ("rollout_ext+latency", ("rollout_ext", "rollout_seq", "latency"), SUPPORTED,
      "dk_ext_seq_step is k_rollout_seq's step (two warps per block)", dict(anchor="docs/api.md")),
     ("rollout_ext+deferred_pairs", ("rollout_ext", "rollout_seq", "deferred_pairs"), SUPPORTED,
      "dk_ext_seq_step collides them in the block, as k_rollout_seq", dict(anchor="docs/api.md")),
     ("rollout_seq+latency", ("rollout", "rollout_seq", "latency"), SUPPORTED,
      "two warps per block: k_pre's two-warp half, k_post's half on warp 0", dict(anchor="docs/api.md")),
     ("rollout_seq_warps+!latency", ("rollout", "rollout_seq", "rollout_seq_warps", "!latency"), REFUSED_TECH,
      "the extra warps join the latency mode's two-warp pre half and use its shared-memory layout",
      dict(message="$DK_ROLLOUT_SEQ_WARPS > 1: with $DK_FOREST_LATENCY=1", guard="rollout.py",
           match="> 1: with $DK_FOREST_LATENCY=1 (the two-warp pre half", anchor="docs/configuration.md")),
     ("rollout_seq_warps+latency", ("rollout", "rollout_seq", "rollout_seq_warps", "latency"), SUPPORTED,
      "warps 1 .. n - 1 precompute the box pairs' contacts; bitwise the one-warp collision",
      dict(anchor="docs/configuration.md")),
     ("latency+spatial_text", ("forest", "latency", "spatial_text"), REFUSED_NI, NONE_STATED,
      dict(message="$DK_FOREST_LATENCY=1: not with spatial tendons or general actuators (the spatial-tendon text has "
                   "no two-warp form)", guard="forest_engine/spatial.py",
           match="spatial tendons: not with DK_PRE2W (the latency mode)", anchor="docs/configuration.md")),
     ("latency+fluid", ("forest", "latency", "fluid"), REFUSED_TECH,
      "fluid_dy needs the poses before adj_solves",
      dict(message="$DK_FOREST_LATENCY=1: not with fluid forces", guard="forest_engine/fluid.py",
           match="not with DK_ADJ_WARPS=2 (fluid_dy needs the poses before adj_solves)",
           anchor="docs/configuration.md")),
     ("latency+profile", ("forest", "latency", "profile"), REFUSED_TECH, "two warps would share the counters",
      dict(message="$DK_FOREST_LATENCY=1: not with $DK_FOREST_PROFILE=1", guard="forest_engine/step.py",
           match="DK_PRE2W: no phase profile", anchor="docs/configuration.md")),
     ("latency+adj_debug", ("latency", "adj_debug"), REFUSED_NI, NONE_STATED,
      dict(message="DK_ADJ_WARPS=2: no debug or profile build", guard="forest_engine/adjoint.py",
           match="DK_ADJ_WARPS=2: no debug or profile build", kind="compile")),
     ("contact_refresh+noslip", ("forest", "contact_refresh", "noslip"), REFUSED_NI, "not implemented",
      dict(message="$DK_CONTACT_REFRESH: not with noslip", guard="forest_engine/contact_refresh.py",
           match="(\"noslip\", noslip)", anchor="docs/configuration.md")),
     ("contact_refresh+contact_grad", ("forest", "contact_refresh", "contact_grad"), REFUSED_NI, "not implemented",
      dict(message="$DK_CONTACT_REFRESH: not with contact_grad", guard="forest_engine/contact_refresh.py",
           match="(\"contact_grad\", contact_grad)", anchor="docs/configuration.md")),
     ("contact_refresh+nv_gt_64", ("forest", "contact_refresh", "nv_gt_64"), REFUSED_NI, "not implemented",
      dict(message="$DK_CONTACT_REFRESH: not with more than 64 dofs", guard="forest_engine/contact_refresh.py",
           match="(\"more than 64 dofs\", m.nv > 64)", anchor="docs/configuration.md")),
     ("contact_refresh+deferred_pairs", ("forest", "contact_refresh", "deferred_pairs"), REFUSED_NI, "not implemented",
      dict(message="$DK_CONTACT_REFRESH: not with deferred convex pairs (DK_DEFER_BOX)",
           guard="forest_engine/contact_refresh.py", match="deferred convex pairs (DK_DEFER_BOX)", kind="model",
           anchor="docs/configuration.md")),
     ("contact_refresh+bam", ("forest", "contact_refresh", "bam"), REFUSED_NI, _REFRESH,
      dict(message="$DK_CONTACT_REFRESH: not with actuator='bam'", anchor="docs/configuration.md")),
     ("contact_refresh+contact_substeps", ("forest", "contact_refresh", "contact_forces.substeps"), REFUSED_NI, _REFRESH,
      dict(message="$DK_CONTACT_REFRESH: not with contact_forces='substeps'", anchor="docs/configuration.md")),
     ("contact_refresh+contact_frame", ("forest", "contact_refresh", "contact_frame"), REFUSED_NI, _REFRESH,
      dict(message="$DK_CONTACT_REFRESH: not with contact_frame", anchor="docs/configuration.md")),
     ("contact_refresh+foot_wrench", ("forest", "contact_refresh", "foot_wrench"), REFUSED_NI, _REFRESH,
      dict(message="$DK_CONTACT_REFRESH: not with foot_wrench", anchor="docs/configuration.md")),
     ("contact_refresh+foot_normal", ("forest", "contact_refresh", "foot_normal"), REFUSED_NI, _REFRESH,
      dict(message="$DK_CONTACT_REFRESH: not with foot_normal", anchor="docs/configuration.md")),
     ("contact_refresh+contact_surrogate", ("forest", "contact_refresh", "contact_surrogate"), REFUSED_NI, _REFRESH,
      dict(message="$DK_CONTACT_REFRESH: not with contact_surrogate", anchor="docs/configuration.md")),
     ("contact_refresh+fixtures", ("forest", "contact_refresh", "fixtures"), REFUSED_NI, _REFRESH,
      dict(message="$DK_CONTACT_REFRESH: not with per-world fixture placements", anchor="docs/configuration.md")),
     ("contact_refresh+forest_only", ("forest", "contact_refresh", "params.forest_only"), REFUSED_NI, _REFRESH,
      dict(message="$DK_CONTACT_REFRESH: not with PhysicsParams {params.forest_only}", anchor="docs/configuration.md")),
     ("adj_pool+metal", ("forest", "adj_pool", "metal"), REFUSED_NI, "the pool's kernels are not translated",
      dict(message="$DK_ADJ_POOL: not with the Metal backend", anchor="docs/configuration.md")),
     ("reuse_small+tree_chol_newton", ("reuse_small", "tree_chol_newton"), SUPPORTED,
      "no effect (a RuntimeWarning; Metal's defaults silence it)", dict(anchor="docs/configuration.md")),
     ("dk_profile+adj_debug", ("dk_profile", "adj_debug"), REFUSED_TECH, "-DDK_PROFILE times the production path",
      dict(message="-DDK_PROFILE times the production path: build it without -DDK_ADJ_DEBUG",
           guard="forest_engine/adjoint.py", match="-DDK_PROFILE times the production path", kind="compile")),
     ("adj_debug+noslip", ("adj_debug", "noslip"), REFUSED_NI, NONE_STATED,
      dict(message="forest_engine.noslip: no -DDK_ADJ_DEBUG build", guard="forest_engine/noslip.py",
           match="forest_engine.noslip: no -DDK_ADJ_DEBUG build", kind="compile")),
     ("clamp_implicit2+noslip", ("forest", "clamp_implicit2", "noslip"), REFUSED_NI, NONE_STATED,
      dict(message="forest_engine.noslip: not with DK_CLAMP_IMPLICIT=2", guard="forest_engine/noslip.py",
           match="forest_engine.noslip: not with DK_CLAMP_IMPLICIT=2")),
     ("clamp_implicit2+integrator", ("clamp_implicit2", "integrator.not_implicitfast"), REFUSED_TECH,
      "the implicit kv's fading weight needs implicitfast",
      dict(message="DK_CLAMP_IMPLICIT=2 (the implicit kv's fading weight) needs implicitfast",
           guard="forest_engine/model_hooks.py", match="DK_CLAMP_IMPLICIT=2 (the implicit kv's fading weight)",
           kind="compile")),
     )

_DX = "diagexact (mjENBL_DIAGEXACT / PhysicsParams(diagexact=True))"
_add("Exact constraint diagonal (mjENBL_DIAGEXACT)",
     ("tree+diagexact", ("tree", "diagexact"), REFUSED_NI, NONE_STATED,
      dict(message=f"{_DX}: the forest engine only ({_FWD})", anchor="docs/api.md")),
     ("metal+diagexact", ("metal", "diagexact"), REFUSED_NI, "not translated or run on Apple GPUs",
      dict(message=f"{_DX}: the CUDA backend only")),
     ("diagexact+invweight0", ("diagexact", "params.invweight0.any"), REFUSED_TECH,
      "the per-world invweight0 changes only the approximation the exact diagonal replaces",
      dict(message="PhysicsParams diagexact with invweight0=...: the exact diagonal replaces the invweight0 "
                   "approximation (use invweight0='model')", guard="params.py",
           match="the exact diagonal replaces")),
     ("diagexact+model_unsupported", ("diagexact", "model.diagexact_unsupported"), REFUSED_NI, "not implemented",
      dict(message=f"{_DX} on the forest engine: not supported for this model", guard="forest_engine/diagexact.py",
           match="not supported for this model", kind="model", anchor="docs/api.md")),
     ("diagexact+noslip", ("forest", "diagexact", "noslip"), REFUSED_NI, "not implemented",
      dict(message=f"{_DX}: not with noslip (opt.noslip_iterations > 0)", guard="forest_engine/diagexact.py",
           match='out.append("noslip")', kind="model")),
     ("diagexact+fluid", ("forest", "diagexact", "fluid"), REFUSED_NI, "not implemented",
      dict(message=f"{_DX}: not with fluid forces", guard="forest_engine/diagexact.py", match="fluid forces",
           kind="model")),
     ("diagexact+fixtures", ("forest", "diagexact", "fixtures"), REFUSED_NI, "not implemented",
      dict(message=f"{_DX}: not with per-world fixtures", guard="forest_engine/diagexact.py",
           match="per-world fixtures", kind="model")),
     ("diagexact+nv_gt_64", ("forest", "diagexact", "nv_gt_64"), REFUSED_NI, "not implemented",
      dict(message=f"{_DX}: not with more than 64 dofs", guard="forest_engine/diagexact.py",
           match="more than 64 dofs", kind="model")),
     ("diagexact+terrain", ("forest", "diagexact", "terrain"), REFUSED_NI, "not implemented",
      dict(message=f"{_DX}: not with terrain", guard="forest_engine/diagexact.py", match='bad.append("terrain")')),
     ("diagexact+bam", ("forest", "diagexact", "bam"), REFUSED_NI, "not verified",
      dict(message=f"{_DX}: not with bam", guard="forest_engine/diagexact.py", match="the BAM servo model")),
     ("diagexact+contact_surrogate", ("forest", "diagexact", "contact_surrogate"), REFUSED_NI, "not implemented",
      dict(message=f"{_DX}: not with contact_surrogate", guard="forest_engine/diagexact.py",
           match='bad.append("contact_surrogate")')),
     ("diagexact+contact_grad", ("forest", "diagexact", "contact_grad"), REFUSED_NI,
      "the contact output's VJP does not include the exact diagonal's terms",
      dict(message=f"{_DX}: not with contact_grad")),
     ("diagexact+latency", ("forest", "diagexact", "latency"), REFUSED_NI, "not implemented",
      dict(message=f"{_DX}: not with $DK_FOREST_LATENCY=1", guard="forest_engine/diagexact.py",
           match="not with the latency mode", kind="compile", anchor="docs/configuration.md")),
     ("diagexact+fused", ("forest", "diagexact", "fused"), REFUSED_NI, "not verified",
      dict(message=f"{_DX}: not with $DK_FOREST_FUSED=1 (the fused forward)", anchor="docs/configuration.md")),
     ("diagexact+contact_refresh", ("forest", "diagexact", "contact_refresh"), REFUSED_NI, "not implemented",
      dict(message=f"{_DX}: not with $DK_CONTACT_REFRESH > 1", guard="forest_engine/diagexact.py",
           match="not with $DK_CONTACT_REFRESH > 1", anchor="docs/configuration.md")),
     ("diagexact+clamp_implicit2", ("forest", "diagexact", "clamp_implicit2"), REFUSED_NI, "not verified",
      dict(message=f"{_DX}: not with $DK_CLAMP_IMPLICIT=2", anchor="docs/configuration.md")),
     ("diagexact+adj_debug", ("diagexact", "adj_debug"), REFUSED_NI, NONE_STATED,
      dict(message="forest_engine.diagexact: no -DDK_ADJ_DEBUG build", guard="forest_engine/diagexact.py",
           match="no -DDK_ADJ_DEBUG build", kind="compile")),
     ("diagexact+dist_query", ("diagexact", "dist_query"), SUPPORTED,
      "a query builds no constraint rows: the flag has no effect (the default text)"),
     ("diagexact+dyn_query", ("diagexact", "dyn_query"), SUPPORTED,
      "the dynamics query has no constraint rows: the flag has no effect"),
     ("diagexact+params", ("forest", "diagexact", "params"), UNVERIFIED,
      "verified with dof_armature, torso_mass, foot_torsional and sole_thickness (scripts/diag/diagexact_check.py), "
      "object_size (scripts/forest/object_size_grad_check.py --diagexact), foot_offset (scripts/forest/"
      "foot_offset_check.py fd --diagexact) and with dof_damping, dof_armature and actuator_kp (scripts/compat_pairs.py); "
      "the other fields not run with it",
      dict(anchor="docs/api.md")),
     )

_MM = "PhysicsParams(mimic=True)"
_add("Fixed-ratio mimic joints (PhysicsParams(mimic=True))",
     ("tree+mimic", ("tree", "mimic"), REFUSED_NI, NONE_STATED,
      dict(message=f"{_MM}: the forest engine only", anchor="docs/api.md")),
     ("metal+mimic", ("metal", "mimic"), REFUSED_NI, "not translated or run on Apple GPUs",
      dict(message=f"{_MM}: the CUDA backend only")),
     ("mimic+nv128_sparse_lh", ("forest", "mimic", "nv128_sparse_lh"), REFUSED_NI,
      "not implemented (the fold on the sparse Newton factor's pattern); DK_NV128_HCHOL=dense",
      dict(message=f"{_MM}: not with nv128's sparse Newton factor", guard="forest_engine/mimic.py",
           match="nv128's sparse Newton factor")),
     ("mimic+noslip", ("forest", "mimic", "noslip"), REFUSED_NI, "not implemented",
      dict(message=f"{_MM}: not with noslip", guard="forest_engine/mimic.py", match='bad.append("noslip")')),
     ("mimic+diagexact", ("forest", "mimic", "diagexact"), REFUSED_NI,
      "the exact diagonal would need the reduced M^-1",
      dict(message=f"{_MM}: not with diagexact", guard="forest_engine/mimic.py", match='bad.append("diagexact")')),
     ("mimic+contact_surrogate", ("forest", "mimic", "contact_surrogate"), REFUSED_NI, "not implemented",
      dict(message=f"{_MM}: not with contact_surrogate", guard="forest_engine/mimic.py",
           match='bad.append("contact_surrogate")')),
     ("mimic+contact_grad", ("forest", "mimic", "contact_grad"), REFUSED_NI, "not implemented",
      dict(message=f"{_MM}: not with contact_grad", guard="forest_engine/mimic.py",
           match='bad.append("contact_grad")')),
     ("mimic+rollout", ("forest", "mimic", "rollout"), REFUSED_NI, "not verified",
      dict(message=f"{_MM}: not with the forward-only rollout", guard="forest_engine/mimic.py",
           match='bad.append("the forward-only rollout")')),
     ("mimic+fused", ("forest", "mimic", "fused"), REFUSED_NI, "not verified",
      dict(message=f"{_MM}: not with $DK_FOREST_FUSED=1", guard="forest_engine/mimic.py",
           match='bad.append("$DK_FOREST_FUSED=1")', anchor="docs/configuration.md")),
     ("mimic+latency", ("forest", "mimic", "latency"), REFUSED_NI, "not implemented (the two-warp kernels)",
      dict(message=f"{_MM}: not with $DK_FOREST_LATENCY=1", guard="forest_engine/mimic.py",
           match='bad.append("$DK_FOREST_LATENCY=1")', anchor="docs/configuration.md")),
     ("mimic+contact_refresh", ("forest", "mimic", "contact_refresh"), REFUSED_NI, "not verified",
      dict(message=f"{_MM}: not with $DK_CONTACT_REFRESH > 1", guard="forest_engine/mimic.py",
           match='bad.append("$DK_CONTACT_REFRESH > 1")', anchor="docs/configuration.md")),
     ("mimic+adj_debug", ("mimic", "adj_debug"), REFUSED_NI, NONE_STATED,
      dict(message=f"{_MM}: not with the debug adjoint", guard="forest_engine/mimic.py",
           match='bad.append("the debug adjoint")', kind="compile")),
     ("mimic+dist_query", ("mimic", "dist_query"), SUPPORTED,
      "a query has no dynamics: the switch has no effect (the default text)"),
     ("mimic+dyn_query", ("mimic", "dyn_query"), REFUSED_NI, "not implemented",
      dict(message=f"{_MM}: the dynamics query has no couplings")),
     ("mimic+params", ("forest", "mimic", "params"), UNVERIFIED,
      "run with object_pool and body_inertial (scripts/forest/mimic_check.py timing on a scene with a pool); the "
      "other fields not run with it",
      dict(anchor="docs/api.md")),
     )

_add("Contact outputs and gradients",
     ("contact_grad+elliptic", ("contact_grad", "elliptic"), REFUSED_NI, NONE_STATED,
      dict(message="contact_grad: the elliptic friction cone is not supported (pyramidal only)",
           guard="forest_engine/contact_vjp.py", match="the elliptic friction cone is not supported", kind="model")),
     ("contact_grad+condim4", ("contact_grad", "condim4"), REFUSED_NI, NONE_STATED,
      dict(message="contact_grad: condim-4 (torsional) contacts are not supported (condim 1 and 3)",
           guard="forest_engine/contact_vjp.py", match="condim-4 (torsional) contacts are not supported",
           kind="model")),
     ("contact_grad+contact_surrogate", ("contact_grad", "contact_surrogate"), REFUSED_NI, NONE_STATED,
      dict(message="contact_grad: not with contact_surrogate", guard="forest_engine/contact_vjp.py",
           match="contact_grad: not with contact_surrogate")),
     ("contact_grad+noslip", ("contact_grad", "noslip"), REFUSED_TECH,
      "the contact output's VJP does not include the noslip rows' forces",
      dict(message="contact_grad: not with the noslip pass (opt.noslip_iterations > 0)",
           guard="forest_engine/contact_vjp.py", match="contact_grad: not with the noslip pass")),
     ("contact_grad+adj_stage2", ("contact_grad", "adj_stage2"), SUPPORTED,
      "frozen contacts are not differentiated (documented)", dict(anchor="docs/api.md")),
     ("contact_surrogate+elliptic", ("contact_surrogate", "elliptic"), REFUSED_NI, NONE_STATED,
      dict(message="contact_surrogate: the pyramidal friction cone only", guard="forest_engine/surrogate.py",
           match="contact_surrogate: the pyramidal friction cone only", kind="model")),
     ("contact_surrogate+nv128_sparse_lh", ("contact_surrogate", "nv128_sparse_lh"), REFUSED_TECH,
      "the surrogate rebuilds H from a dense L_H; build it with DK_NV128_HCHOL=dense",
      dict(message="nv128: the contact surrogate rebuilds H from a dense L_H", guard="forest_engine/nv128.py",
           match="the contact surrogate rebuilds H from a dense L_H", kind="model")),
     ("cone_mu+no_contact_surrogate", ("cone_mu", "!contact_surrogate"), REFUSED_TECH, "the surrogates are built in",
      dict(message="cone_mu / impulse_clip need a library built with init(contact_surrogate=True)",
           guard="jax_ffi.py", match="cone_mu / impulse_clip need a library built with", kind="call")),
     ("g_contacts+no_contact_grad", ("g_contacts", "!contact_grad"), REFUSED_TECH, "the contact VJP is built in",
      dict(message="g_contacts needs a library built with init(contact_grad=True)", guard="jax_ffi.py",
           match="g_contacts needs a library built with init(contact_grad=True)", kind="call")),
     ("noslip+model_unsupported", ("noslip", "model.noslip_unsupported"), REFUSED_NI, "mostly not verified",
      dict(message="noslip (opt.noslip_iterations > 0) on the forest engine: not supported for this model",
           guard="forest_engine/noslip.py", match="not supported for this model", kind="model")),
     ("noslip+frictionloss", ("forest", "noslip", "frictionloss"), REFUSED_NI,
      "the noslip adjoint does not differentiate the frictionloss rows' noslip updates",
      dict(message="noslip (opt.noslip_iterations > 0): not with dof frictionloss rows (dof_frictionloss > 0)",
           guard="forest_engine/noslip.py", match="dof frictionloss rows (dof_frictionloss > 0")),
     ("noslip+fluid", ("noslip", "fluid"), REFUSED_NI, "not verified",
      dict(message="fluid forces (forest_engine.fluid): noslip (not verified with fluid forces)",
           guard="forest_engine/fluid.py", match="noslip (not verified with fluid forces)")),
     ("noslip_pairs+no_noslip", ("forest", "noslip_pairs", "!noslip"), REFUSED_TECH, "the pairs select noslip rows",
      dict(message="noslip_pairs: the model has no noslip (opt.noslip_iterations is 0)",
           guard="forest_engine/adjoint.py", match="noslip_pairs: the model has no noslip")),
     ("margins+options", ("margins", "contact_surrogate"), REFUSED_NI, NONE_STATED,
      dict(message="contact margins (pair_margin != 0): not with contact_surrogate / noslip / the collision mid-phase "
                   "/ more pairs than the broad phase's groups", guard="forest_engine/margin.py",
           match="contact margins (pair_margin != 0): not with", kind="model")),
     ("margins+noslip", ("margins", "noslip"), REFUSED_NI, NONE_STATED,
      dict(message="contact margins (pair_margin != 0): not with noslip", guard="forest_engine/margin.py",
           match="contact margins (pair_margin != 0): not with", kind="model")),
     ("margins+midphase", ("margins", "midphase"), REFUSED_NI, NONE_STATED,
      dict(message="contact margins (pair_margin != 0): not with the collision mid-phase",
           guard="forest_engine/margin.py", match="contact margins (pair_margin != 0): not with", kind="model")),
     ("elliptic+model_unsupported", ("elliptic", "model.elliptic_unsupported"), REFUSED_NI, NONE_STATED,
      dict(message="elliptic cone: condim 1 / 3 (tree), 1 / 3 / 4 (forest), isotropic friction, no solreffriction "
                   "(capability H18, T14)", guard="model/capability.py", match="\"T14\"", kind="model")),
     ("rollout+contact_forces", ("rollout", "contact_forces"), REFUSED_TECH, "the rollout returns no contact table",
      dict(message="init(rollout=True): not with the contact-force options (contact_forces, foot_wrench, "
                   "contact_frame, contact_grad, foot_normal)", anchor="docs/api.md")),
     ("rollout+contact_grad", ("rollout", "contact_grad"), REFUSED_TECH, "the rollout returns no contact table",
      dict(message="init(rollout=True): not with contact_grad", anchor="docs/api.md")),
     ("rollout+capacity_diag", ("rollout", "capacity_diag"), REFUSED_NI, NONE_STATED,
      dict(message="init(rollout=True): not with capacity_diag", anchor="docs/api.md")),
     )

_add("Model structure and sensors",
     ("free_gyro+implicitfast", ("model.free_gyro_implicit", "integrator.not_implicitfast"), REFUSED_TECH,
      "the body's implicit block does not include it",
      dict(message="tendon damping or an actuator on a standalone free body's dofs under implicitfast",
           guard="forest_engine/free_gyro.py", match="a standalone free body's dofs under implicitfast",
           kind="model")),
     ("velocity_gain+implicitfast", ("model.velocity_gain", "activation"), REFUSED_NI,
      "its velocity derivative in the implicit matrix is not supported under implicitfast (Euler is)",
      dict(message="general actuators the forest engine does not support (capability T12)",
           guard="forest_engine/muscle.py", match="general actuators the forest engine does not support",
           kind="model")),
     ("equality+max_rows", ("equality", "model.equality_rows"), REFUSED_TECH, "capacity",
      dict(message="equality rows exceed the row reserve", guard="forest_engine/equality.py",
           match="exceed the row reserve", kind="model")),
     ("per_world_rays+grad", ("sensors.per_world_rays", "sensors.grad"), REFUSED_NI, NONE_STATED,
      dict(message="per-world rays have no gradient", guard="sensors/jax_rays.py",
           match="per-world rays (B, N, 3) have no gradient", kind="call", anchor="docs/sensors.md")),
     ("per_world_rays+optix", ("sensors.per_world_rays", "sensors.optix"), REFUSED_NI, NONE_STATED,
      dict(message="per-world rays use the software kernels (backend='software')", guard="sensors/jax_rays.py",
           match="use the software kernels (backend='software')", kind="call", anchor="docs/sensors.md")),
     ("appearance+grad", ("sensors.appearance", "sensors.grad"), REFUSED_NI, NONE_STATED,
      dict(message="appearance: per-world shading has no gradient", guard="sensors/g1.py",
           match="per-world shading has no gradient", kind="call", anchor="docs/sensors.md")),
     ("rgb_seg+grad", ("sensors.rgb_seg", "sensors.grad"), REFUSED_NI, NONE_STATED,
      dict(message="rgb_seg: needs an rgb camera with grad['rgb'] 'none'", guard="sensors/g1.py",
           match="rgb_seg: needs an rgb camera", kind="call", anchor="docs/sensors.md")),
     ("lidar_smoothed+grad", ("sensors.lidar_smoothed", "sensors.grad"), REFUSED_NI,
      "the LiDAR has no smoothed gradient (a non-dict grad gives it first_order)",
      dict(message="grad[...]: ('smoothed', sigma) (not the LiDAR)", guard="sensors/g1.py",
           match="(not the LiDAR)", kind="call", anchor="docs/sensors.md")),
     )

ENTRIES = []


def _validate(e, ids):
    if e.id in ids:
        raise ValueError(f"compat: entry id {e.id!r} twice")
    if len(e.features) < 2:
        raise ValueError(f"compat: entry {e.id!r}: two or more feature keys")
    if e.status not in STATUSES:
        raise ValueError(f"compat: entry {e.id!r}: status {e.status!r}")
    unknown = [k for k in e.keys() if k not in FEATURES]
    if unknown:
        raise ValueError(f"compat: entry {e.id!r}: unknown feature keys {unknown} (register_feature)")
    if e.refused and not e.message:
        raise ValueError(f"compat: entry {e.id!r}: a refused entry needs its message")
    if e.kind not in ("build", "call", "compile", "model"):
        raise ValueError(f"compat: entry {e.id!r}: kind {e.kind!r}")
    if not e.reason:
        raise ValueError(f"compat: entry {e.id!r}: a reason, or {NONE_STATED!r}")


def register(*entries, after=None):
    """Add entries to the table (validated: unique ids, known keys, a status, a message where refused), at its end, or
    right after the entry with id after (in their order)."""
    ids = {e.id for e in ENTRIES}
    for e in entries:
        _validate(e, ids)
        ids.add(e.id)
    at = len(ENTRIES) if after is None else next((i + 1 for i, e in enumerate(ENTRIES) if e.id == after), None)
    if at is None:
        raise ValueError(f"compat: register(after={after!r}): no such entry")
    ENTRIES[at:at] = entries


def amend(entry_id, **fields):
    """Replace fields of the entry entry_id (validated again)."""
    i = next((i for i, e in enumerate(ENTRIES) if e.id == entry_id), None)
    if i is None:
        raise ValueError(f"compat: amend: no entry {entry_id!r}")
    e = dataclasses.replace(ENTRIES[i], **fields)
    _validate(e, {x.id for x in ENTRIES} - {entry_id})
    ENTRIES[i] = e


register(*_E)
del _E


def enforced(e):
    """Whether check() can refuse e at the entry points: every key it reads is one features() derives."""
    return all(FEATURES[k].derived for k in e.keys())


def _switch(read):
    try:
        return bool(read())
    except ValueError:
        return False


def _rollout_seq_mode():
    from nablaengine import rollout
    return rollout.seq_mode()


def _env_features():
    from nablaengine import jax_ffi
    out = dict(fused=_switch(jax_ffi.fused_mode), latency=_switch(jax_ffi.latency_mode),
               profile=_switch(jax_ffi.profile_mode),
               rollout_seq=_switch(_rollout_seq_mode),
               split_cap=bool((os.environ.get(jax_ffi.SPLIT_CAP_VAR) or "").strip()))
    v = (os.environ.get("DK_CONTACT_REFRESH") or "1").strip()
    out["contact_refresh"] = v.isdigit() and int(v) > 1
    out["adj_pool"] = (os.environ.get("DK_ADJ_POOL") or "0").strip() != "0"
    try:
        from nablaengine.g1_engine import step
        out["clamp_implicit2"] = step.clamp_implicit()[0] == 2
    except (ImportError, ValueError):
        out["clamp_implicit2"] = False
    return out


def _forest_model(m, name):
    try:
        if name == "spatial":
            from nablaengine.forest_engine import tendon
            return bool(tendon.spatial_build(m))
        if name == "fluid":
            from nablaengine.forest_engine import fluid
            return bool(fluid.applies(m))
        if name == "fixtures":
            from nablaengine.forest_engine import step
            return bool(step.fixture_groups(m))
        if name == "activation":
            from nablaengine.forest_engine import muscle
            return bool(muscle.applies(m))
    except ImportError:
        return False
    raise KeyError(name)


_TREE_PARAMS = ("object_size", "object_pool", "gravity", "xfrc", "body_inertial", "sole_thickness", "foot_offset", "dof_frictionloss",
                "frictionloss_solref", "frictionloss_solimp", "actuator_kp", "actuator_kv", "bam_friction",
                "material_solref", "material_solimp", "material_friction", "material_solref_scale")
BAM_PARAMS = ("torso_mass", "torso_inertia", "dof_armature", "bam_friction", "object_pool", "sole_thickness", "object_size")
_FLOSS_PARAMS = ("dof_frictionloss", "frictionloss_solref", "frictionloss_solimp")


def _mimic_marked(m):
    from nablaengine.forest_engine import mimic
    return mimic.enabled(m)


def features(m=None, *, interface=None, backend=None, forest=None, foot_pairs=None, terrain=None, params=None,
             actuator=None, bam=None, motor=None, contact_forces=False, foot_wrench=None, contact_frame=False,
             foot_normal=False, contact_grad=False, contact_surrogate=False, noslip_pairs=None, capacity_diag=False,
             rollout=False, artifact=None, env=True):
    """{feature key: value} of an entry point's arguments: every key it can derive, False where off (a value may be a
    detail, e.g. params.forest_only's field names). m: the MjModel (None: no engine / model keys); interface: one of
    INTERFACES (None: no interface keys); backend: "cuda" / "metal" (None: no backend keys); forest: the engine (None:
    engines.is_forest(m)); actuator: an actuators Spec (or bam / motor given directly); contact_forces: False, True,
    "last", "substeps" or a g1_engine.contact_forces.Spec; env: read the environment switches."""
    from nablaengine.params import as_params
    params = as_params(params)
    if actuator is not None:
        bam = actuator.bam if bam is None else bam
        motor = actuator.motor if motor is None else motor
    f = {}
    if interface is not None:
        if interface not in INTERFACES:
            raise ValueError(f"compat.features: interface {interface!r}: one of {INTERFACES}")
        f.update({k: k == interface for k in INTERFACES})
    if backend is not None:
        if backend not in BACKENDS:
            raise ValueError(f"compat.features: backend {backend!r}: one of {BACKENDS}")
        f.update({k: k == backend for k in BACKENDS})
    if m is None and forest is not None:
        f.update(forest=bool(forest), tree=not forest)
    if m is not None:
        if forest is None:
            from nablaengine import engines
            forest = engines.is_forest(m)
        f.update(forest=bool(forest), tree=not forest)
        f["noslip"] = int(m.opt.noslip_iterations) > 0
        f["nv_gt_64"] = int(m.nv) > 64
        f["frictionloss"] = bool((m.dof_frictionloss > 0).any())
        f["spatial_text"] = bool(forest) and _forest_model(m, "spatial")
        f["fluid"] = bool(forest) and _forest_model(m, "fluid")
        f["fixtures"] = bool(forest) and _forest_model(m, "fixtures")
        f["activation"] = bool(forest) and bam is None and _forest_model(m, "activation")
    f["diagexact"] = bool(getattr(params, "diagexact", False)) or (
        m is not None and bool(int(m.opt.enableflags) & (1 << 5)))
    f["mimic"] = bool(getattr(params, "mimic", False)) or (m is not None and _mimic_marked(m))
    f["bam"] = bam is not None
    f["motor"] = motor is not None
    pf = set(params.fields) if params else set()
    inv = getattr(params, "invweight0", "model")
    f["params"] = bool(params)
    tree_only = [x for x in params.fields if x in _TREE_PARAMS] + ([f"invweight0={inv!r}"] if inv != "model" else [])
    f["params.forest_only"] = tree_only or False
    for k in ("object_size", "object_pool", "sole_thickness", "foot_offset", "dof_armature"):
        f[f"params.{k}"] = k in pf
    f["params.actuator_gains"] = bool(pf & {"actuator_kp", "actuator_kv"})
    f["params.bam_friction"] = "bam_friction" in pf
    f["params.bam_floss"] = [x for x in params.fields if x in _FLOSS_PARAMS] or False
    f["params.dof_damping"] = "dof_damping" in pf
    f["params.material"] = bool(pf & {"material_solref", "material_solimp", "material_friction",
                                      "material_solref_scale"})
    f["params.bam_unverified"] = ([x for x in params.fields if x not in BAM_PARAMS + _FLOSS_PARAMS
                                   + ("dof_damping", "actuator_kp", "actuator_kv")]
                                  + ([f"invweight0={inv!r}"] if inv != "model" else [])) or False
    f["params.invweight0.per_world"] = inv == "per_world"
    f["params.invweight0.per_world_mass"] = inv == "per_world_mass"
    f["params.invweight0.any"] = inv != "model"
    t = terrain
    f["terrain"] = t is not None
    for k, attr in (("terrain.material", "terrain_material"), ("terrain.sand", "terrain_sand"),
                    ("terrain.object_material", "object_material"), ("terrain.object_velocity", "object_velocity")):
        f[k] = bool(getattr(t, attr, False))
    f["terrain.objects"] = bool(getattr(t, "objects", 0))
    f["terrain.native"] = getattr(t, "mode", None) == "native"
    f["terrain.box_geoms"] = False
    if f["terrain.native"] and m is not None and foot_pairs is not None:
        import mujoco
        from nablaengine import terrain as _tr
        f["terrain.box_geoms"] = any(int(m.geom_type[g]) == mujoco.mjtGeom.mjGEOM_BOX
                                     for g, _, _ in _tr.robot_terrain_geoms(m, foot_pairs, t.geoms))
    cf = contact_forces
    spec = cf if hasattr(cf, "foot_split") else None
    if spec is not None:
        foot_wrench = foot_wrench or bool(spec.feet)
        contact_frame = contact_frame or spec.frame
        foot_normal = foot_normal or spec.foot_split
    f["contact_forces.substeps"] = (spec.mode if spec is not None else cf) == "substeps"
    f["foot_wrench"] = foot_wrench not in (None, False)
    f["contact_frame"] = bool(contact_frame)
    f["foot_normal"] = bool(foot_normal)
    f["contact_forces"] = bool(spec is not None or cf not in (False, None) or f["foot_wrench"] or f["contact_frame"]
                               or f["foot_normal"])
    f["contact_grad"] = bool(contact_grad)
    f["contact_surrogate"] = bool(contact_surrogate)
    f["noslip_pairs"] = noslip_pairs is not None
    f["capacity_diag"] = bool(capacity_diag)
    f["rollout"] = bool(rollout)
    f["rollout_ext"] = rollout is not None and not isinstance(rollout, bool)
    f["artifact"] = artifact is not None
    if env:
        f.update(_env_features())
    if _DERIVERS:
        ctx = types.SimpleNamespace(m=m, interface=interface, backend=backend, forest=forest, foot_pairs=foot_pairs,
                                    terrain=terrain, params=params, bam=bam, motor=motor, contact_forces=contact_forces,
                                    foot_wrench=foot_wrench, contact_frame=contact_frame, foot_normal=foot_normal,
                                    contact_grad=contact_grad, contact_surrogate=contact_surrogate,
                                    noslip_pairs=noslip_pairs, capacity_diag=capacity_diag, rollout=rollout,
                                    artifact=artifact, features=dict(f))
        for k, fn in _DERIVERS.items():
            f[k] = fn(ctx)
    return f


def _fill(text, active):
    def rep(mo):
        v = active.get(mo.group(1))
        if isinstance(v, (list, tuple)):
            return "[" + ", ".join(repr(x) for x in v) + "]"
        return mo.group(0) if v is None or isinstance(v, bool) else str(v)
    return re.sub(r"\{([a-z0-9_.]+)\}", rep, text)


def refusals(active):
    """The refused entries whose keys all hold in active ({key: value}, or a set / list of active keys)."""
    if not isinstance(active, dict):
        active = dict.fromkeys(active, True)
    return [e for e in ENTRIES if e.refused and e.applies(active)]


def message(e, active=None):
    """The refusal's text: its message, then its reason where the message does not give it."""
    msg = _fill(e.message, active or {})
    r = e.reason
    if r != NONE_STATED and r.lower() not in msg.lower():
        msg += f" ({r})"
    return msg


def check(active, where):
    """Raise Incompatible naming every refused entry that applies (refusals()); where: the entry point."""
    if not isinstance(active, dict):
        active = dict.fromkeys(active, True)
    hits = refusals(active)
    if hits:
        text = "; ".join(message(e, active) for e in hits)
        raise Incompatible(f"{where}: {text} [{DOC}: {', '.join(e.id for e in hits)}]", hits)


_GROUPS = ("Engine routing", "Actuators: BAM, activation states, torque-speed limits", "Terrain",
           "Per-world parameters", "Backends and interfaces", "Forward modes and switches",
           "Contact outputs and gradients", "Model structure and sensors")


def _cell(s):
    return s.replace("|", "\\|").replace("\n", " ")


def markdown():
    """The table as Markdown (docs/compatibility.md)."""
    counts = {s: sum(e.status == s for e in ENTRIES) for s in STATUSES}
    out = ["# Feature compatibility", "",
           "<!-- Generated by `python -m nablaengine.compat --markdown > docs/compatibility.md`; edit "
           "src/nablaengine/compat.py, not this file. -->", "",
           "Which combinations of build options, engines, backends, interfaces, environment switches and model "
           "properties the package refuses, allows without verification, or supports. Every entry point (`jax_ffi."
           "init`, `torch_ffi.init` / `build`, the Metal `init`, `jax_ffi.library_sources`, "
           + "".join(f"`{k}`, " for k in INTERFACES if k not in ("jax", "torch")) + "rollout builds) runs `nablaengine.compat.check` before it builds anything; it raises "
           "`compat.Incompatible` (a `ValueError` and a `NotImplementedError`) naming every refused entry that "
           "applies, with its reason.", "",
           "Status: `refused-not-implemented` (not built or not verified yet), `refused-technical` (the "
           "combination cannot work as built), `unverified-allowed` (allowed, not verified), `supported` (listed "
           "where a neighbouring combination is refused, or where an option is ignored). Kind: `build` (refused when "
           "the library is made), `call` (refused by a call's arguments), `compile` (an nvcc `#error`), `model` (the "
           "model's structure, refused by the module named under Guard). Guard `compat` means `compat.check` refuses "
           "it; a file means that module refuses it too, and `compat.check` also does where every key is derived "
           "(Checked: yes). A key `!k` means \"without k\".", "",
           f"{len(ENTRIES)} entries: " + ", ".join(f"{counts[s]} {s}" for s in STATUSES) + ".", ""]
    groups = list(_GROUPS) + sorted({e.group for e in ENTRIES} - set(_GROUPS))
    for g in groups:
        es = [e for e in ENTRIES if e.group == g]
        if not es:
            continue
        out += [f"## {g}", "", "| id | features | engine | backend | interface | status | kind | reason | guard | "
                "checked | doc |", "|---|---|---|---|---|---|---|---|---|---|---|"]
        for e in es:
            sc = e.scope()
            out.append("| " + " | ".join(_cell(x) for x in (
                f"`{e.id}`", " + ".join(f"`{k}`" for k in e.features), sc["engine"], sc["backend"], sc["interface"],
                e.status, e.kind, e.reason, e.guard if e.refused else "-", "yes" if e.refused and enforced(e) else "-",
                e.anchor or "")) + " |")
        out.append("")
    out += ["## Feature keys", "", "| key | meaning | derived |", "|---|---|---|"]
    for k, ft in FEATURES.items():
        out.append(f"| `{k}` | {_cell(ft.description)} | {'yes' if ft.derived else 'no'} |")
    out += _pairs_markdown()
    return "\n".join(out) + "\n"


PAIRS = "docs/results/compat_pairs.json"


def pair_coverage():
    """The pair records of scripts/compat_pairs.py (PAIRS, in a source checkout), None where the file is missing."""
    import json
    from pathlib import Path
    f = Path(__file__).resolve().parents[2] / PAIRS
    if not f.is_file():
        return None
    try:
        return json.loads(f.read_text())
    except ValueError:
        return None


def verified(a, b):
    """The pair (a, b)'s record of PAIRS: {keys, cls, why, verified ("yes": built, ran and matched its reference;
    "partial": built and ran, its forward not gated or its gradient check inconclusive; "refused": its pair-minimal
    build refused (refused_by); "no": failed; None: not run),
    verdict, builds, finding}; None where the file or the pair is missing."""
    cov = pair_coverage()
    if cov is None:
        return None
    return cov["pairs"].get("+".join(sorted((a, b))))


def _pairs_markdown():
    cov = pair_coverage()
    if cov is None:
        return []
    P = cov["pairs"]
    out = ["", "## Pair coverage", "",
           f"`scripts/compat_pairs.py` enumerates every pair of the derivable keys ({len(P)} pairs) and builds and runs "
           "the ones the table allows that no acceptance check names (the targets); its results are "
           f"`{PAIRS}` (generated {cov.get('generated')}), which `compat.verified(a, b)` reads. A build is an engine, "
           "an interface, a model and up to "
           f"{cov['settings'].get('max_options')} options, and covers every pair of its active keys. Levels: L1 the "
           "library builds and `compat.check` does not refuse it; L2 one control step of "
           f"{cov['settings'].get('states')} states has finite outputs, no capacity overflow and no replay mismatch, "
           "and the exact-mode backward has finite gradients (and the contact table, contact VJP, surrogate backward, "
           "rollout where built); L3 the step against MuJoCo Warp (per-world parameters as batched model fields) "
           "and float64 MuJoCo C (per-world parameters edited per world; BAM: `bam.Reference`; noslip, which MuJoCo "
           "Warp lacks, converged: 50 sweeps, no tolerance), the forward passing when one reference's gate holds (both "
           "are recorded), and the VJP against float64 MuJoCo C central differences along a random direction per "
           "world and input block (the engine's own float32 differences where no reference expresses an option). "
           "`verified`: yes (L1-L3 pass), partial (L1, L2 pass; L3's forward not gated or its gradient check "
           "inconclusive), refused (a pair-minimal build is refused by a documented check, or by a guard the table "
           "does not name: a proposal), no (failed), untested. Torch builds run under a Python with PyTorch "
           "(`--torch-python`).", "",
           "| class | verified | pairs |", "|---|---|---|"]
    for k, n in cov["counts"].items():
        c, _, v = k.partition("/")
        out.append(f"| {c} | {v or '-'} | {n} |")
    out += ["", "Classes: out (two values of one axis, a key implied by the other, exclusive keys, or a key derived "
            "on one engine only), refused (the table refuses it), refused_elsewhere (the table allows it, the model "
            "checks refuse it on every candidate model), covered (an acceptance check names it), target, left_out "
            "(not run: the reason is in the file).", "",
            "Gates (from the features' own checks): " + ", ".join(f"{k} {v:g}" for k, v in
                                                                   cov["settings"]["gates"].items()) + ".", ""]
    bad = {p: v for p, v in P.items() if v.get("verified") == "no"}
    if bad:
        out += ["### Failing pairs", "", "| pair | verdict | builds | finding |", "|---|---|---|---|"]
        for p, v in sorted(bad.items()):
            f = v.get("finding") or {}
            out.append("| " + " | ".join(_cell(x) for x in (
                f"`{p}`", v.get("verdict", ""), ", ".join(v.get("builds", [])[:3]),
                (f["cause"] + " " if f.get("cause") else "")
                + f.get("finding", "isolated in its own build" if v.get("isolated") else "")
                + (f" Reproducer: `{f['reproducer']}`" if f.get("reproducer") else ""))) + " |")
        out.append("")
    if cov.get("proposals"):
        out += ["### Proposed table changes (not applied)", "", "| pair | proposed status | reason |", "|---|---|---|"]
        for pr in cov["proposals"]:
            out.append(f"| `{pr['pair']}` | {pr['status']} | {_cell(pr['reason'])} |")
        out.append("")
    out += ["### Per key", "", "Target and covered pairs by key: verified yes / partial / no / refused, and not run.",
            "", "| key | yes | partial | no | refused | not run |", "|---|---|---|---|---|---|"]
    per = {}
    for v in P.values():
        if v["cls"] not in ("target", "covered"):
            continue
        col = {"yes": 0, "partial": 1, "no": 2, "refused": 3}.get(v.get("verified"), 4)
        for k in v["keys"]:
            per.setdefault(k, [0, 0, 0, 0, 0])[col] += 1
    for k in sorted(per):
        out.append(f"| `{k}` | " + " | ".join(str(x) for x in per[k]) + " |")
    left = {}
    for p, v in P.items():
        if v["cls"] in ("left_out", "refused_elsewhere"):
            left.setdefault(v["why"].split(": ")[0] if v["why"].startswith("no build") else v["why"], []).append(p)
    if left:
        out += ["", "### Not run", "", "| reason | pairs | examples |", "|---|---|---|"]
        for r, ps in sorted(left.items(), key=lambda kv: -len(kv[1])):
            out.append(f"| {_cell(r[:200])} | {len(ps)} | {', '.join(f'`{x}`' for x in sorted(ps)[:4])} |")
    out += ["", "### Re-running and extending", "",
            "`python scripts/compat_pairs.py plan` (CPU) classifies the pairs and picks the builds; `run --gpus A,B` "
            "runs them one nvcc build at a time (resumable: finished builds are skipped; a build that fails is "
            "followed by one build per pair it carried); `report --force` rewrites the results file, then "
            "`python -m nablaengine.compat --markdown > docs/compatibility.md` regenerates this page. `one --model M "
            "--options a,b` runs one hand-made build (a reproducer). `--torch-python` / `--mjw-python` name the Python of "
            "the torch builds / of the MuJoCo Warp references when they live in another environment. A feature "
            "registered with "
            "`compat.register_feature(key, description, derive, hint=compat.PairHint(models=..., init=..., env=..., "
            "params=..., terrain=...))` joins the plan with every other key (`--import MODULE` loads the module that "
            "registers it)."]
    return out


EXTENSIONS = []


def _load_extensions():
    import importlib
    import importlib.util
    import pkgutil
    pkg = (__package__ or "nablaengine") + ".compat_ext"
    try:
        spec = importlib.util.find_spec(pkg)
    except ImportError:
        spec = None
    if spec is None:
        return
    here = sys.modules[__name__]
    for mi in sorted(pkgutil.iter_modules(spec.submodule_search_locations), key=lambda x: x.name):
        mod = importlib.import_module(f"{pkg}.{mi.name}")
        mod.register(here)
        EXTENSIONS.append(mod)


_load_extensions()


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(prog="python -m nablaengine.compat", description=__doc__.split("\n\n")[0])
    ap.add_argument("--markdown", action="store_true", help="print the table as Markdown")
    ap.add_argument("--check", metavar="FILE", help="exit 1 unless FILE is the table's current Markdown")
    ap.add_argument("--check-specs", action="store_true",
                    help="the features' declarations (nablaengine.features) against the table (report)")
    ap.add_argument("--strict", action="store_true", help="--check-specs: exit 1 on a finding")
    a = ap.parse_args(argv)
    if a.check_specs:
        from nablaengine.features import check as _fc
        return _fc.main(a.strict)
    if a.check:
        from pathlib import Path
        ok = Path(a.check).read_text() == markdown()
        print(f"compat: {a.check} {'matches' if ok else 'differs from'} the table"
              + ("" if ok else " (regenerate: python -m nablaengine.compat --markdown > " + a.check + ")"))
        return 0 if ok else 1
    if a.markdown:
        sys.stdout.write(markdown())
        return 0
    ap.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
