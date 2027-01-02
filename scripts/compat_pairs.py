"""Pairwise feature-combination check of the compatibility table (nablaengine.compat, docs/compatibility.md): builds
and runs engines so that a pair the table allows is verified, or surfaced as unverified, instead of silently allowed.

  plan    enumerate every pair of the derivable feature keys (compat.FEATURES), classify it (out by construction,
          refused by the table, covered by an existing acceptance check, or a target) and choose the builds that cover
          the targets: a build is (engine, interface, model, options) and covers every pair of its active keys
          (compat.features() of its arguments). CPU only; writes PLAN.
  run     run the plan's builds one at a time (one subprocess per build: one engine library per process), resumable:
          a build with a result in RESULTS is skipped; every result is written as soon as it is known.
            L1  the library builds and compat.check() of the build's features does not refuse it
            L2  one control step of B states (default 64): finite outputs, no capacity overflow, no replay mismatch;
                the backward (exact mode: clamp_kv 1, normal 0) gives finite gradients
            L3  one control step against MuJoCo Warp (where it has the build's features) and float64 MuJoCo C (with
                bam.Reference for BAM, scripts/noslip/noslip_ref.py for noslip_pairs; noslip converged), passing when
                one reference's gate holds, and the VJP against central differences along a random direction per
                world on a small sample (float64 MuJoCo C, or the engine's own forward where no reference expresses
                the build)
          A build that fails (L1-L3) or is refused is followed by one build per pair it carried that no build passed
          (isolation), so a failure names its pair. Torch builds run under --torch-python when this Python has no
          PyTorch.
  report  the pair table (docs/results/compat_pairs.json, the `verified` sidecar compat.py reads) and the pair-coverage
          section of docs/compatibility.md (python -m nablaengine.compat --markdown)

  PYTHONPATH=src python scripts/compat_pairs.py plan [--resume]
  DK_UNIT_CACHE=1 DK_BUILD_JOBS=8 PYTHONPATH=src python scripts/compat_pairs.py run --gpus 1,2 [--only ID ...]
  PYTHONPATH=src python scripts/compat_pairs.py report
  PYTHONPATH=src python scripts/compat_pairs.py one --model md --options bam,latency     (a reproducer)

plan --resume plans only the target pairs no finished build ran (after a change to this script's recipes). Results,
the plan and a journal stay in runs/compat_pairs/ (ignored by git); report writes the committed results file.

Extending: a feature added with compat.register_feature(key, description, derive, hint=compat.PairHint(...)) joins
the plan: the hint names the models that can carry it and how a build turns it on (init keyword arguments, environment
switches, PhysicsParams fields, TerrainConfig fields); --import MODULE loads the module that registers it. Models are
the repository's fixtures and check scenes only (MODELS); Microduck meshes are never loaded (the fixtures carry spheres).
"""
import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO / "runs" / "compat_pairs"
PLAN = RUNS / "plan.json"
RESULTS = RUNS / "results.jsonl"
JOURNAL = RUNS / "journal.md"
OUT = REPO / "docs" / "results" / "compat_pairs.json"
B_STATES = 64
FD_WORLDS = 16

ENGINE_KEYS = ("forest", "tree")
IFACE_KEYS = ("jax", "torch")


def query_keys():
    """The interfaces other than IFACE_KEYS (the query libraries, add-ons' included): compat.INTERFACES."""
    from nablaengine import compat
    return tuple(k for k in compat.INTERFACES if k not in IFACE_KEYS)


IMPLIES = {
    "params.forest_only": ("params",), "params.object_size": ("params", "params.forest_only"),
    "params.object_pool": ("params", "params.forest_only"),
    "params.sole_thickness": ("params", "params.forest_only"), "params.foot_offset": ("params", "params.forest_only"),
    "params.actuator_gains": ("params", "params.forest_only"), "params.dof_armature": ("params",),
    "params.bam_friction": ("params", "params.forest_only", "bam"),
    "params.bam_floss": ("params", "params.forest_only"), "params.dof_damping": ("params",),
    "params.bam_unverified": ("params",),
    "params.invweight0.per_world": ("params", "params.forest_only", "params.invweight0.any"),
    "params.invweight0.per_world_mass": ("params", "params.forest_only", "params.invweight0.any"),
    "params.invweight0.any": ("params", "params.forest_only"),
    "terrain.material": ("terrain",), "terrain.sand": ("terrain", "terrain.material", "params.foot_offset"),
    "terrain.objects": ("terrain",), "terrain.object_material": ("terrain", "terrain.objects"),
    "terrain.object_velocity": ("terrain", "terrain.objects"), "terrain.native": ("terrain",),
    "terrain.box_geoms": ("terrain", "terrain.native"),
    "contact_forces.substeps": ("contact_forces",), "foot_wrench": ("contact_forces",),
    "contact_frame": ("contact_forces",), "foot_normal": ("contact_forces", "params.foot_offset"),
    "noslip_pairs": ("noslip",), "activation": ("spatial_text",), "rollout_ext": ("rollout",),
}
EXCLUSIVE = [{"params.invweight0.per_world", "params.invweight0.per_world_mass"}, {"bam", "activation"}]
FOREST_ONLY_DERIVED = ("spatial_text", "fluid", "fixtures", "activation")
OUT_KEYS = {
    "metal": "the Metal backend: no Apple GPU on a CUDA host (the Metal session's checks)",
    "dist_query": "a query library: no control step (scripts/forest/dist_query_check.py)",
    "dyn_query": "a query library: no control step (scripts/forest/dyn_query_check.py)",
    "artifact": "a saved PyTorch build: the same library as the torch build of its options (torch_ffi_check)",
    "terrain.box_geoms": "derived only for the native mode, where the table refuses it (terrain_native+box_geoms)",
    "rollout_seq": "the launch structure of a rollout build's rollout entry (the split forward's own halves in one "
                   "kernel); its builds and bitwise checks: a development check with DK_ROLLOUT_SEQ=1",
    "rollout_ext": "a rollout extension (nablaengine.rollout_ext: its own kernels next to the rollout's, every other "
                   "entry unchanged); its checks: scripts/ext_hook_check.py",
    "frictionloss": "a model property (the Microduck models' dof frictionloss rows): its pairs ride on those models' "
                    "builds; the table refuses it with noslip (noslip+frictionloss)",
}

MODELS = {
    "md": ("microduck_spheres4", ("forest", "tree"), "fixtures/robots/microduck/microduck_spheres4 (Microduck body, "
                                                       "4 spheres per foot)"),
    "md_body": ("microduck_body_m15", ("forest", "tree"), "fixtures/robots/microduck/microduck_body_m15 (body geoms)"),
    "md_box": ("microduck_spheres4+box", ("forest",), "the Microduck fixture with a free box paired with the floor "
                                                       "and the feet (the object_size geom)"),
    "md_pool": ("microduck_spheres4+pool", ("forest",), "the Microduck fixture with a free body carrying a primitive "
                                                         "pool (2 boxes, 1 capsule) paired with the floor and the feet"),
    "md_pool_box": ("microduck_spheres4+pool+box", ("forest",), "md_pool with md_box's free box (the object_size "
                                                                 "geom)"),
    "md_crate": ("microduck_spheres4+crate", ("forest",), "the Microduck fixture with a fixture crate "
                                                           "(nablaengine_fixtures, scripts/forest_terrain_fixture_check)"),
    "g1": ("g1", ("forest", "tree"), "fixtures/mjlab/g1_train.mjb (the mjlab G1)"),
    "muscle": ("muscle_check:joint", ("forest",), "scripts/forest/muscle_check.py scene joint (muscles on joints)"),
    "muscle_spatial": ("muscle_check:spatial", ("forest",), "scripts/forest/muscle_check.py scene spatial"),
    "spatial": ("spatial_check:actuator", ("forest",), "scripts/forest/spatial_check.py scene actuator"),
    "grip": ("noslip", ("forest",), "scripts/noslip/models/noslip_grip.xml (noslip_iterations 4)"),
    "fluid": ("fluid_check:contact", ("forest",), "scripts/forest/fluid_check.py scene contact (water, a box on the "
                                                   "floor)"),
    "snake128": ("nb128_snake", ("forest",), "scripts/collision/models/nb128_snake.xml (nv 126)"),
    "mgrip": ("mimic_check:gripper", ("forest",), "scripts/forest/mimic_check.py's gripper (fixed-ratio finger "
                                                   "joint equalities, a free box)"),
}
MODEL_FILES = {
    "md": ("fixtures/robots/microduck/microduck_spheres4.xml",),
    "md_body": ("fixtures/robots/microduck/microduck_body_m15.xml",),
    "md_box": ("fixtures/robots/microduck/microduck_spheres4.xml",),
    "md_pool": ("fixtures/robots/microduck/microduck_spheres4.xml",),
    "md_pool_box": ("fixtures/robots/microduck/microduck_spheres4.xml",),
    "md_crate": ("fixtures/robots/microduck/microduck_spheres4.xml", "scripts/forest_terrain_fixture_check.py"),
    "g1": ("fixtures/mjlab/g1_train.mjb", "fixtures/mjlab/g1_terrain_feet.mjb"),
    "muscle": ("scripts/forest/muscle_check.py",), "muscle_spatial": ("scripts/forest/muscle_check.py",),
    "spatial": ("scripts/forest/spatial_check.py",), "grip": ("scripts/noslip/models/noslip_grip.xml",),
    "fluid": ("scripts/forest/fluid_check.py",), "snake128": ("scripts/collision/models/nb128_snake.xml",),
    "mgrip": ("scripts/forest/mimic_check.py",),
}
NOSLIP = dict(iterations=50, tolerance=0.0)
TRANSFORMS = {"noslip": "opt.noslip_iterations = 50, opt.noslip_tolerance = 0 (converged)",
              "fluid": "opt.density 1000, opt.viscosity 0.001 (water)",
              "nofloss": "dof_frictionloss = 0 (reproducers only; no plan variant uses it)",
              "diagexact": "opt.enableflags |= mjENBL_DIAGEXACT (the rows' exact diagonal)"}


def _with_box(spec, m0, feet_pairs):
    import mujoco
    b = spec.worldbody.add_body(name="box", pos=[0.25, 0.0, 0.05])
    b.add_freejoint()
    b.add_geom(name="box_collision", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.04, 0.03, 0.03], density=400,
               contype=0, conaffinity=0)
    floor = None
    for p in range(m0.npair):
        g1, g2 = int(m0.pair_geom1[p]), int(m0.pair_geom2[p])
        if int(m0.geom_type[g1]) == mujoco.mjtGeom.mjGEOM_PLANE:
            floor = m0.geom(g1).name
        elif int(m0.geom_type[g2]) == mujoco.mjtGeom.mjGEOM_PLANE:
            floor = m0.geom(g2).name
    fp = m0.pair(int(feet_pairs[0]))
    kw = dict(condim=int(fp.dim[0]), friction=list(fp.friction), solref=list(fp.solref), solimp=list(fp.solimp))
    spec.add_pair(name="box_floor", geomname1=floor, geomname2="box_collision", **kw)
    seen = set()
    for p in feet_pairs:
        g = int(m0.pair_geom2[p]) if m0.geom_bodyid[m0.pair_geom1[p]] == 0 else int(m0.pair_geom1[p])
        if g not in seen:
            seen.add(g)
            spec.add_pair(name=f"box_{m0.geom(g).name}", geomname1="box_collision", geomname2=m0.geom(g).name, **kw)


POOL_SLOTS = (("p0", "box", (0.04, 0.03, 0.02), (0.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0)),
              ("p1", "box", (0.02, 0.02, 0.015), (0.01, 0.0, 0.035), (0.9238795, 0.0, 0.0, 0.3826834)),
              ("p2", "capsule", (0.012, 0.03, 0.0), (0.0, 0.035, 0.0), (0.7071068, 0.7071068, 0.0, 0.0)))


def _with_pool(spec, m0, feet_pairs):
    import mujoco
    b = spec.worldbody.add_body(name="obj", pos=[0.25, 0.0, 0.025], mass=0.3,
                                inertia=[6e-5, 8e-5, 1e-4], explicitinertial=True)
    b.add_freejoint()
    for name, kind, size, pos, quat in POOL_SLOTS:
        t = mujoco.mjtGeom.mjGEOM_BOX if kind == "box" else mujoco.mjtGeom.mjGEOM_CAPSULE
        b.add_geom(name=name, type=t, size=list(size), pos=list(pos), quat=list(quat), contype=0, conaffinity=0,
                   mass=0.0)
    floor = next(m0.geom(int(g)).name for p in range(m0.npair) for g in (m0.pair_geom1[p], m0.pair_geom2[p])
                 if int(m0.geom_type[int(g)]) == mujoco.mjtGeom.mjGEOM_PLANE)
    fp = m0.pair(int(feet_pairs[0]))
    kw = dict(condim=int(fp.dim[0]), friction=list(fp.friction), solref=list(fp.solref), solimp=list(fp.solimp))
    feet = []
    for p in feet_pairs:
        g = int(m0.pair_geom2[p]) if m0.geom_bodyid[m0.pair_geom1[p]] == 0 else int(m0.pair_geom1[p])
        if m0.geom(g).name not in feet:
            feet.append(m0.geom(g).name)
    for name, *_ in POOL_SLOTS:
        spec.add_pair(name=f"{name}_floor", geomname1=floor, geomname2=name, **kw)
        for f in feet:
            spec.add_pair(name=f"{name}_{f}", geomname1=name, geomname2=f, **kw)


def pool_bounds():
    """object_pool's PhysicsParams bounds for POOL_SLOTS (sizes at 1.3x, a capsule's third size 0; reach at 1.3x)."""
    mx, reach = [], []
    for _, kind, size, pos, _q in POOL_SLOTS:
        sz = np.asarray(size, np.float64) * 1.3
        if kind == "capsule":
            sz[2] = 0.0
        rb = float(np.linalg.norm(sz)) if kind == "box" else float(sz[0] + sz[1])
        mx.append(tuple(float(x) for x in sz))
        reach.append(1.3 * (float(np.linalg.norm(pos)) + rb) + 0.01)
    return tuple(mx), tuple(reach)


_MODEL_CACHE = {}


def load_model(variant):
    """(engine MjModel, reference MjModel (MuJoCo's equivalent: the converter's source), foot pairs, meta) of a model
    variant "name[+transform...]"; fresh copies on every call."""
    import mujoco
    name, *tr = variant.split("+")
    key = MODELS[name][0]
    if key not in _MODEL_CACHE:
        meta = {}
        if key.startswith("microduck_spheres4") or key == "microduck_body_m15":
            stem = "microduck_body_m15" if key == "microduck_body_m15" else "microduck_spheres4"
            root = REPO / "fixtures/robots/microduck"
            meta = json.loads((root / f"{stem}.json").read_text())
            fp = list(meta["foot_pairs"])
            if key.endswith("+pool") or key.endswith("+pool+box"):
                m0 = mujoco.MjModel.from_xml_path(str(root / f"{stem}.xml"))
                spec = mujoco.MjSpec.from_file(str(root / f"{stem}.xml"))
                _with_pool(spec, m0, fp)
                if key.endswith("+box"):
                    _with_box(spec, m0, fp)
                m = spec.compile()
                fp = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_PAIR, m0.pair(p).name) for p in meta["foot_pairs"]]
                meta = dict(meta, object_body="obj", pool_geoms=tuple(x[0] for x in POOL_SLOTS))
                if key.endswith("+box"):
                    meta["object_geom"] = "box_collision"
            elif key.endswith("+box"):
                m0 = mujoco.MjModel.from_xml_path(str(root / f"{stem}.xml"))
                spec = mujoco.MjSpec.from_file(str(root / f"{stem}.xml"))
                _with_box(spec, m0, fp)
                m = spec.compile()
                fp = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_PAIR, m0.pair(p).name) for p in meta["foot_pairs"]]
                meta = dict(meta, object_geom="box_collision", object_body="box")
            elif key.endswith("+crate"):
                sys.path.insert(0, str(REPO / "scripts"))
                from forest_terrain_fixture_check import crate_model
                m, m0 = crate_model(root / f"{stem}.xml", meta)
                fp = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_PAIR, m0.pair(p).name) for p in meta["foot_pairs"]]
                meta = dict(meta, crate=True)
            else:
                m = mujoco.MjModel.from_xml_path(str(root / f"{stem}.xml"))
            meta.update(xml=str((root / f"{stem}.xml").relative_to(REPO)), robot=True)
            ref = m
        elif key == "g1":
            m = mujoco.MjModel.from_binary_path(str(REPO / "fixtures/mjlab/g1_train.mjb"))
            meta = json.loads((REPO / "fixtures/mjlab/g1_meta.json").read_text())
            fp, ref = list(meta["foot_pairs"]), m
            meta = dict(meta, robot=True, com_body="torso_link", g1=True)
        elif key == "noslip":
            m = mujoco.MjModel.from_xml_path(str(REPO / "scripts/noslip/models/noslip_grip.xml"))
            m.opt.noslip_iterations, m.opt.noslip_tolerance = NOSLIP["iterations"], NOSLIP["tolerance"]
            fp, ref = [], m
        elif key == "nb128_snake":
            m = mujoco.MjModel.from_xml_path(str(REPO / "scripts/collision/models/nb128_snake.xml"))
            fp, ref = [], m
            meta = dict(meta, init=dict(max_contacts=255))
        else:
            script, scene = key.split(":")
            sys.path.insert(0, str(REPO / "scripts" / "forest"))
            sys.path.insert(0, str(REPO / "scripts" / "eq"))
            mod = __import__(script)
            cv = mod.convert(scene) if script == "fluid_check" else mod.load_scene(scene)
            m, ref, fp = cv.model, cv.original, list(getattr(mod, "FOOT_PAIRS", {}).get(scene, []))
        _MODEL_CACHE[key] = (m, ref, fp, meta)
    m, ref, fp, meta = _MODEL_CACHE[key]
    m, ref = m.__copy__(), (ref.__copy__() if ref is not m else None)
    ref = m if ref is None else ref
    for t in tr:
        for x in {id(m): m, id(ref): ref}.values():
            if t == "noslip":
                x.opt.noslip_iterations, x.opt.noslip_tolerance = NOSLIP["iterations"], NOSLIP["tolerance"]
            elif t == "fluid":
                x.opt.density, x.opt.viscosity = 1000.0, 0.001
            elif t == "nofloss":
                x.dof_frictionloss[:] = 0.0
            elif t == "diagexact":
                x.opt.enableflags = int(x.opt.enableflags) | int(mujoco.mjtEnableBit.mjENBL_DIAGEXACT)
            else:
                raise KeyError(t)
    return m, ref, list(fp), dict(meta)


ROBOTS = ("md", "md_body", "g1", "md_box", "md_crate", "md_pool", "md_pool_box")
RECIPES = {
    "bam": dict(init=dict(actuator="bam"), models=("md", "md_body", "md_box", "md_crate", "md_pool", "g1")),
    "motor": dict(init=dict(actuator="torque_speed"), models=ROBOTS),
    "params": dict(params=("dof_damping",)),
    "params.dof_armature": dict(params=("dof_armature",)),
    "params.bam_friction": dict(params=("bam_friction",), init=dict(actuator="bam"),
                                models=("md", "md_body", "md_box", "md_crate", "md_pool", "g1")),
    "params.bam_floss": dict(params=("dof_frictionloss",)),
    "params.dof_damping": dict(params=("dof_damping",)),
    "params.bam_unverified": dict(params=("foot_solref",)),
    "params.actuator_gains": dict(params=("actuator_kp",), models=ROBOTS),
    "params.sole_thickness": dict(params=("sole_thickness",), models=("md", "g1", "md_box", "md_crate", "md_pool")),
    "params.foot_offset": dict(params=("foot_offset",), models=("g1",)),
    "params.object_size": dict(params=("object_size",), models=("md_box", "md_pool_box")),
    "params.object_pool": dict(params=("object_pool",), models=("md_pool", "md_pool_box")),
    "params.invweight0.per_world": dict(params=("dof_damping",), pkw=dict(invweight0="per_world"),
                                        models=("g1", "muscle", "muscle_spatial", "spatial", "grip", "fluid")),
    "params.invweight0.per_world_mass": dict(params=("body_inertial",), pkw=dict(invweight0="per_world_mass"),
                                             models=("fluid", "md_pool")),
    "terrain": dict(terrain=dict(geoms="feet"), models=ROBOTS),
    "terrain.material": dict(terrain=dict(terrain_material=True), models=ROBOTS),
    "terrain.sand": dict(terrain=dict(terrain_sand=True, terrain_material=True), models=("g1",)),
    "terrain.objects": dict(terrain=dict(objects=2), models=ROBOTS),
    "terrain.object_material": dict(terrain=dict(objects=2, object_material=True), models=ROBOTS),
    "terrain.object_velocity": dict(terrain=dict(objects=2, object_velocity=True), models=ROBOTS),
    "terrain.native": dict(terrain=dict(mode="native"), models=ROBOTS),
    "contact_forces": dict(init=dict(contact_forces=True)),
    "contact_forces.substeps": dict(init=dict(contact_forces="substeps")),
    "foot_wrench": dict(init=dict(foot_wrench=True), models=ROBOTS),
    "contact_frame": dict(init=dict(contact_frame=True)),
    "foot_normal": dict(init=dict(foot_normal=True), models=("g1",)),
    "contact_grad": dict(init=dict(contact_grad=True)),
    "contact_surrogate": dict(init=dict(contact_surrogate=True)),
    "noslip_pairs": dict(init=dict(noslip_pairs="objects"), models=("grip",)),
    "capacity_diag": dict(init=dict(capacity_diag=True)),
    "rollout": dict(init=dict(rollout=True)),
    "fused": dict(env=dict(DK_FOREST_FUSED="1")),
    "latency": dict(env=dict(DK_FOREST_LATENCY="1")),
    "profile": dict(env=dict(DK_FOREST_PROFILE="1")),
    "split_cap": dict(env=dict(DK_FOREST_SPLIT_CAP="64,192")),
    "contact_refresh": dict(env=dict(DK_CONTACT_REFRESH="2")),
    "adj_pool": dict(env=dict(DK_ADJ_POOL="1")),
    "clamp_implicit2": dict(env=dict(DK_CLAMP_IMPLICIT="2")),
    "noslip": dict(model=True, models=("grip",), transform="noslip"),
    "fluid": dict(model=True, models=("fluid",), transform="fluid"),
    "diagexact": dict(model=True, models=(), transform="diagexact"),
    "mimic": dict(pkw=dict(mimic=True), models=("mgrip",)),
    "nv_gt_64": dict(model=True, models=("snake128",)),
    "spatial_text": dict(model=True, models=("spatial", "muscle", "muscle_spatial")),
    "activation": dict(model=True, models=("muscle", "muscle_spatial")),
    "fixtures": dict(model=True, models=("md_crate",)),
}
PRIORITY = ["bam", "activation", "terrain", "terrain.material", "terrain.sand", "terrain.objects",
            "terrain.object_material", "terrain.object_velocity", "terrain.native", "params", "params.dof_armature",
            "params.actuator_gains", "params.sole_thickness", "params.foot_offset", "params.object_size",
            "params.object_pool", "params.invweight0.per_world", "params.invweight0.per_world_mass", "contact_grad", "contact_surrogate",
            "noslip", "noslip_pairs", "latency", "fused", "contact_refresh", "adj_pool", "spatial_text", "fluid", "motor",
            "contact_forces", "contact_forces.substeps", "foot_wrench", "contact_frame", "foot_normal", "rollout",
            "capacity_diag", "nv_gt_64", "fixtures", "split_cap", "clamp_implicit2", "profile", "diagexact", "mimic",
            "params.bam_friction", "params.bam_floss", "params.dof_damping", "params.bam_unverified"]

COVERED = [
    (("bam", "terrain", "terrain.material", "terrain.objects", "contact_forces"),
     "a development check (BAM + terrain + material + object slots)"),
    (("bam", "contact_forces"), "scripts/bam_check.py (Microduck)"),
    (("bam", "torch"), "scripts/bam_check.py --backend torch (Microduck)"),
    (("bam", "tree"), "scripts/bam_check.py on the tree engine (G1)"),
    (("contact_forces", "contact_forces.substeps", "foot_wrench", "contact_frame", "motor"),
     "scripts/contact_forces_check.py (docs/results/contact_forces_forest_v100.json)"),
    (("tree", "contact_forces", "contact_forces.substeps", "foot_wrench", "contact_frame", "motor"),
     "scripts/contact_forces_check.py (docs/results/contact_forces_v100.json)"),
    (("contact_grad", "contact_forces", "contact_forces.substeps", "foot_wrench", "contact_frame"),
     "scripts/forest/contact_vjp_check.py"),
    (("foot_normal", "params.foot_offset", "contact_grad", "terrain", "terrain.sand"),
     "scripts/forest/foot_offset_check.py, scripts/forest/sand_elem_check.py"),
    (("terrain.objects", "terrain.object_velocity", "terrain.object_material", "contact_grad"),
     "scripts/forest_slot_velocity_check.py (object slots: material + velocity + contact_grad)"),
    (("params.object_pool", "terrain", "terrain.objects"),
     "scripts/forest/object_pool_check.py --slots (bitwise the per-object terrain builds)"),
    (("params.material", "contact_grad"),
     "a development check with contact_grad (synthetic scene, pyramidal, condim 3)"),
    (("activation", "spatial_text"), "scripts/forest/muscle_check.py scene spatial"),
    (("noslip", "noslip_pairs"), "scripts/noslip/noslip_check.py"),
    (("noslip", "contact_surrogate"), "scripts/noslip/noslip_sur_check.py"),
    (("terrain", "terrain.native"), "scripts/terrain_check.py (terrain_native in verify.sh)"),
    (("terrain", "torch"), "scripts/terrain_check.py check (PyTorch)"),
    (("terrain", "tree"), "scripts/terrain_check.py (the G1 engine's terrain builds)"),
    (("params", "tree"), "scripts/params_check.py (the G1 engine)"),
    (("bam", "params", "params.dof_armature", "params.bam_friction"),
     "a development check (Microduck, torso_mass / torso_inertia / dof_armature / bam_friction)"),
    (("params", "params.actuator_gains"), "scripts/forest/actuator_gains_check.py"),
    (("params", "params.sole_thickness", "params.invweight0.per_world", "params.object_size"),
     "scripts/forest/body_params_check.py"),
    (("params", "params.object_size"), "scripts/forest/object_size_check.py"),
    (("fixtures", "terrain", "terrain.objects"), "scripts/forest_terrain_fixture_check.py"),
    (("tree", "motor"), "scripts/motor_check.py"),
    (("motor",), "scripts/motor_forest_check.py"),
    (("fused", "rollout"), "a development check (the fused rollout, bitwise the per-step rollout)"),
    (("tree", "torch"), "scripts/torch_ffi_check.py (the G1 engine)"),
]


def recipe(key):
    from nablaengine import compat
    if key in RECIPES:
        return RECIPES[key]
    h = getattr(compat, "PAIR_HINTS", {}).get(key)
    if h is None:
        return None
    return dict(init=dict(h.init), env=dict(h.env), params=tuple(h.params), pkw=dict(h.params_kw),
                terrain=dict(h.terrain), models=tuple(h.models) if h.models else None, model=h.model_property)


def pair_keys():
    """The derivable keys that join the pair plan (axes included; OUT_KEYS are enumerated and left out)."""
    from nablaengine import compat
    return [k for k, f in compat.FEATURES.items() if f.derived]


def closure(keys):
    out, todo = set(keys), list(keys)
    while todo:
        for p in IMPLIES.get(todo.pop(), ()):
            if p not in out:
                out.add(p)
                todo.append(p)
    return out


def synthetic_active(keys):
    """{every derived key: bool}: keys and what they imply, on the forest engine, CUDA and JAX unless keys name
    another engine / backend / interface."""
    from nablaengine import compat
    c = closure(keys)
    if not c & set(ENGINE_KEYS):
        c.add("forest")
    if not c & {"cuda", "metal"}:
        c.add("cuda")
    if not c & set(IFACE_KEYS + query_keys()):
        c.add("jax")
    return {k: k in c for k in pair_keys()} | {k: True for k in c if k not in compat.FEATURES}


def pid(a, b):
    return "+".join(sorted((a, b)))


def classify():
    """{pair id: dict(keys, cls, why)}: cls one of out (by construction), refused, covered, target, left_out."""
    from nablaengine import compat
    keys = pair_keys()
    exclusive_axes = [set(ENGINE_KEYS), {"cuda", "metal"}, set(IFACE_KEYS + query_keys())]
    out_keys = dict(OUT_KEYS, **{k: h.out for k, h in compat.PAIR_HINTS.items() if h.out})
    out = {}
    for a, b in itertools.combinations(keys, 2):
        p = dict(keys=[a, b])
        ab = {a, b}
        if any(len(ab & g) == 2 for g in exclusive_axes):
            p.update(cls="out", why="two values of one axis (engine, backend or interface)")
        elif b in closure([a]) or a in closure([b]):
            p.update(cls="out", why="implied: one key holds whenever the other does (a single feature)")
        elif any(ab <= g for g in EXCLUSIVE):
            p.update(cls="out", why="exclusive: no build has both (one actuator state / one invweight0 mode)")
        elif "tree" in ab and (ab - {"tree"}) & set(FOREST_ONLY_DERIVED):
            p.update(cls="out", why="not applicable: derived on the forest engine only")
        else:
            act = synthetic_active(ab)
            hits = compat.refusals(act)
            if hits:
                p.update(cls="refused", why="refused by the table: " + ", ".join(e.id for e in hits),
                         entries=[e.id for e in hits])
            elif ab & set(out_keys):
                k = sorted(ab & set(out_keys))[0]
                p.update(cls="left_out", why=out_keys[k])
            else:
                cov = [c for ks, c in COVERED if ab <= closure(ks) | {"forest", "cuda", "jax"}]
                sup = [e.id for e in compat.ENTRIES if not e.refused and e.applies(act) and set(e.keys()) <= ab | {
                    "forest", "cuda", "jax"}]
                if cov:
                    p.update(cls="covered", why=cov[0])
                else:
                    p.update(cls="target", why="allowed, no acceptance check names the pair",
                             entries=sup)
                if sup:
                    p["table"] = sup
        out[pid(a, b)] = p
    return out


def realize(build):
    """The concrete arguments of a build (dict(engine, iface, model, options)): features() / init() keyword arguments,
    the environment, the TerrainConfig and PhysicsParams."""
    from nablaengine import actuators
    from nablaengine import terrain as T
    from nablaengine.params import PhysicsParams
    m, ref, fp, meta = load_model(build["model"])
    init, env, fields, pkw, tkw = dict(meta.get("init", {})), {}, [], {}, {}
    for k in build["options"]:
        r = recipe(k)
        if r is None or r.get("model"):
            continue
        init.update(r.get("init", {}))
        env.update(r.get("env", {}))
        fields += [f for f in r.get("params", ()) if f not in fields]
        pkw.update(r.get("pkw", {}))
        tkw.update(r.get("terrain", {}))
    if "terrain.objects" in build["options"] or tkw.get("object_velocity") or tkw.get("object_material"):
        tkw.setdefault("objects", 2)
    if tkw.get("terrain_sand") and "foot_offset" not in fields:
        fields.append("foot_offset")
    if init.get("foot_normal") and "foot_offset" not in fields:
        fields.append("foot_offset")
    act = init.pop("actuator", None)
    if act == "bam":
        init["actuator"] = actuators.resolve("bam")
    elif act == "torque_speed":
        init["actuator"] = actuators.resolve("unitree_g1" if meta.get("g1") else actuators.TorqueSpeed(
            actuators.MotorCurve(**MOTOR_CURVE)))
    if init.get("foot_wrench") is True and not meta.get("g1"):
        init["foot_wrench"] = FEET.get(build["model"].split("+")[0], True)
    if "body_inertial" in fields:
        pkw.setdefault("inertial_bodies", (free_body(m) or meta.get("com_body") or m.body(1).name,))
    if "object_size" in fields:
        g = meta["object_geom"]
        pkw.update(size_geom=g, object_size_max=tuple(float(x) * 1.3 for x in m.geom(g).size))
    if "object_pool" in fields:
        mx, reach = pool_bounds()
        pkw.update(pool_geoms=meta["pool_geoms"], pool_size_max=mx, pool_reach=reach)
    if fields and "actuator_kp" in fields:
        pkw.setdefault("nu", int(m.nu))
    params = PhysicsParams(tuple(fields), **pkw) if fields or pkw.get("mimic") else None
    terrain = T.TerrainConfig(**tkw) if tkw else None
    com_body = meta.get("com_body") if build["engine"] == "tree" or meta.get("g1") else None
    if "params.object_size" in build["options"] or "params.object_pool" in build["options"]:
        com_body = meta.get("object_body")
    return dict(m=m, ref=ref, fp=fp, meta=meta, init=init, env=env, params=params, terrain=terrain,
                com_body=com_body)


MOTOR_CURVE = dict(drive_peak=0.8, drive_intercept=1.2, drive_slope=0.1, brake_peak=1.0, brake_intercept=1.5,
                   brake_slope=0.1)
FEET = {"md": ["ankle_left", "ankle_right"], "md_body": ["ankle_left", "ankle_right"],
        "md_box": ["ankle_left", "ankle_right"], "md_crate": ["ankle_left", "ankle_right"],
        "md_pool": ["ankle_left", "ankle_right"], "md_pool_box": ["ankle_left", "ankle_right"]}


def free_body(m):
    """The first free-floating single body (a free joint, parent the world, no children), or None."""
    import mujoco
    for j in range(m.njnt):
        b = int(m.jnt_bodyid[j])
        if (int(m.jnt_type[j]) == mujoco.mjtJoint.mjJNT_FREE and int(m.body_parentid[b]) == 0
                and not any(int(m.body_parentid[c]) == b for c in range(1, m.nbody) if c != b)):
            return m.body(b).name
    return None


def with_env(kv, fn):
    old = {k: os.environ.get(k) for k in kv}
    os.environ.update(kv)
    try:
        return fn()
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


def build_features(build):
    """compat.features() of the build's arguments ({key: value}), and the realized arguments."""
    from nablaengine import compat, engines
    r = realize(build)
    m = r["m"]
    (engines.prefer_tree if build["engine"] == "tree" else engines.prefer_forest)(m)
    kw = {k: v for k, v in r["init"].items() if k not in ("max_contacts", "max_rows")}
    feats = with_env(r["env"], lambda: compat.features(
        m, interface=build["iface"], backend="cuda", forest=build["engine"] == "forest", foot_pairs=r["fp"],
        terrain=r["terrain"], params=r["params"], **kw))
    return feats, r


MODEL_ORDER = ("md", "md_box", "md_pool", "md_pool_box", "md_crate", "md_body", "muscle", "spatial", "muscle_spatial", "grip", "fluid", "g1",
               "snake128")
MAX_OPTIONS = 5
AXES = set(ENGINE_KEYS) | set(IFACE_KEYS) | {"cuda"}


def option_keys():
    """The keys a build can turn on (recipes and registered hints), in priority order."""
    from nablaengine import compat
    extra = [k for k in getattr(compat, "PAIR_HINTS", {}) if k not in PRIORITY]
    return [k for k in PRIORITY + extra if recipe(k) is not None]


def variants(keys, engine):
    """Model variants (name[+transform]) that may carry keys on engine, in MODEL_ORDER."""
    out = []
    for name in MODEL_ORDER + tuple(n for n in MODELS if n not in MODEL_ORDER):
        if engine not in MODELS[name][1] or not all((REPO / f).is_file() for f in MODEL_FILES.get(name, ())):
            continue
        tr, ok = [], True
        for k in keys:
            r = recipe(k)
            if r is None:
                ok = False
                break
            allowed = r.get("models")
            if allowed is None or name in allowed:
                continue
            if r.get("transform"):
                tr.append(r["transform"])
                continue
            ok = False
            break
        if ok:
            out.append("+".join([name] + sorted(set(tr))))
    return out


def evaluate(build):
    """(ok, active derived keys, why) of a build: its keys all active and compat.check() not refusing."""
    from nablaengine import compat
    try:
        feats, _ = build_features(build)
    except Exception as e:
        return False, set(), f"{type(e).__name__}: {e}"
    act = {k for k, v in feats.items() if v and k in compat.FEATURES and compat.FEATURES[k].derived}
    miss = [k for k in build["options"] if k not in act]
    if miss:
        return False, act, f"not active: {miss}"
    hits = compat.refusals(feats)
    if hits:
        return False, act, "refused: " + ", ".join(e.id for e in hits)
    if "bam" not in build["options"]:
        from nablaengine import engines
        from nablaengine.model import capability
        r = realize(build)
        (engines.prefer_tree if build["engine"] == "tree" else engines.prefer_forest)(r["m"])
        try:
            engines.require(r["m"], r["fp"], r["com_body"], "compat_pairs")
        except capability.UnsupportedModel as e:
            return False, act, f"model check: {str(e).splitlines()[0][:200]}"
    return True, act, ""


ALIASES = {
    "params.forest_only": ("params.actuator_gains", "params.sole_thickness", "params.invweight0.per_world",
                           "params.object_size", "params.object_pool"),
    "params.invweight0.any": ("params.invweight0.per_world", "params.invweight0.per_world_mass"),
}


def alias_options(keys):
    """The option sets that turn keys on: each aggregate key replaced by one of its members."""
    al = [k for k in keys if k in ALIASES and recipe(k) is None]
    rest = [k for k in keys if k not in al]
    if not al:
        return [keys]
    return [sorted(set(rest) | set(c)) for c in itertools.product(*(ALIASES[k] for k in al))]


def build_id(b):
    s = json.dumps([b["engine"], b["iface"], b["model"], sorted(b["options"])])
    return hashlib.sha1(s.encode()).hexdigest()[:10]


def make_plan(max_builds=None, seeds_only=False, log=print, done=()):
    """The plan; done: target pairs a finished build already verified (not planned again)."""
    pairs = classify()
    targets = {p for p, v in pairs.items() if v["cls"] == "target"} - set(done)
    opts = option_keys()
    prio = {k: i for i, k in enumerate(opts)}
    covered, builds, unreachable = set(), [], {}

    def rank(p):
        a, b = pairs[p]["keys"]
        return (min(prio.get(a, 99), prio.get(b, 99)), max(prio.get(a, 99), prio.get(b, 99)), p)

    def covers(active):
        return {pid(a, b) for a, b in itertools.combinations(sorted(active), 2)} & targets

    for p in sorted(targets, key=rank):
        if p in covered:
            continue
        ab = set(pairs[p]["keys"])
        engine = "tree" if "tree" in ab else "forest"
        iface = "torch" if "torch" in ab else "jax"
        keys0 = sorted(ab - AXES)
        if not keys0:
            continue
        best, why = None, []
        for keys in alias_options(keys0):
            for v in variants(keys, engine):
                b = dict(engine=engine, iface=iface, model=v, options=keys)
                ok, act, w = evaluate(b)
                if ok and set(keys0) <= act:
                    best = (b, act)
                    break
                why.append(f"{v} {keys}: {w}")
            if best:
                break
        if best is None:
            unreachable[p] = why[:4] or ["no model in MODELS carries these keys"]
            continue
        b, act = best
        if not seeds_only:
            for k in opts:
                if len(b["options"]) >= MAX_OPTIONS:
                    break
                if k in b["options"] or k in act or recipe(k).get("model"):
                    continue
                if recipe(k).get("models") is not None and b["model"].split("+")[0] not in recipe(k)["models"]:
                    continue
                if not ({pid(k, x) for x in act} & (targets - covered)):
                    continue
                b2 = dict(b, options=sorted(b["options"] + [k]))
                ok, act2, _ = evaluate(b2)
                if ok and len(covers(act2) - covered) > len(covers(act) - covered):
                    b, act = b2, act2
        b["active"] = sorted(act)
        b["covers"] = sorted(covers(act))
        b["new"] = sorted(covers(act) - covered)
        b["id"] = build_id(b)
        covered |= covers(act)
        builds.append(b)
        log(f"build {len(builds)} {b['id']} {engine}/{iface} {b['model']} {b['options']}: +{len(b['new'])} pairs")
    for p in targets - covered:
        ab = set(pairs[p]["keys"])
        if ab <= AXES and any(ab <= set(b["active"]) for b in builds):
            covered.add(p)
            for b in builds:
                if ab <= set(b["active"]):
                    b["covers"] = sorted(set(b["covers"]) | {p})
                    break
    left = targets - covered
    for p in left:
        if p in done:
            continue
        why = unreachable.get(p, ["not reached"])
        if why and all(": model check: " in w for w in why):
            pairs[p]["cls"] = "refused_elsewhere"
            import re
            pairs[p]["why"] = "the model checks refuse it on every candidate model: " + re.sub(
                r"'([A-Z])(\d+[a-z]?)'", r"'capability \1-\2'", why[0])
        else:
            pairs[p]["cls"] = "left_out"
            pairs[p]["why"] = "no build: " + "; ".join(why)
    if max_builds and len(builds) > max_builds:
        for b in builds[max_builds:]:
            for p in b["new"]:
                pairs[p]["cls"] = "left_out"
                pairs[p]["why"] = f"beyond the plan's {max_builds} builds (priority order)"
        builds = builds[:max_builds]
    return dict(pairs=pairs, builds=builds, max_options=MAX_OPTIONS)


def cmd_plan(a):
    t0 = time.time()
    done = set()
    if a.resume and RESULTS.is_file():
        pairs0 = classify()
        for r in load_results().values():
            if r.get("active") and ((verdict(r) or "").startswith(("pass", "fail")) or r.get("isolation")):
                done |= result_covers(r, pairs0)
    plan = make_plan(a.max_builds, log=print if a.verbose else (lambda *x: None), done=done)
    plan["resumed_from_pairs"] = len(done)
    RUNS.mkdir(parents=True, exist_ok=True)
    PLAN.write_text(json.dumps(plan, indent=1))
    cls = {}
    for v in plan["pairs"].values():
        cls[v["cls"]] = cls.get(v["cls"], 0) + 1
    print(json.dumps(dict(pairs=len(plan["pairs"]), by_class=cls, builds=len(plan["builds"]),
                          seconds=round(time.time() - t0, 1))))



GATES = {
    "fwd_mjw": 1e-5,
    "fwd_c": 1e-4,
    "fwd_bam": 1e-5,
    "grad_c": 1e-3,
    "grad_bam": 3e-4,
    "grad_self": 2e-2,
}
NO_REFERENCE = {
    "motor": "torque-speed limits (motor_check's reference emulates ctrl' in MuJoCo Warp; not composed here)",
    "contact_refresh": "collision every 2nd substep (contact_refresh_check's own k-refresh MuJoCo C pipeline)",
    "clamp_implicit2": "DK_CLAMP_IMPLICIT=2 has no MuJoCo counterpart (clamp_implicit_check: finite only)",
    "mimic": "the exact coupling has no MuJoCo counterpart (scripts/forest/mimic_check.py: the reduced-coordinate "
             "reference)",
}
GRAD_SELF = {}
ITERATIONS = 50
SUBSTEPS = 4
SLOT = dict(pos=(0.12, 0.0, 0.0), half=(0.05, 0.05, 0.008))


def terrain_scene(variant, r):
    """(reference MjModel with the terrain, engine Terrain): the robot with its floor replaced by the test terrain of
    fixtures/mjlab/g1_terrain_feet.mjb (scripts/terrain/make_scene.py: stairs, a box, a heightfield away from the
    states, a ground box), pairs between the terrain and the robot's foot geoms with the foot-floor pairs' parameters,
    and, with object slots, a static box at slot 0's pose paired the same way."""
    import mujoco
    from nablaengine import terrain as T
    name = variant.split("+")[0]
    g1scene = mujoco.MjModel.from_binary_path(str(REPO / "fixtures/mjlab/g1_terrain_feet.mjb"))
    ter = T.Terrain.from_model(g1scene)
    if name == "g1":
        scene = g1scene
    else:
        m0, fp = r["m"], r["fp"]
        root = REPO / "fixtures/robots/microduck"
        stem = "microduck_body_m15" if name == "md_body" else "microduck_spheres4"
        spec = mujoco.MjSpec.from_file(str(root / f"{stem}.xml"))
        base = (mujoco.MjModel.from_xml_path(str(root / f"{stem}.xml")),
                json.loads((root / f"{stem}.json").read_text())["foot_pairs"])
        if name in ("md_pool", "md_pool_box"):
            _with_pool(spec, *base)
        if name in ("md_box", "md_pool_box"):
            _with_box(spec, *base)
        plane = {g.name for g in spec.geoms if g.type == mujoco.mjtGeom.mjGEOM_PLANE}
        feet = {}
        for p in fp:
            g = int(m0.pair_geom2[p]) if m0.geom_bodyid[m0.pair_geom1[p]] == 0 else int(m0.pair_geom1[p])
            feet[m0.geom(g).name] = p
        for pr in list(spec.pairs):
            if plane & {pr.geomname1, pr.geomname2}:
                spec.delete(pr)
        for n in plane:
            spec.delete(spec.geom(n))
        tn = ter.add_to_spec(spec)
        if r["terrain"] is not None and r["terrain"].objects:
            spec.worldbody.add_geom(name="slot0", type=mujoco.mjtGeom.mjGEOM_BOX, size=list(SLOT["half"]),
                                    pos=[SLOT["pos"][0], SLOT["pos"][1], SLOT["half"][2]])
            tn.append("slot0")
        for g, p in feet.items():
            pp = m0.pair(p)
            for t in tn:
                spec.add_pair(name=f"{g}__{t}", geomname1=g, geomname2=t, condim=int(pp.dim[0]),
                              friction=list(pp.friction), solref=list(pp.solref), solimp=list(pp.solimp))
        scene = spec.compile()
    for f in ("noslip_iterations", "noslip_tolerance", "density", "viscosity", "enableflags"):
        setattr(scene.opt, f, getattr(r["m"].opt, f))
    return scene, ter


def corpus(m, n, seed, q0=None):
    """(qpos, qvel, ctrl, act) float32: MuJoCo C rollouts of m from q0 (default qpos0 or the first key) with random
    velocities and controls in the control range (connect_check.corpus's recipe), states every 10 steps after 0.1 s."""
    import mujoco
    rng = np.random.default_rng(seed)
    d = mujoco.MjData(m)
    if q0 is None:
        q0 = m.key_qpos[0].copy() if m.nkey else m.qpos0.copy()
    lo, hi = np.full(m.nu, -1.0), np.full(m.nu, 1.0)
    for a in range(m.nu):
        if m.actuator_ctrllimited[a]:
            lo[a], hi[a] = m.actuator_ctrlrange[a]
    Q, V, U, A = [], [], [], []
    while len(Q) < n:
        mujoco.mj_resetData(m, d)
        d.qpos[:] = q0
        d.qvel[:] = rng.normal(0, 0.3, m.nv)
        t, k = 0.0, 0
        while t < 0.5 and len(Q) < n:
            if k % 50 == 0:
                d.ctrl[:] = rng.uniform(lo, hi) if m.nu else d.ctrl
            mujoco.mj_step(m, d)
            t, k = t + m.opt.timestep, k + 1
            if not np.isfinite(d.qvel).all():
                break
            if t >= 0.1 and k % 10 == 0:
                Q.append(d.qpos.copy()); V.append(d.qvel.copy()); U.append(d.ctrl.copy()); A.append(d.act.copy())
    f = lambda x: np.asarray(x, np.float32)
    return f(Q), f(V), f(U), f(A)


STANDALONE_ARMATURE = "a standalone free body's dofs keep the model's dof_armature (C and MuJoCo Warp differ there)"


def standalone_free_dofs(m):
    """The first dofs of the free joints whose kinematic tree has exactly 6 dofs (standalone free bodies)."""
    import mujoco
    out = []
    for j in range(m.njnt):
        if int(m.jnt_type[j]) == mujoco.mjtJoint.mjJNT_FREE:
            d0 = int(m.jnt_dofadr[j])
            if int(m.tree_dofnum[int(m.dof_treeid[d0])]) == 6:
                out.append(d0)
    return out


def world_values(build, r, B, seed):
    """{field: (B, w)}: the per-world parameter values: dof_damping, dof_armature and actuator_kp drawn around the
    model's (a standalone free body's armature at the model's: STANDALONE_ARMATURE), every other field at the model's
    own value (sole_thickness 0, foot_offset 0, ...)."""
    P, m = r["params"], r["m"]
    if not P:
        return {}
    rng = np.random.default_rng(seed + 7)
    d = P.defaults(m, r["fp"], r["com_body"])
    out = {}
    for f, (o, w) in P.layout(m.nv).items():
        v = np.broadcast_to(np.asarray(d[f], np.float64).reshape(1, -1), (B, w)).copy()
        if f == "dof_damping":
            v = v * rng.uniform(0.5, 1.5, (B, w)) + rng.uniform(0.0, 0.05, (B, w))
        elif f == "dof_armature":
            v = v * rng.uniform(0.8, 1.2, (B, w)) + rng.uniform(0.0, 0.002, (B, w))
            for d0 in standalone_free_dofs(m):
                v[:, d0:d0 + 6] = np.asarray(d[f], np.float64).reshape(-1)[d0:d0 + 6]
        elif f in ("actuator_kp", "bam_friction"):
            v = v * rng.uniform(0.8, 1.2, (B, w))
        out[f] = v
    return out


def com_input(info, r, vals, B):
    """The com input (B, com_words): zero COM offset and fixture placements, slot 0 the static box and the other slots
    absent, zero slot velocities, slot materials the foot-floor pair's, the per-world parameters."""
    from nablaengine import terrain as T
    lay = {k: tuple(v) for k, v in info["com_layout"].items()}
    com = np.zeros((B, int(info["com_words"])), np.float32)
    if "objects" in lay:
        o, w = lay["objects"]
        k = w // T.OBJ_WORDS
        obj = np.zeros((B, k, T.OBJ_WORDS), np.float32)
        obj[:, 0] = T.box_object((SLOT["pos"][0], SLOT["pos"][1], SLOT["half"][2]), np.eye(3), SLOT["half"])
        com[:, o:o + w] = obj.reshape(B, -1)
    if "object_material" in lay:
        o, w = lay["object_material"]
        pp = r["m"].pair(r["fp"][0]) if r["fp"] else None
        row = T.slot_material(float(pp.friction[0]), tuple(pp.solref), tuple(pp.solimp)) if pp else T.slot_material()
        com[:, o:o + w] = np.tile(np.asarray(row, np.float32).ravel(), (B, w // np.asarray(row).size))
    for f, v in vals.items():
        o, w = lay[f"params.{f}"]
        com[:, o:o + w] = v
    return com


class Eng:
    """The build's interface (jax_ffi or torch_ffi) on NumPy inputs."""

    def __init__(self, iface):
        self.iface = iface
        if iface == "jax":
            from nablaengine import jax_ffi as ffi
        else:
            from nablaengine import torch_ffi as ffi
        self.ffi = ffi

    def t(self, x, dtype=np.float32):
        if self.iface == "jax":
            import jax.numpy as jnp
            return jnp.asarray(np.ascontiguousarray(x, dtype))
        import torch
        return torch.from_numpy(np.ascontiguousarray(x, dtype)).cuda()

    def n(self, x):
        return np.asarray(x) if self.iface == "jax" else x.detach().cpu().numpy()

    def forward(self, x, act=None, **kw):
        a = [self.t(x[k]) for k in ("qpos", "qvel", "warm", "ctrl", "friction", "com")]
        o = self.ffi.forward(*a, iterations=ITERATIONS, substeps=SUBSTEPS, act=None if act is None else self.t(act),
                             **kw)
        return [self.n(y) for y in o]

    def step(self, x, act=None, **kw):
        a = [self.t(x[k]) for k in ("qpos", "qvel", "warm", "ctrl", "friction", "com")]
        o = self.ffi.step(*a, iterations=ITERATIONS, substeps=SUBSTEPS, act=None if act is None else self.t(act), **kw)
        return [self.n(y) for y in o]

    def vjp(self, x, yq, yv, act=None, contacts_cot=None, **kw):
        """(outputs, g_qpos, g_qvel, g_ctrl) of L = yq . qpos' + yv . qvel' (+ the contact table's cotangent) in the
        exact mode (clamp_kv 1, normal 0)."""
        kw = dict(clamp_kv=1, normal=0, **kw)
        con = contacts_cot is not None
        if self.iface == "jax":
            import jax
            import jax.numpy as jnp
            ffi = self.ffi
            w, fr, com = self.t(x["warm"]), self.t(x["friction"]), self.t(x["com"])
            ac = None if act is None else self.t(act)

            def f(q, v, u):
                o = ffi.step(q, v, w, u, fr, com, iterations=ITERATIONS, substeps=SUBSTEPS, act=ac, contacts=con, **kw)
                L = (jnp.asarray(yq, jnp.float32) * o[0]).sum() + (jnp.asarray(yv, jnp.float32) * o[1]).sum()
                if con:
                    L = L + (jnp.asarray(contacts_cot, jnp.float32) * o[-1]).sum()
                return L, o
            (_, o), g = jax.value_and_grad(f, argnums=(0, 1, 2), has_aux=True)(
                self.t(x["qpos"]), self.t(x["qvel"]), self.t(x["ctrl"]))
            return [np.asarray(y) for y in o], [np.asarray(y, np.float64) for y in g]
        import torch
        xs = [self.t(x[k]).requires_grad_() for k in ("qpos", "qvel", "ctrl")]
        o = self.ffi.step(xs[0], xs[1], self.t(x["warm"]), xs[2], self.t(x["friction"]), self.t(x["com"]),
                          iterations=ITERATIONS, substeps=SUBSTEPS, act=None if act is None else self.t(act),
                          contacts=con, **kw)
        L = (self.t(yq) * o[0]).sum() + (self.t(yv) * o[1]).sum()
        if con:
            L = L + (self.t(contacts_cot) * o[-1]).sum()
        L.backward()
        return [y.detach().cpu().numpy() for y in o], [z.grad.detach().cpu().numpy().astype(np.float64) for z in xs]

    def diagnostics(self):
        return self.ffi.read_diagnostics()


def _finite(*xs):
    return bool(all(np.isfinite(np.asarray(x, np.float64)).all() for x in xs))


def stats(x):
    x = np.asarray(x, np.float64).ravel()
    x = x[np.isfinite(x)] if len(x) else x
    if not len(x):
        return None
    return dict(median=float(np.median(x)), p90=float(np.quantile(x, 0.9)), p99=float(np.quantile(x, 0.99)),
                max=float(x.max()), n=int(len(x)))


def nrel(x, ref, floor=1e-6):
    x, ref = np.asarray(x, np.float64), np.asarray(ref, np.float64)
    return np.linalg.norm(x - ref, axis=-1) / np.maximum(np.linalg.norm(ref, axis=-1), floor)


def crel(x, ref):
    x, ref = np.asarray(x, np.float64), np.asarray(ref, np.float64)
    return (np.abs(x - ref) / np.maximum(np.abs(ref), 1.0)).max(axis=-1)


def free_quats(m):
    import mujoco
    return [int(m.jnt_qposadr[j]) + 3 + k for j in range(m.njnt) if int(m.jnt_type[j]) == mujoco.mjtJoint.mjJNT_FREE
            for k in range(4)]


def ball_quats(m):
    import mujoco
    return [int(m.jnt_qposadr[j]) + k for j in range(m.njnt) if int(m.jnt_type[j]) == mujoco.mjtJoint.mjJNT_BALL
            for k in range(4)]


BAM_REF_FIELDS = ("torso_mass", "torso_inertia", "dof_armature", "bam_friction")


class CRef:
    """Float64 MuJoCo C on the reference model, one world at a time, with the world's parameters set on the model
    (dof_damping, dof_armature, actuator_kp: gainprm[0], biasprm[1] = -kp), its foot friction, and (bam) the
    bam.Reference servo model around it."""

    def __init__(self, ref, fp_ref, vals, fr, bam=None, tight=False, consts=None, ns_pairs=None, com_body=None):
        import mujoco
        self.ns_pairs = ns_pairs
        self.m = ref.__copy__()
        self.m.opt.iterations = max(ITERATIONS, 200 if tight else 0)
        if tight:
            self.m.opt.tolerance, self.m.opt.ls_tolerance = 1e-12, 1e-12
        self.m.opt.disableflags |= int(mujoco.mjtDisableBit.mjDSBL_CLAMPCTRL)
        self.bam = None
        if bam is not None:
            from nablaengine.actuators import bam as B
            self.bam = B.Reference(self.m, bam)
            self.bam.m.opt.iterations = self.m.opt.iterations
            self.bam.m.opt.tolerance, self.bam.m.opt.ls_tolerance = self.m.opt.tolerance, self.m.opt.ls_tolerance
            self.bam.m.opt.disableflags = self.m.opt.disableflags
        self.d = mujoco.MjData(self.m)
        self.fp, self.vals, self.fr, self.consts = fp_ref, vals, fr, consts or {}
        self.com_body = com_body
        self.base = {k: getattr(self.m, k).copy() for k in ("dof_damping", "dof_armature", "actuator_gainprm",
                                                             "actuator_biasprm", "pair_friction", "body_invweight0",
                                                             "dof_invweight0")}

    def _set(self, i):
        m = self.m
        for k, v in self.base.items():
            getattr(m, k)[:] = v
        for p in self.fp:
            m.pair_friction[p, :2] = self.fr[i]
        v = self.vals
        if "dof_damping" in v:
            m.dof_damping[:] = v["dof_damping"][i]
        if "dof_armature" in v:
            m.dof_armature[:] = v["dof_armature"][i]
        if "actuator_kp" in v:
            m.actuator_gainprm[:, 0] = v["actuator_kp"][i]
            m.actuator_biasprm[:, 1] = -v["actuator_kp"][i]
        for k, c in self.consts.items():
            getattr(m, k)[:] = c[i]

    def step(self, i, q, v, u, act=None, warm=None):
        import mujoco
        self._set(i)
        if self.bam is not None:
            self.bam.set_params({k: v[i] for k, v in self.vals.items() if k in BAM_REF_FIELDS}, self.com_body)
            q1, v1, _, a1 = self.bam.step(q, v, np.zeros(self.m.nv) if warm is None else warm, u, act, SUBSTEPS)
            return q1, v1, a1
        m, d = self.m, self.d
        mujoco.mj_resetData(m, d)
        d.qpos[:], d.qvel[:], d.ctrl[:] = q, v, u
        if m.na and act is not None:
            d.act[:] = act[:m.na]
        for _ in range(SUBSTEPS):
            if self.ns_pairs is None:
                mujoco.mj_step(m, d)
            else:
                sys.path.insert(0, str(REPO / "scripts" / "noslip"))
                import noslip_ref
                noslip_ref.step(m, d, int(m.opt.noslip_iterations), float(m.opt.noslip_tolerance), self.ns_pairs)
        return d.qpos.copy(), d.qvel.copy(), d.act.copy()


def invweight_consts(r, ref, vals, B):
    """{body_invweight0, dof_invweight0: per-world arrays} of a PhysicsParams(invweight0='per_world' /
    'per_world_mass') build: MuJoCo's mj_setConst on the reference model with the world's values (body_params_check's
    semantics); {} otherwise."""
    import mujoco
    P = r["params"]
    if not P or getattr(P, "invweight0", "model") == "model":
        return {}
    bw, dw = [], []
    for i in range(B):
        mm = ref.__copy__()
        if "dof_damping" in vals:
            mm.dof_damping[:] = vals["dof_damping"][i]
        if "dof_armature" in vals:
            mm.dof_armature[:] = vals["dof_armature"][i]
        if "actuator_kp" in vals:
            mm.actuator_gainprm[:, 0] = vals["actuator_kp"][i]
            mm.actuator_biasprm[:, 1] = -vals["actuator_kp"][i]
        mujoco.mj_setConst(mm, mujoco.MjData(mm))
        bw.append(mm.body_invweight0.copy())
        dw.append(mm.dof_invweight0.copy())
    return dict(body_invweight0=np.asarray(bw), dof_invweight0=np.asarray(dw))


def run_mjw(work, ref, x, vals, fp, act):
    """MuJoCo Warp 3.17's control step (scripts/compat_pairs.py _mjw in a subprocess) on the reference model with the
    per-world parameters as batched model fields."""
    import mujoco
    work = Path(work)
    mm = ref.__copy__()
    mm.opt.iterations = ITERATIONS
    mujoco.mj_saveModel(mm, str(work / "ref.mjb"), None)
    np.savez(work / "mjw_in.npz", qpos=x["qpos"], qvel=x["qvel"], ctrl=x["ctrl"], friction=x["friction"],
             act=act if act is not None else np.zeros((len(x["qpos"]), 0), np.float32), fp=np.asarray(fp, np.int64),
             **{f"val_{k}": v for k, v in vals.items()})
    mp = (work / "mjw_python").read_text().strip() if (work / "mjw_python").is_file() else sys.executable
    r = subprocess.run([mp, str(Path(__file__).resolve()), "_mjw", str(work)], capture_output=True,
                       text=True, env={**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false"})
    if r.returncode:
        raise RuntimeError("MuJoCo Warp reference: " + (r.stderr or r.stdout)[-2000:])
    js = [ln for ln in r.stdout.splitlines() if ln.startswith("{")]
    if not js:
        raise RuntimeError("MuJoCo Warp reference: no result line: " + (r.stdout + r.stderr)[-2000:])
    return dict(np.load(work / "mjw_out.npz")), json.loads(js[-1])


def cmd_mjw(a):
    import mujoco
    import warp as wp
    import mujoco_warp as mjw
    work = Path(a.work)
    m = mujoco.MjModel.from_binary_path(str(work / "ref.mjb"))
    z = dict(np.load(work / "mjw_in.npz"))
    B = len(z["qpos"])
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, mujoco.MjData(m), nworld=B, nconmax=max(256, 4 * m.npair), njmax=2048)
    fp = list(z["fp"])
    if fp:
        pfr = np.tile(m.pair_friction, (B, 1, 1)).astype(np.float32)
        for p in fp:
            pfr[:, p, :2] = z["friction"][:, None]
        mw.pair_friction = wp.array(pfr, dtype=mw.pair_friction.dtype)
    if "val_dof_damping" in z:
        mw.dof_damping = wp.array(z["val_dof_damping"].astype(np.float32), dtype=float)
    if "val_dof_armature" in z:
        mw.dof_armature = wp.array(z["val_dof_armature"].astype(np.float32), dtype=float)
    if "val_actuator_kp" in z:
        g = np.tile(m.actuator_gainprm, (B, 1, 1)).astype(np.float32)
        b = np.tile(m.actuator_biasprm, (B, 1, 1)).astype(np.float32)
        g[:, :, 0] = z["val_actuator_kp"]
        b[:, :, 1] = -z["val_actuator_kp"]
        mw.actuator_gainprm = wp.array(g, dtype=mw.actuator_gainprm.dtype)
        mw.actuator_biasprm = wp.array(b, dtype=mw.actuator_biasprm.dtype)
    if "val_dof_invweight0" in z:
        mw.dof_invweight0 = wp.array(z["val_dof_invweight0"].astype(np.float32), dtype=float)
        mw.body_invweight0 = wp.array(z["val_body_invweight0"].astype(np.float32), dtype=wp.vec2)
    for k in ("qpos", "qvel", "ctrl") + (("act",) if m.na else ()):
        wp.copy(getattr(dw, k), wp.array(np.ascontiguousarray(z[k][:, :getattr(m, "na") if k == "act" else None],
                                                              np.float32)))
    wp.copy(dw.qacc_warmstart, wp.zeros((B, m.nv), dtype=float))
    for _ in range(SUBSTEPS):
        mjw.step(mw, dw)
    nacon = int(dw.nacon.numpy()[0])
    ncon = np.bincount(dw.contact.worldid.numpy()[:nacon], minlength=B)
    np.savez(work / "mjw_out.npz", qpos=dw.qpos.numpy(), qvel=dw.qvel.numpy(),
             act=dw.act.numpy() if m.na else np.zeros((B, 0)), ncon=ncon)
    print(json.dumps(dict(mujoco=mujoco.__version__, mujoco_warp=getattr(mjw, "__version__", "?"), nworld=B,
                          contacts_mean=float(ncon.mean()))))


def documented_refusals(text):
    """The refused table entries whose message (up to its first placeholder) or guard fragment the error text holds:
    a refusal by a documented-only key (the model's structure, a compile-time switch) the plan cannot derive."""
    from nablaengine import compat
    out = []
    for e in compat.ENTRIES:
        if not e.refused:
            continue
        frags = [e.message.split("{")[0].strip()] + ([e.match] if e.match else [])
        msg = frags[0]
        n = next((k for k in range(len(msg), 44, -1) if msg[:k] in text), 0)
        parts = [w.strip(" :") for x in msg.split("...") for w in x.split(": ")]
        dots = "..." in msg and all(len(x) >= 6 and x in text for x in parts)
        if any(len(f) >= 25 and f in text for f in frags) or n >= 45 or dots:
            out.append(e.id)
    return out


def _short(e, n=600):
    return f"{type(e).__name__}: {str(e)[:n]}"


def run_one(build, work, res, flush):
    """L1, L2, L3 of one build into res (flush(res) after every level)."""
    import mujoco
    from nablaengine import compat, engines
    feats, r = build_features(build)
    m, fp, meta = r["m"], r["fp"], r["meta"]
    (engines.prefer_tree if build["engine"] == "tree" else engines.prefer_forest)(m)
    act_keys = sorted(k for k, v in feats.items() if v and k in compat.FEATURES and compat.FEATURES[k].derived)
    res["active"] = act_keys
    l1 = res["L1"] = dict(ok=False)
    try:
        compat.check(feats, "compat_pairs")
    except compat.Incompatible as e:
        l1.update(status="refused-by-table", error=_short(e))
        return flush(res)
    eng = Eng(build["iface"])
    t0 = time.time()
    try:
        kw = dict(model=m, foot_pairs=fp, terrain=r["terrain"], params=r["params"], com_body=r["com_body"], **r["init"])
        info = eng.ffi.init(**kw)
    except Exception as e:
        msg = _short(e, 1500)
        doc = documented_refusals(str(e))
        guard = isinstance(e, (ValueError, NotImplementedError, TypeError))
        st = "refused-documented" if doc else ("refused-by-guard" if guard else "build-error")
        l1.update(status=st, error=msg, trace=traceback.format_exc()[-3000:], entries=doc)
        return flush(res)
    (work / "built").write_text("1")
    l1.update(ok=True, status="pass", seconds=round(time.time() - t0, 1), engine=info.get("engine"),
              act_words=int(info.get("act_words", 0)), com_words=int(info["com_words"]),
              maxcon=info.get("maxcon"), nefc=info.get("nefc"))
    flush(res)
    scene, ter = None, None
    if r["terrain"] is not None:
        scene, ter = terrain_scene(build["model"], r)
        eng.ffi.set_terrain(ter)
    ref = scene if scene is not None else r["ref"]
    fp_ref = [] if scene is not None else fp
    B = B_STATES
    q0 = np.asarray(meta["init_qpos"]) if meta.get("init_qpos") and ref.nq == len(meta["init_qpos"]) else None
    if q0 is None and meta.get("init_qpos") and ref.nq == len(meta["init_qpos"]) + 7:
        q0 = np.concatenate([meta["init_qpos"], [0.25, 0.0, 0.05, 1.0, 0.0, 0.0, 0.0]])
    Q, V, U, A = corpus(ref, B, seed=0, q0=q0)
    if ref.nq != m.nq:
        raise RuntimeError(f"reference nq {ref.nq} != engine nq {m.nq}")
    fr0 = float(m.pair_friction[fp[0], 0]) if fp else 1.0
    vals = world_values(build, r, B, 0)
    x = dict(qpos=Q, qvel=V, warm=np.zeros((B, m.nv), np.float32), ctrl=U, friction=np.full(B, fr0, np.float32),
             com=com_input(info, r, vals, B))
    bam = r["init"]["actuator"].bam if "bam" in act_keys else None
    act = None
    if "bam" in act_keys:
        from nablaengine.actuators import bam as BM
        act = BM.initial_state(m.nv, B, vin0=7.4, drop=0.1)
    elif int(info.get("act_words", 0)):
        act = np.zeros((B, int(info["act_words"])), np.float32)
        act[:, :A.shape[1]] = A
    l2 = res["L2"] = dict(ok=False)
    try:
        eng.diagnostics()
        o = eng.forward(x, act=act)
        info_arr = next(y for y in o if np.asarray(y).dtype == np.int32 and np.asarray(y).ndim == 2)
        q1, v1 = o[0], o[1]
        rng = np.random.default_rng(3)
        yq, yv = rng.standard_normal((B, m.nq)), rng.standard_normal((B, m.nv))
        so, g = eng.vjp(x, yq, yv, act=act)
        d = eng.diagnostics()
        l2.update(fwd_finite=_finite(q1, v1), grad_finite=_finite(*g),
                  step_equals_forward=bool(np.array_equal(so[0], q1) and np.array_equal(so[1], v1)),
                  overflow_worlds=int((info_arr[:, 3] & 20 != 0).sum()),
                  contacts_mean=float(info_arr[:, 1].mean()),
                  diagnostics={k: d.get(k, 0) for k in ("replay_mismatch_worlds", "fwd_contact_overflow_worlds",
                                                       "fwd_row_overflow_worlds", "nonfinite_rows",
                                                       "fwd_unsupported_worlds")})
        extra = {}
        if "contact_forces" in act_keys:
            co = eng.step(x, act=act, contacts=True)
            extra["contact_table_finite"] = _finite(co[-1])
            if "contact_grad" in act_keys:
                cc = rng.standard_normal(np.shape(co[-1]))
                _, gc = eng.vjp(x, yq, yv, act=act, contacts_cot=cc)
                extra["contact_grad_finite"] = _finite(*gc)
        if "contact_surrogate" in act_keys:
            _, gs = eng.vjp(x, yq, yv, act=act, cone_mu=0.5)
            extra["surrogate_grad_finite"] = _finite(*gs)
        if "rollout" in act_keys:
            H = 3
            us = np.repeat(x["ctrl"][None], H, 0)
            ro = eng.ffi.rollout(*(eng.t(x[k]) for k in ("qpos", "qvel", "warm")), eng.t(us), eng.t(x["friction"]),
                                 eng.t(x["com"]), iterations=ITERATIONS, substeps=SUBSTEPS)
            rq = eng.n(ro[0])
            extra["rollout_finite"] = _finite(rq, eng.n(ro[1]))
            extra["rollout_first_bitwise"] = bool(np.array_equal(rq[0], q1))
        if "capacity_diag" in act_keys:
            extra["capacity_info_width"] = int(info_arr.shape[1])
        if "profile" in act_keys and build["iface"] == "jax":
            if build["engine"] == "forest":
                extra["profile_phases"] = len(eng.ffi.read_profile())
            else:
                try:
                    eng.ffi.read_profile()
                    extra["profile_tree_refused"] = False
                except RuntimeError as e:
                    extra["profile_tree_refused"] = "forest-engine switch" in str(e)
        l2.update(extra)
        dd = l2["diagnostics"]
        bad = [k for k in ("fwd_finite", "grad_finite") if not l2[k]]
        bad += [k for k, v in extra.items() if v is False]
        bad += [k for k in ("replay_mismatch_worlds", "fwd_contact_overflow_worlds", "fwd_row_overflow_worlds",
                            "nonfinite_rows") if dd[k]]
        if l2["overflow_worlds"]:
            bad.append("overflow_worlds")
        if not l2["step_equals_forward"]:
            bad.append("step_equals_forward")
        l2.update(ok=not bad, failed=bad)
    except Exception as e:
        l2.update(error=_short(e, 1500), trace=traceback.format_exc()[-3000:], failed=["exception"])
        return flush(res)
    flush(res)
    if not l2["ok"] or not np.isfinite(np.asarray(q1, np.float64)).all():
        return flush(res)
    l3 = res["L3"] = dict(ok=False)
    try:
        nore = sorted(k for k in act_keys if k in NO_REFERENCE)
        kind = "bam" if bam is not None else ("c" if {"noslip", "diagexact", "mimic"} & set(act_keys) else "mjw")
        l3["reference"] = kind
        if nore:
            l3["no_reference"] = {k: NO_REFERENCE[k] for k in nore}
        aw = None if act is None else act
        consts = invweight_consts(r, ref, vals, B)
        fwd_ok = []
        if kind == "mjw":
            out, ver = run_mjw(work, ref, x, dict(vals, **consts), fp_ref, A if ref.na else None)
            l3["mjw"] = ver
            e = nrel(v1, out["qvel"])
            l3["fwd_mjw"] = dict(metric="qvel |dv|/max(|v|,1e-6) vs MuJoCo Warp", gate=GATES["fwd_mjw"], **stats(e),
                                 qpos_abs_max=float(np.abs(np.asarray(q1, np.float64) - out["qpos"]).max()),
                                 ncon_equal=float((info_arr[:, 1] == out["ncon"]).mean()))
            fwd_ok.append(("fwd_mjw", l3["fwd_mjw"]["median"] <= GATES["fwd_mjw"]))
        ns_pairs = None
        if r["init"].get("noslip_pairs") is not None:
            from nablaengine.forest_engine import noslip as _ns
            idx = _ns.resolve_pairs(ref, r["init"]["noslip_pairs"])
            ns_pairs = None if idx is None else set(int(j) for j in idx)
            l3["noslip_reference"] = "scripts/noslip/noslip_ref.py on the noslip_pairs pairs"
        crf = CRef(ref, fp_ref, vals, x["friction"].astype(np.float64), bam=bam, consts=consts, ns_pairs=ns_pairs,
                   com_body=r["com_body"])
        ec, ecn = [], []
        for i in range(B):
            qc, vc, _ = crf.step(i, *(x[k][i].astype(np.float64) for k in ("qpos", "qvel", "ctrl")),
                                 act=None if aw is None else aw[i].astype(np.float64))
            ec.append(crel(v1[i], vc))
            ecn.append(nrel(v1[i][None], vc[None], 1e-9)[0])
        ec, ecn = np.asarray(ec), np.asarray(ecn)
        if kind == "bam":
            l3["fwd_bam"] = dict(metric="qvel |dv|/max(|v|,1e-9) vs bam.Reference (MuJoCo C)", gate=GATES["fwd_bam"],
                                 **stats(ecn))
            fwd_ok.append(("fwd_bam", l3["fwd_bam"]["median"] <= GATES["fwd_bam"]))
        else:
            l3["fwd_c"] = dict(metric="max |dv|/max(|v|,1) vs float64 MuJoCo C", gate=GATES["fwd_c"], **stats(ec))
            fwd_ok.append(("fwd_c", l3["fwd_c"]["median"] <= GATES["fwd_c"]))
        passing = [k for k, ok in fwd_ok if ok]
        l3["fwd"] = dict(l3[passing[0] if passing else fwd_ok[0][0]], reference_key=passing[0] if passing else None)
        rng = np.random.default_rng(5)
        idx = rng.choice(B, FD_WORLDS, replace=False)
        skip = set(free_quats(m)) | set(ball_quats(m))
        dirs = []
        for k, n_ in (("qpos", m.nq), ("qvel", m.nv), ("ctrl", m.nu)):
            dd_ = rng.standard_normal((FD_WORLDS, n_))
            if k == "qpos":
                dd_[:, sorted(skip)] = 0.0
            dd_ /= np.maximum(np.linalg.norm(dd_, axis=1, keepdims=True), 1e-12)
            dirs.append((k, dd_))
        gsel = [gg[idx] for gg in g]
        grad = {}
        gself = sorted(k for k in act_keys if k in GRAD_SELF)
        if gself:
            l3["grad_self"] = {k: GRAD_SELF[k] for k in gself}
        if nore or gself:
            eps = dict(qpos=1e-4, qvel=1e-3, ctrl=1e-3)
            xs = {k: v[idx] for k, v in x.items()}
            asub = None if act is None else act[idx]
            yqs, yvs = yq[idx], yv[idx]
            for bi, (k, dd_) in enumerate(dirs):
                if not dd_.shape[1]:
                    continue
                fds, same = [], np.ones(len(idx), bool)
                for e in (eps[k], 2 * eps[k]):
                    xp, xm = dict(xs), dict(xs)
                    xp[k] = (xs[k] + e * dd_).astype(np.float32)
                    xm[k] = (xs[k] - e * dd_).astype(np.float32)
                    op, om = eng.forward(xp, act=asub), eng.forward(xm, act=asub)
                    ip = next(y for y in op if np.asarray(y).dtype == np.int32 and np.asarray(y).ndim == 2)
                    im = next(y for y in om if np.asarray(y).dtype == np.int32 and np.asarray(y).ndim == 2)
                    lp = (yqs * op[0].astype(np.float64)).sum(1) + (yvs * op[1].astype(np.float64)).sum(1)
                    lm = (yqs * om[0].astype(np.float64)).sum(1) + (yvs * om[1].astype(np.float64)).sum(1)
                    fds.append((lp - lm) / (2 * e))
                    same &= ip[:, 1] == im[:, 1]
                fd = fds[0]
                same &= np.abs(fds[0] - fds[1]) <= 0.05 * np.maximum(np.maximum(np.abs(fds[0]), np.abs(fds[1])), 1e-9)
                an = (gsel[bi] * dd_).sum(1)
                rel = np.abs(fd - an) / np.maximum(np.maximum(np.abs(fd), np.abs(an)), 1e-12)
                grad[k] = dict(rel=stats(rel[same]) if same.any() else None, smooth_share=float(same.mean()))
            l3["grad"] = dict(reference="the engine's float32 central differences (eps q 1e-4, v/u 1e-3)",
                              gate=GATES["grad_self"], blocks=grad)
            meds = [b["rel"]["median"] for b in grad.values() if b["rel"]]
            l3["grad"]["median_max"] = max(meds) if meds else None
            gate_g = GATES["grad_self"]
        else:
            crt = CRef(ref, fp_ref, vals, x["friction"].astype(np.float64), bam=bam, tight=True, consts=consts,
                       ns_pairs=ns_pairs, com_body=r["com_body"])
            agree = ec[idx] < 1e-4
            for bi, (k, dd_) in enumerate(dirs):
                if not dd_.shape[1]:
                    continue
                rel, smooth = [], []
                for j, i in enumerate(idx):
                    base = {kk: x[kk][i].astype(np.float64) for kk in ("qpos", "qvel", "ctrl")}
                    a_i = None if aw is None else aw[i].astype(np.float64)
                    fds = []
                    for eps in (1e-6, 2.5e-7):
                        bp, bm_ = dict(base), dict(base)
                        bp[k] = base[k] + eps * dd_[j]
                        bm_[k] = base[k] - eps * dd_[j]
                        qp, vp, _ = crt.step(i, bp["qpos"], bp["qvel"], bp["ctrl"], act=a_i)
                        qm, vm, _ = crt.step(i, bm_["qpos"], bm_["qvel"], bm_["ctrl"], act=a_i)
                        fds.append((yq[i] @ (qp - qm) + yv[i] @ (vp - vm)) / (2 * eps))
                    fd = fds[0]
                    smooth.append(abs(fds[0] - fds[1]) <= 0.05 * max(abs(fds[0]), abs(fds[1]), 1e-9))
                    an = float(gsel[bi][j] @ dd_[j])
                    rel.append(abs(fd - an) / max(abs(fd), abs(an), 1e-12))
                rel, smooth = np.asarray(rel), np.asarray(smooth)
                use = smooth & agree
                grad[k] = dict(rel=stats(rel), smooth_share=float(smooth.mean()),
                               agree_rel=stats(rel[use]) if use.any() else None)
            gate_g = GATES["grad_bam"] if bam is not None and not meta.get("g1") else GATES["grad_c"]
            l3["grad"] = dict(reference="float64 MuJoCo C central differences (eps 1e-6, tolerance 1e-12)"
                              + (" with bam.Reference" if bam else ""), gate=gate_g, blocks=grad,
                              agree_share=float(agree.mean()))
            meds = [b["agree_rel"]["median"] for b in grad.values() if b["agree_rel"]]
            l3["grad"]["median_max"] = max(meds) if meds else None
        bad = []
        if not nore:
            if not l3["fwd"].get("reference_key"):
                bad.append("fwd")
        gm = l3["grad"]["median_max"]
        if gm is None:
            l3["grad"]["inconclusive"] = "no world agrees with the reference / no same-contact pair"
        elif gm > gate_g:
            bad.append("grad")
        l3.update(ok=not bad, failed=bad, forward_gated=not nore)
    except Exception as e:
        l3.update(error=_short(e, 1500), trace=traceback.format_exc()[-3000:], failed=["exception"])
    return flush(res)


def provenance():
    """nablaengine.provenance's block (commit, GPU, driver, nvcc, packages, the MuJoCo Warp tree), without local
    paths."""
    from nablaengine import provenance as P
    out = P.provenance()
    out.pop("environment", None)
    if isinstance(out.get("mujoco_warp"), dict):
        out["mujoco_warp"].pop("path", None)
    return out


def cmd_one(a):
    build = json.loads(Path(a.build).read_text())
    work = Path(a.work)
    res = dict(id=build["id"], engine=build["engine"], iface=build["iface"], model=build["model"],
               options=build["options"], started=time.time())

    def flush(r):
        Path(a.out).write_text(json.dumps(r, indent=1, default=str))

    try:
        run_one(build, work, res, flush)
    except Exception as e:
        res["error"] = _short(e, 1500)
        res["trace"] = traceback.format_exc()[-3000:]
        flush(res)
    res["seconds"] = round(time.time() - res.pop("started"), 1)
    flush(res)


def load_results():
    out = {}
    if RESULTS.is_file():
        for line in RESULTS.read_text().splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[r["id"]] = r
    return out


def journal(text):
    with open(JOURNAL, "a") as f:
        f.write(f"- {time.strftime('%m-%d %H:%M')} {text}\n")


def gpu_free_mb(gpu):
    q = subprocess.run(["nvidia-smi", "-i", str(gpu), "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
                       capture_output=True, text=True).stdout.strip()
    try:
        return int(q.splitlines()[0])
    except (ValueError, IndexError):
        return 0


def passed(r, level):
    return bool(r and r.get(level, {}).get("ok"))


def verdict(r):
    """pass (L1-L3), pass-L2 (no reference gate failed, L3 inconclusive or forward not gated), fail-L1/L2/L3."""
    if r is None:
        return None
    l1 = r.get("L1") or {}
    if l1.get("status") == "refused-documented" or (not l1.get("ok") and documented_refusals(
            str(l1.get("error") or r.get("error") or ""))):
        return "refused-documented"
    if not l1.get("ok") and str(l1.get("error") or "").startswith(("ValueError", "NotImplementedError")):
        return "refused-by-guard"
    if not passed(r, "L1"):
        return "fail-L1"
    if not passed(r, "L2"):
        return "fail-L2"
    l3 = r.get("L3", {})
    if not l3.get("ok"):
        return "fail-L3"
    if not l3.get("forward_gated", True) or l3.get("grad", {}).get("inconclusive"):
        return "pass-partial"
    return "pass"


def result_covers(r, pairs):
    """The target / covered pairs a result's build carried (from its active keys)."""
    act = sorted(r.get("active") or [])
    return {pid(a, b) for a, b in itertools.combinations(act, 2)} & {
        p for p, v in pairs.items() if v["cls"] in ("target", "covered")}


def isolation_builds(plan, results):
    """Pair-minimal builds for the target pairs that only failing (L1-L3) or refused builds carried, none run yet."""
    good, bad = set(), set()
    for r in results.values():
        v = verdict(r)
        cov = result_covers(r, plan["pairs"]) if r.get("active") else set(r.get("covers", []))
        if v.startswith("pass"):
            good |= cov
        elif not r.get("isolation"):
            bad |= cov
    have = {b["id"] for b in plan["builds"]} | set(results)
    out = []
    for p in sorted(bad - good):
        v = plan["pairs"][p]
        ab = set(v["keys"])
        engine = "tree" if "tree" in ab else "forest"
        iface = "torch" if "torch" in ab else "jax"
        keys0 = sorted(ab - AXES)
        if not keys0:
            continue
        for keys in alias_options(keys0):
            done = False
            for var in variants(keys, engine):
                b = dict(engine=engine, iface=iface, model=var, options=keys)
                ok, act, _ = evaluate(b)
                if ok and set(keys0) <= act:
                    b.update(active=sorted(act), covers=[p], new=[p], isolation=True)
                    b["id"] = build_id(b)
                    if b["id"] not in have:
                        have.add(b["id"])
                        out.append(b)
                    done = True
                    break
            if done:
                break
    return out


def cmd_run(a):
    plan = json.loads(PLAN.read_text())
    results = load_results()
    if a.redo:
        keep = [ln for ln in RESULTS.read_text().splitlines() if json.loads(ln)["id"] not in a.redo]
        RESULTS.write_text("".join(x + "\n" for x in keep))
        results = load_results()
    gpus = [int(g) for g in a.gpus.split(",")]

    def queue():
        q = plan["builds"] + plan.get("isolation", [])
        if a.only:
            q = [b for b in q if b["id"] in a.only]
        return [b for b in q if b["id"] not in results]

    running = {}
    stage = RUNS / "work"
    stage.mkdir(parents=True, exist_ok=True)
    os.chmod(stage, 0o700)
    prov = provenance()
    journal(f"run start: {len(queue())} builds queued, GPUs {gpus}")
    while True:
        todo = [b for b in queue() if b["id"] not in {x[1]["id"] for x in running.values()}]
        for g, (proc, b, work, out, t0) in list(running.items()):
            rc = proc.poll()
            if rc is None and time.time() - t0 < a.timeout:
                continue
            if rc is None:
                proc.kill()
                proc.wait()
            r = json.loads(out.read_text()) if out.is_file() else dict(id=b["id"], options=b["options"])
            if rc != 0:
                r.setdefault("error", f"subprocess exit {rc}" if rc is not None else "timeout")
                r["log"] = (work / "log.txt").read_text()[-3000:] if (work / "log.txt").is_file() else ""
            r.update(covers=b["covers"], isolation=b.get("isolation", False), gpu_slot=None, provenance=prov,
                     verdict=verdict(r))
            with open(RESULTS, "a") as f:
                f.write(json.dumps(r, default=str) + "\n")
            results[b["id"]] = r
            journal(f"{b['id']} {b['engine']}/{b['iface']} {b['model']} {b['options']}: {r['verdict']}"
                    + (f" ({r.get('error', '')[:160]})" if r.get("error") else ""))
            print(f"{b['id']} {r['verdict']} {r.get('seconds')}s {b['model']} {b['options']}", flush=True)
            del running[g]
        building = any(not (x[2] / "built").is_file() and x[0].poll() is None for x in running.values())
        if not todo and not running:
            iso = isolation_builds(plan, results) if not a.no_isolation else []
            if a.only or not iso:
                break
            plan.setdefault("isolation", []).extend(iso)
            PLAN.write_text(json.dumps(plan, indent=1))
            journal(f"isolation: {len(iso)} pair-minimal builds for the pairs only failing builds carried")
            continue
        free = [g for g in gpus if g not in running]
        if todo and free and not building:
            g = free[0]
            if gpu_free_mb(g) < a.min_free_mb:
                time.sleep(20)
                continue
            b = todo[0]
            work = stage / b["id"]
            work.mkdir(parents=True, exist_ok=True)
            for f in ("built", "result.json"):
                (work / f).unlink(missing_ok=True)
            (work / "build.json").write_text(json.dumps(b))
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(g), "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                   "PYTHONPATH": str(REPO / "src")}
            env.setdefault("DK_UNIT_CACHE", "1")
            env.setdefault("DK_BUILD_JOBS", "8")
            for k in ("DK_FOREST_FUSED", "DK_FOREST_LATENCY", "DK_FOREST_PROFILE", "DK_FOREST_SPLIT_CAP",
                      "DK_CONTACT_REFRESH", "DK_CLAMP_IMPLICIT"):
                env.pop(k, None)
            for k in b["options"]:
                env.update((recipe(k) or {}).get("env", {}))
            (work / "mjw_python").write_text(a.mjw_python or sys.executable)
            py = (a.torch_python or sys.executable) if b["iface"] == "torch" else sys.executable
            log = open(work / "log.txt", "w")
            proc = subprocess.Popen([py, str(Path(__file__).resolve()), "_one", "--build",
                                     str(work / "build.json"), "--work", str(work), "--out", str(work / "result.json")]
                                    + sum((["--import", m_] for m_ in a.imports or ()), []),
                                    env=env, stdout=log, stderr=subprocess.STDOUT)
            running[g] = (proc, b, work, work / "result.json", time.time())
            continue
        time.sleep(3)
    journal(f"run end: {len(results)} results")


def summary(r):
    """The condensed levels of a build's result (the committed record)."""
    out = dict(verdict=verdict(r))
    l1 = r.get("L1") or {}
    out["L1"] = dict(ok=bool(l1.get("ok")), status=l1.get("status") or ("error" if r.get("error") else None))
    if l1.get("error") or (not l1 and r.get("error")):
        out["L1"]["error"] = _clean(l1.get("error") or r.get("error"))
    l2 = r.get("L2")
    if l2:
        out["L2"] = dict(ok=bool(l2.get("ok")), failed=l2.get("failed", []), contacts_mean=l2.get("contacts_mean"),
                         diagnostics=l2.get("diagnostics"))
        if l2.get("error"):
            out["L2"]["error"] = _clean(l2["error"])
    l3 = r.get("L3")
    if l3:
        g = l3.get("grad") or {}
        out["L3"] = dict(ok=bool(l3.get("ok")), failed=l3.get("failed", []), reference=l3.get("reference"),
                         forward_gated=l3.get("forward_gated"), no_reference=sorted(l3.get("no_reference", {})),
                         grad_self=sorted(l3.get("grad_self", {})),
                         fwd={k: (l3.get(f) or {}).get(k) for f in ("fwd_mjw", "fwd_c", "fwd_bam") if l3.get(f)
                              for k in ("median", "p99")} and {
                             f: {k: l3[f].get(k) for k in ("gate", "median", "p99", "ncon_equal") if k in l3[f]}
                             for f in ("fwd_mjw", "fwd_c", "fwd_bam") if l3.get(f)},
                         fwd_passed_by=(l3.get("fwd") or {}).get("reference_key"),
                         grad=dict(reference=g.get("reference"), gate=g.get("gate"), median_max=g.get("median_max"),
                                   inconclusive=g.get("inconclusive"),
                                   blocks={k: dict(median=((v.get("agree_rel") or v.get("rel")) or {}).get("median"),
                                                   smooth_share=v.get("smooth_share"))
                                           for k, v in (g.get("blocks") or {}).items()}) if g else None)
        if l3.get("error"):
            out["L3"]["error"] = _clean(l3["error"])
    return out


def _clean(text):
    if text is None:
        return None
    import re
    text = str(text).replace(str(REPO) + "/", "")
    text = re.sub(r"/\S*/(libdk_\w+\.so|build_\w+|dk_\w+\.cu)", r"<cache>/\1", text)
    return text.replace(str(Path.home()), "~")[:600]


def reproducer(r):
    """The command that runs a result's build alone."""
    cmd = f"python scripts/compat_pairs.py one --model {r['model']} --options {','.join(r['options'])}"
    if r.get("engine") == "tree":
        cmd += " --engine tree"
    if r.get("iface") == "torch":
        cmd += " --iface torch"
    return cmd


def auto_finding(r):
    """{finding, reproducer} of a failing result: its first failing level's error or numbers."""
    v = verdict(r)
    if v == "fail-L1":
        f = "build error: " + _clean(str((r.get("L1") or {}).get("error") or "")).split("\n")[0][:240]
    elif v == "fail-L2":
        l2 = r.get("L2") or {}
        f = "L2 failed: " + ", ".join(l2.get("failed", [])) + (
            f" ({_clean(str(l2['error']))[:160]})" if l2.get("error") else "")
    else:
        l3 = r.get("L3") or {}
        fw = {k: l3[k].get("median") for k in ("fwd_mjw", "fwd_c", "fwd_bam") if l3.get(k)}
        g = (l3.get("grad") or {}).get("blocks") or {}
        gm = {k: (b.get("agree_rel") or b.get("rel") or {}).get("median") for k, b in g.items()}
        f = ("L3 failed: " + ", ".join(l3.get("failed", [])) + "; forward medians "
             + ", ".join(f"{k} {x:.2g}" for k, x in fw.items() if x is not None)
             + "; VJP median relative error per block (gate " + f"{(l3.get('grad') or {}).get('gate', 0):g}) "
             + ", ".join(f"{k} {x:.2g}" for k, x in gm.items() if x is not None))
    return dict(finding=f, reproducer=reproducer(r), build=r["id"])


_NOSLIP_FLOSS = ("noslip with dof frictionloss rows (every Microduck model): the VJP misses the frictionloss rows' "
                 "noslip updates (forest_engine.noslip's adjoint notes list them as not differentiated, but "
                 "noslip.problems() does not refuse them); the forward matches MuJoCo C. Without the rows it passes: "
                 "`one --model md+noslip+nofloss --options noslip` VJP 2.6e-6, `one --model md+noslip --options "
                 "noslip` 6.7e-2. Its pairs here were only buildable on Microduck models.")
_REFRESH = ("$DK_CONTACT_REFRESH>1's text hooks do not find their anchors once the other feature has edited the "
            "text (a build-time assertion: refused loudly, never silently wrong).")
_SUR_TER = ("contact_surrogate with terrain: the surrogate backward returns non-finite gradients on the terrain "
            "scene (L2), and with terrain.material / terrain.native the text hooks collide (build-time assertion).")
FINDINGS = {}
for _p in ("fixtures+noslip", "foot_wrench+noslip", "noslip+params.object_size", "latency+noslip"):
    FINDINGS[_p] = dict(cause=_NOSLIP_FLOSS)
for _p in ("bam+contact_refresh", "contact_forces.substeps+contact_refresh", "contact_frame+contact_refresh",
           "contact_refresh+contact_surrogate", "contact_refresh+fixtures", "contact_refresh+foot_normal",
           "contact_refresh+foot_wrench", "contact_refresh+params.actuator_gains", "contact_refresh+params.foot_offset",
           "contact_refresh+params.forest_only", "contact_refresh+params.invweight0.any",
           "contact_refresh+params.invweight0.per_world", "contact_refresh+params.invweight0.per_world_mass",
           "contact_refresh+params.object_size", "contact_refresh+params.sole_thickness",
           "contact_refresh+params.dof_damping", "contact_refresh+params.bam_unverified"):
    FINDINGS[_p] = dict(cause=_REFRESH)
for _p in ("contact_surrogate+terrain", "contact_surrogate+terrain.material", "contact_surrogate+terrain.native",
           "contact_surrogate+terrain.objects"):
    FINDINGS[_p] = dict(cause=_SUR_TER)
FINDINGS["nv_gt_64+params.dof_armature"] = dict(cause="the nb64 / nv128 text hook does not find its mass-matrix "
                                                      "anchor once dof_armature edited it (build-time assertion).")
FINDINGS["params.object_size+terrain.native"] = dict(cause="object_size's gradient hooks miss the VJP call on the "
                                                           "native terrain text (build-time assertion).")


PROPOSALS = []


def cmd_report(a):
    plan = json.loads(PLAN.read_text())
    results = load_results()
    builds = plan["builds"] + plan.get("isolation", [])
    by_pair = {}
    for i, r in results.items():
        if verdict(r).startswith("refused") and not r.get("isolation"):
            continue
        for p in (result_covers(r, plan["pairs"]) if r.get("active") else r.get("covers", [])):
            by_pair.setdefault(p, []).append(i)
    rank = {"pass": 0, "pass-partial": 1, "refused-documented": 2, "refused-by-guard": 3, "fail-L3": 4, "fail-L2": 5,
            "fail-L1": 6}
    pairs, counts = {}, {}
    for p, v in plan["pairs"].items():
        e = dict(keys=v["keys"], cls=v["cls"], why=v["why"])
        if v.get("table"):
            e["table"] = v["table"]
        ids = by_pair.get(p, [])
        if ids:
            vs = sorted(((rank.get(verdict(results[i]), 9), verdict(results[i]), i) for i in ids))
            best = vs[0]
            e["builds"] = [i for _, _, i in vs]
            e["verdict"] = best[1]
            iso = [i for i in ids if results[i].get("isolation")]
            if best[1] == "refused-documented":
                e["verified"] = "refused"
                e["refused_by"] = sorted({x for i in ids for x in documented_refusals(
                    str((results[i].get("L1") or {}).get("error") or ""))})
            elif best[1] == "refused-by-guard":
                e["verified"] = "refused"
                e["refused_by"] = ["guard not in the table: " + _clean(str(results[best[2]]["L1"].get("error")))[:200]]
            elif best[1].startswith("fail"):
                e["verified"] = "no"
                e["isolated"] = bool(iso)
            else:
                e["verified"] = "yes" if best[1] == "pass" else "partial"
        else:
            e["verified"] = None
        if e.get("verified") == "no":
            fails = [i for i in e["builds"] if verdict(results[i]).startswith("fail")]
            pick = min(fails, key=lambda i: (not results[i].get("isolation"), len(results[i].get("active") or ()),
                                             MODEL_ORDER.index(results[i]["model"].split("+")[0])
                                             if results[i]["model"].split("+")[0] in MODEL_ORDER else 99))
            e["finding"] = dict(auto_finding(results[pick]), **FINDINGS.get(p, {}))
        elif p in FINDINGS:
            e["finding"] = FINDINGS[p]
        pairs[p] = e
        key = f"{e['cls']}/{e['verified'] or 'untested'}" if e["cls"] in ("target", "covered") else e["cls"]
        counts[key] = counts.get(key, 0) + 1
    doc = dict(
        description="Pairwise feature-combination check of nablaengine.compat (scripts/compat_pairs.py): every pair "
                    "of derivable feature keys, its class, and for the targets the builds that ran it (L1 build, L2 "
                    "finite step / gradients / diagnostics, L3 forward and VJP against a reference). compat.py reads "
                    "the pairs' verified field from this file.",
        generated=time.strftime("%Y-%m-%d"), provenance=next((r.get("provenance") for r in results.values()
                                                             if r.get("provenance") and r.get("iface") == "jax"), None),
        provenance_torch=next((r.get("provenance") for r in results.values()
                               if r.get("provenance") and r.get("iface") == "torch"), None),
        settings=dict(states=B_STATES, fd_worlds=FD_WORLDS, iterations=ITERATIONS, substeps=SUBSTEPS,
                      max_options=plan.get("max_options"), gates=GATES, no_reference=NO_REFERENCE,
                      grad_self=GRAD_SELF, standalone_armature=STANDALONE_ARMATURE),
        models={k: v[2] for k, v in MODELS.items()}, transforms=TRANSFORMS,
        counts=dict(sorted(counts.items())),
        builds_isolation=sum(bool(r.get("isolation")) for r in results.values()), builds_run=len(results),
        proposals=PROPOSALS,
        builds={i: dict(engine=r.get("engine"), iface=r.get("iface"), model=r.get("model"), options=r.get("options"),
                        isolation=bool(r.get("isolation")), active=r.get("active"), **summary(r))
                for i, r in sorted(results.items())},
        pairs=pairs)
    out = Path(a.out)
    if out.exists() and not a.force:
        out = RUNS / out.name
        print(f"{a.out} exists (--force replaces it): written to {out.relative_to(REPO)}")
    out.write_text(json.dumps(doc, indent=1, default=str) + "\n")
    print(json.dumps(dict(counts=doc["counts"], builds_run=doc["builds_run"]), indent=1))


def cmd_one_build(a):
    """A hand-made build through the levels (a reproducer): prints its summary."""
    import tempfile
    b = dict(id="one", engine=a.engine, iface=a.iface, model=a.model, options=sorted(a.options.split(",")), covers=[])
    with tempfile.TemporaryDirectory() as w:
        w = Path(w)
        os.chmod(w, 0o700)
        (w / "build.json").write_text(json.dumps(b))
        (w / "mjw_python").write_text(a.mjw_python or sys.executable)
        env = {**os.environ, "XLA_PYTHON_CLIENT_PREALLOCATE": "false", "PYTHONPATH": str(REPO / "src")}
        for k in b["options"]:
            env.update((recipe(k) or {}).get("env", {}))
        py = (a.torch_python or sys.executable) if a.iface == "torch" else sys.executable
        subprocess.run([py, str(Path(__file__).resolve()), "_one", "--build", str(w / "build.json"),
                        "--work", str(w), "--out", str(w / "r.json")], env=env, check=False)
        r = json.loads((w / "r.json").read_text())
    r["verdict"] = verdict(r)
    print(json.dumps(summary(r), indent=1, default=str))
    sys.exit(0 if r["verdict"] and r["verdict"].startswith("pass") else 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="classify the pairs and choose the builds (CPU)")
    p.add_argument("--max-builds", type=int, default=None, help="cut the plan (priority order); default: all")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--resume", action="store_true", help="plan only the targets no finished build ran (passed or "
                   "failed; the failed ones get pair-minimal builds in run)")
    p = sub.add_parser("run", help="run the plan's builds (resumable)")
    p.add_argument("--gpus", required=True, help="comma-separated GPU indices (two at most is sensible; never 0)")
    p.add_argument("--only", nargs="*", default=None, help="these build ids only")
    p.add_argument("--timeout", type=float, default=2400.0, help="seconds per build")
    p.add_argument("--min-free-mb", type=int, default=3000, help="wait until the GPU has this much free memory")
    p.add_argument("--no-isolation", action="store_true", help="no pair-minimal builds after failures")
    p.add_argument("--torch-python", default=None, help="the Python of the torch builds (default this one)")
    p.add_argument("--mjw-python", default=None, help="a Python with mujoco_warp for the references (default this one)")
    p.add_argument("--redo", nargs="*", default=None, help="drop these builds' results first and run them again")
    p = sub.add_parser("report", help="docs/results/compat_pairs.json and the doc's pair-coverage section")
    p.add_argument("--out", default=str(OUT))
    p.add_argument("--force", action="store_true", help="replace an existing --out file")
    p = sub.add_parser("one", help="one hand-made build through L1-L3 (a reproducer); exit 1 unless it passes")
    p.add_argument("--model", required=True, help=f"one of {sorted(MODELS)} (+noslip / +fluid)")
    p.add_argument("--iface", default="jax", choices=IFACE_KEYS)
    p.add_argument("--engine", default="forest", choices=ENGINE_KEYS)
    p.add_argument("--options", required=True, help="comma-separated feature keys (RECIPES)")
    p.add_argument("--torch-python", default=None, help="the Python of a torch build (default this one)")
    p.add_argument("--mjw-python", default=None, help="a Python with mujoco_warp (default this one)")
    p = sub.add_parser("_one", help=argparse.SUPPRESS)
    p.add_argument("--build")
    p.add_argument("--work")
    p.add_argument("--out")
    p = sub.add_parser("_mjw", help=argparse.SUPPRESS)
    p.add_argument("work")
    for p in sub.choices.values():
        p.add_argument("--import", dest="imports", action="append", help="a module that registers features "
                       "(compat.register_feature with a hint)")
    a = ap.parse_args()
    for mod in a.imports or ():
        __import__(mod)
    {"plan": cmd_plan, "run": cmd_run, "report": cmd_report, "one": cmd_one_build, "_one": cmd_one, "_mjw": cmd_mjw}[a.cmd](a)


if __name__ == "__main__":
    main()
