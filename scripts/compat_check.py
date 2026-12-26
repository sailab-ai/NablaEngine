"""The feature compatibility table (nablaengine.compat, docs/compatibility.md): CPU only, no build.

  PYTHONPATH=src python scripts/compat_check.py [--out FILE]

- every refused entry: check() on its own feature set raises compat.Incompatible naming it;
- every supported / unverified entry: check() on its feature set raises nothing;
- every entry with a guard file: the file exists and contains the entry's message fragment;
- known-good builds (the configurations of the check scripts: G1 tree / forest, terrain, parameters, contact
  outputs, BAM, BAM + terrain + materials + object slots, activation states, spatial tendons, noslip, the switches,
  the query libraries, Metal): compat.features() of their arguments on the real models passes check();
- known-bad builds (one per refusal added with the table) raise;
- docs/compatibility.md is the table's current Markdown (python -m nablaengine.compat --markdown);
- docs/results/compat_pairs.json (scripts/compat_pairs.py), where present, lists every pair of the current derivable
  keys, and each pair it records as refused by the table is still refused, and no pair it ran is refused now.
Exit status 1 on any failure."""
import argparse
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PKG = REPO / "src" / "nablaengine"
SKIPPED = []


def synthetic(e):
    return {k.lstrip("!"): not k.startswith("!") for k in e.features}


def check_entries(C):
    bad = []
    for e in C.ENTRIES:
        act = synthetic(e)
        try:
            C.check(act, "compat_check")
            raised = None
        except C.Incompatible as x:
            raised = x
        if e.refused and (raised is None or e not in raised.entries or e.id not in str(raised)):
            bad.append(f"{e.id}: refused but check() did not name it")
        if not e.refused and raised is not None:
            bad.append(f"{e.id}: {e.status} but check() raised: {raised}")
        if e.guard != "compat":
            f = PKG / e.guard
            if not f.is_file():
                SKIPPED.append(f"{e.id}: guard {e.guard} not in this install")
            elif not e.match or e.match not in f.read_text():
                bad.append(f"{e.id}: guard {e.guard} does not contain {e.match!r}")
        if e.anchor and not (REPO / e.anchor).is_file():
            bad.append(f"{e.id}: doc {e.anchor} missing")
    return bad


def models():
    import mujoco
    from nablaengine import engines
    g1m = lambda: mujoco.MjModel.from_binary_path(str(REPO / "fixtures/mjlab/g1_train.mjb"))
    fp = json.loads((REPO / "fixtures/mjlab/g1_meta.json").read_text())["foot_pairs"]

    def g1(engine):
        m = g1m()
        (engines.prefer_tree if engine == "tree" else engines.prefer_forest)(m)
        return m, fp

    def md(name="microduck_spheres4", engine="forest"):
        root = REPO / "fixtures/robots/microduck"
        m = mujoco.MjModel.from_xml_path(str(root / f"{name}.xml"))
        (engines.prefer_tree if engine == "tree" else engines.prefer_forest)(m)
        return m, json.loads((root / f"{name}.json").read_text())["foot_pairs"]

    def xml(path):
        if path == "noslip":
            m = mujoco.MjModel.from_xml_path(str(REPO / "scripts/noslip/models/noslip_grip.xml"))
            m.opt.noslip_iterations = 4
        else:
            script, name = path.split(":")
            sys.path.insert(0, str(REPO / "scripts" / "forest"))
            m = __import__(script).load_scene(name).model
        engines.prefer_forest(m)
        return m, []
    return g1, md, xml


def with_env(kv, fn):
    old = {k: os.environ.get(k) for k in kv}
    os.environ.update(kv)
    try:
        return fn()
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)


def cases():
    """(name, model, features() keyword arguments, environment, expected to pass)."""
    from nablaengine import actuators, terrain as T
    from nablaengine.params import PhysicsParams
    g1, md, xml = models()
    bam = actuators.resolve("bam")
    body = dict(geoms="body", mode="analytic", objects=10, terrain_material=True)
    out = []

    def ok(name, model, env=None, **kw):
        out.append((name, model, kw, env or {}, True))

    def no(name, model, want, env=None, **kw):
        out.append((name, model, dict(kw), env or {}, want))

    for iface in ("jax", "torch"):
        i = dict(interface=iface, backend="cuda")
        ok(f"{iface}: g1 tree", g1("tree"), **i)
        ok(f"{iface}: g1 forest", g1("forest"), **i)
        ok(f"{iface}: g1 tree terrain", g1("tree"), terrain=T.TerrainConfig(geoms="feet"), **i)
        ok(f"{iface}: g1 forest terrain", g1("forest"), terrain=T.TerrainConfig(geoms="feet"), **i)
        ok(f"{iface}: g1 tree params", g1("tree"), params=("foot_solref", "foot_solimp", "dof_damping"), **i)
        ok(f"{iface}: g1 forest params", g1("forest"),
           params=PhysicsParams(("foot_solref", "dof_damping", "gravity", "actuator_kp"), nu=29), **i)
        for eng in ("tree", "forest"):
            ok(f"{iface}: g1 {eng} contact_forces full", g1(eng), contact_forces="substeps", foot_wrench=True,
               contact_frame=True, **i)
            ok(f"{iface}: g1 {eng} contact_forces + motor limits", g1(eng), contact_forces=True,
               actuator=actuators.resolve("unitree_g1"), **i)
        ok(f"{iface}: g1 forest contact_grad", g1("forest"), contact_forces="substeps", foot_wrench=True,
           contact_frame=True, contact_grad=True, **i)
        ok(f"{iface}: g1 forest foot_normal + sand", g1("forest"), params=("foot_offset",), foot_normal=True,
           contact_grad=True, terrain=T.TerrainConfig(geoms="feet", terrain_sand=True), **i)
        ok(f"{iface}: g1 forest surrogate", g1("forest"), contact_surrogate=True, **i)
        ok(f"{iface}: g1 forest rollout", g1("forest"), rollout=True, **i)
        ok(f"{iface}: g1 forest capacity_diag", g1("forest"), capacity_diag=True, **i)
        ok(f"{iface}: object slots material + velocity + contact_grad", md("microduck_body_m15"),
           terrain=T.TerrainConfig(geoms="body", objects=1, object_velocity=True, object_material=True),
           contact_grad=True, **i)
        ok(f"{iface}: microduck BAM", md(), actuator=bam, **i)
        ok(f"{iface}: microduck BAM tree", md(engine="tree"), actuator=bam, **i)
        ok(f"{iface}: microduck BAM + contact table", md(), actuator=bam, contact_forces=True, **i)
        ok(f"{iface}: microduck BAM + terrain + material + slots", md("microduck_body_m15"), actuator=bam,
           contact_forces=True, terrain=T.TerrainConfig(**body), **i)
        ok(f"{iface}: microduck terrain + material + slots", md("microduck_body_m15"),
           terrain=T.TerrainConfig(**body), **i)
        ok(f"{iface}: muscle arm", xml("muscle_check:joint"), **i)
        ok(f"{iface}: spatial arm", xml("spatial_check:actuator"), **i)
        ok(f"{iface}: muscles on spatial tendons", xml("muscle_check:spatial"), **i)
        ok(f"{iface}: noslip grip", xml("noslip"), **i)
        ok(f"{iface}: noslip grip + pairs", xml("noslip"), noslip_pairs="objects", **i)
        ok(f"{iface}: g1 forest latency", g1("forest"), env=dict(DK_FOREST_LATENCY="1"), **i)
        ok(f"{iface}: g1 forest fused", g1("forest"), env=dict(DK_FOREST_FUSED="1"), **i)
        ok(f"{iface}: g1 forest split cap", g1("forest"), env=dict(DK_FOREST_SPLIT_CAP="64,192"), **i)
        ok(f"{iface}: g1 forest contact refresh", g1("forest"), env=dict(DK_CONTACT_REFRESH="2"), **i)
        ok(f"{iface}: g1 tree latency (ignored)", g1("tree"), env=dict(DK_FOREST_LATENCY="1"), **i)
    ok("dist_query: g1 forest params", g1("forest"), interface="dist_query", backend="cuda",
       params=("foot_solref", "dof_damping"))
    ok("dist_query: g1 forest terrain", g1("forest"), interface="dist_query", backend="cuda",
       terrain=T.TerrainConfig(geoms="feet"))
    ok("dyn_query: g1 forest params", g1("forest"), interface="dyn_query", backend="cuda", params=("dof_damping",))
    ok("metal: microduck BAM + terrain + material + slots", md("microduck_body_m15"), interface="torch",
       backend="metal", actuator=bam, contact_forces=True, terrain=T.TerrainConfig(**body))
    ok("metal: g1 forest contact_grad", g1("forest"), interface="torch", backend="metal", contact_grad=True)
    ok("metal: contact refresh (unverified-allowed)", g1("forest"), interface="torch", backend="metal",
       env=dict(DK_CONTACT_REFRESH="2"))
    no("BAM + contact_surrogate (gap #35)", md(), "bam+contact_surrogate", interface="jax", backend="cuda",
       actuator=bam, contact_surrogate=True)
    no("BAM + contact_surrogate on Metal (gap #35)", md(), "bam+contact_surrogate", interface="torch",
       backend="metal", actuator=bam, contact_surrogate=True)
    no("Metal + dist_query (gap #80)", g1("forest"), "metal+dist_query", interface="dist_query", backend="metal")
    no("fused + split cap (gap #85)", g1("forest"), "fused+split_cap",
       env=dict(DK_FOREST_FUSED="1", DK_FOREST_SPLIT_CAP="64,192"), interface="jax", backend="cuda")
    no("latency + spatial tendons", xml("spatial_check:actuator"), "latency+spatial_text",
       env=dict(DK_FOREST_LATENCY="1"), interface="jax", backend="cuda")
    no("latency + activation states", xml("muscle_check:joint"), "latency+spatial_text",
       env=dict(DK_FOREST_LATENCY="1"), interface="jax", backend="cuda")
    no("latency + profile", g1("forest"), "latency+profile", env=dict(DK_FOREST_LATENCY="1", DK_FOREST_PROFILE="1"),
       interface="jax", backend="cuda")
    no("activation + params", xml("muscle_check:joint"), "activation+params", interface="jax",
       backend="cuda", params=("dof_damping",))
    no("activation on Metal", xml("muscle_check:joint"), "metal+activation", interface="torch",
       backend="metal")
    no("dist_query + activation", xml("muscle_check:joint"), "dist_query+activation",
       interface="dist_query", backend="cuda")
    no("BAM tree + terrain", md(engine="tree"), "tree+bam+terrain", interface="jax", backend="cuda", actuator=bam,
       terrain=T.TerrainConfig(geoms="feet"))
    no("BAM + DK_CLAMP_IMPLICIT=2", md(), "bam+clamp_implicit2", interface="jax", backend="cuda", actuator=bam,
       env={"DK_CLAMP_IMPLICIT": "2"})
    no("BAM + object_velocity", md("microduck_body_m15"), "bam+object_velocity", interface="jax", backend="cuda",
       actuator=bam, terrain=T.TerrainConfig(geoms="body", objects=1, object_velocity=True))
    no("tree + params forest-only", g1("tree"), "tree+params_forest_only", interface="jax", backend="cuda",
       params=("foot_offset",))
    no("terrain_sand without foot_offset", g1("forest"), "terrain_sand+no_foot_offset", interface="jax",
       backend="cuda", terrain=T.TerrainConfig(geoms="feet", terrain_sand=True), params=("foot_solref",))
    no("rollout + contact_grad", g1("forest"), "rollout+contact_grad", interface="jax", backend="cuda", rollout=True,
       contact_grad=True)
    no("fused + noslip", xml("noslip"), "fused+noslip", env=dict(DK_FOREST_FUSED="1"),
       interface="jax", backend="cuda")
    j = dict(interface="jax", backend="cuda")

    def md_noslip():
        m, fp = md()
        m.opt.noslip_iterations = 4
        return m, fp

    def muscle_noslip():
        m, fp = xml("muscle_check:joint")
        m.opt.noslip_iterations = 4
        return m, fp
    no("noslip + dof frictionloss rows (Microduck)", md_noslip(), "noslip+frictionloss", **j)
    ok("noslip + activation states (scripts/compat_pairs.py one --model muscle+noslip)", muscle_noslip(), **j)
    ok("BAM + latency (forest_engine.bam_hooks.two_warps)", md(), env=dict(DK_FOREST_LATENCY="1"), actuator=bam, **j)
    no("contact_surrogate + terrain", md(), "contact_surrogate+terrain", contact_surrogate=True,
       terrain=T.TerrainConfig(geoms="feet"), **j)
    box = dict(object_size_max=(0.1, 0.1, 0.1))
    ok("dof_armature + object_size", md(), params=PhysicsParams(("dof_armature", "object_size"), **box), **j)
    no("object_size + native terrain", md(), "object_size+terrain_native",
       params=PhysicsParams(("object_size",), **box),
       terrain=T.TerrainConfig(geoms="feet", mode="native"), **j)
    no("contact refresh + BAM", md(), "contact_refresh+bam", env=dict(DK_CONTACT_REFRESH="2"), actuator=bam, **j)
    no("contact refresh + forest-only params", g1("forest"), "contact_refresh+forest_only",
       env=dict(DK_CONTACT_REFRESH="2"), params=("sole_thickness",), **j)
    ok("g1 tree profile (ignored)", g1("tree"), env=dict(DK_FOREST_PROFILE="1"), **j)
    from nablaengine import compat
    for ext in compat.EXTENSIONS:
        if hasattr(ext, "check_cases"):
            ext.check_cases(ok, no, g1, md, xml)
    return out


def check_cases(C):
    bad, res = [], {}
    for name, (m, fp), kw, env, want in cases():
        act = with_env(env, lambda: C.features(m, foot_pairs=fp, **kw))
        try:
            C.check(act, name)
            got = True
        except C.Incompatible as e:
            got = e
        if want is True:
            res[name] = "pass" if got is True else f"refused: {got}"
            if got is not True:
                bad.append(f"known-good {name}: {got}")
        else:
            hit = got is not True and any(e.id == want for e in got.entries)
            res[name] = f"refused ({', '.join(e.id for e in got.entries)})" if got is not True else "accepted"
            if not hit:
                bad.append(f"known-bad {name}: expected {want}, got {res[name]}")
    return bad, res


def check_pairs(C):
    """The pair-coverage file against the current table (scripts/compat_pairs.py classify(): CPU only)."""
    cov = C.pair_coverage()
    if cov is None:
        SKIPPED.append(f"{C.PAIRS}: not in this checkout")
        return []
    sys.path.insert(0, str(REPO / "scripts"))
    import compat_pairs as CP
    now = CP.classify()
    bad = []
    missing = sorted(set(now) - set(cov["pairs"]))
    if missing:
        bad.append(f"{C.PAIRS}: {len(missing)} pairs of the current keys missing (e.g. {missing[:3]}): rerun "
                   "scripts/compat_pairs.py plan / run / report")
    for p, v in cov["pairs"].items():
        if p not in now:
            bad.append(f"{C.PAIRS}: pair {p} is not a pair of the current keys")
            continue
        was, is_ = v["cls"] == "refused", now[p]["cls"] == "refused"
        if was != is_:
            bad.append(f"{C.PAIRS}: pair {p} was {v['cls']}, is {now[p]['cls']} now: rerun scripts/compat_pairs.py")
    return bad


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=None, help="write the report (JSON) here")
    a = ap.parse_args()
    from nablaengine import compat as C
    bad = check_entries(C)
    b2, res = check_cases(C)
    bad += b2
    bad += check_pairs(C)
    doc = REPO / C.DOC
    doc_ok = doc.is_file() and doc.read_text() == C.markdown()
    if not doc_ok:
        bad.append(f"{C.DOC} differs from the table: python -m nablaengine.compat --markdown > {C.DOC}")
    counts = {s: sum(e.status == s for e in C.ENTRIES) for s in C.STATUSES}
    rep = dict(entries=len(C.ENTRIES), by_status=counts, guards_skipped=SKIPPED,
               enforced=sum(C.enforced(e) for e in C.ENTRIES if e.refused), cases=res, doc_matches=doc_ok,
               failures=bad, ok=not bad)
    if a.out:
        Path(a.out).write_text(json.dumps(rep, indent=1))
    print(json.dumps(dict(entries=rep["entries"], by_status=counts, enforced=rep["enforced"], cases=len(res),
                          doc_matches=doc_ok), indent=None))
    for b in bad:
        print("FAIL", b)
    print("compat_check:", "PASS" if not bad else "FAIL")
    sys.exit(0 if not bad else 1)


if __name__ == "__main__":
    main()
