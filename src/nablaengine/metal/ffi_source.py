"""The engine source of the package's FFI library (jax_ffi.library_sources: the same text torch_ffi / jax_ffi build for
CUDA, with every init() option applied: capacities, per-world parameters, actuator limits, contact forces, ...) in the
form to_metal.py translates: the forward unit's engine text (device code, the host kernels, the kinematics kernels)
followed by its constants loader as the check program writes it."""
import re

from nablaengine import engines, jax_ffi

LOADER_HEAD = ("\n// (the unit's constants loader, as the check program has it)\n"
               "static void dk_load_consts() {\n  std::vector<float> cf = readf(path, 0);\n  const float* p = cf.data();\n")
LOADER_TAIL = "\n#define IN(name, n)\n}\n"


def _define(text, name):
    mt = re.search(rf"^#define {name} (\d+)\b", text, flags=re.M)
    return int(mt.group(1)) if mt else None


def metal_source(m, foot_pairs=None, com_body=None, **options):
    """options: library_sources' (max_contacts, max_rows, params, motor, contact_forces, bam, surrogate, contact_grad,
    noslip_pairs, capacity_diag, terrain)."""
    units, consts, defines = jax_ffi.library_sources(m, foot_pairs, forward_unit=False, target="sm_86",
                                                     com_body=com_body, **options)
    name = f"{jax_ffi._tag(jax_ffi.FWD_VARIANT)}.cu"
    u = units[name]
    a = u.index("namespace {") + len("namespace {")
    b = u.index("// per device: k_adjoint's dynamic shared memory")
    engine = u[a:b]
    mark = "// the adjoint of one control step (nsub substeps) per world"
    c0 = engine.find("// ---- contact_forces (contact_forces.py)")
    if c0 >= 0:
        c1 = engine.index("__global__ void k_substep(", c0)
        c1 = engine.rfind("\n}\n", c0, c1) + 3
        block, engine = engine[c0:c1], engine[:c0] + engine[c1:]
        engine = engine.replace(mark, block + "\n" + mark, 1)
    k0 = engine.find("\n// ---- kinematics outputs (")
    if k0 >= 0:
        kin, engine = engine[k0:], engine[:k0]
        engine = engine.replace(mark, "#define KIN_WPB 1\n" + kin + "\n" + mark, 1)
    l0 = u.index("_upload(const float* p, cudaStream_t st) {")
    l0 = u.index("\n", l0) + 1
    l1 = u.index("  int dev = -1;", l0)
    load = re.sub(r"cudaMemcpyToSymbolAsync\((.*?), 0, cudaMemcpyHostToDevice, st\);", r"cudaMemcpyToSymbol(\1);",
                  u[l0:l1]).rstrip()
    if "cudaMemcpyToSymbolAsync" in load:
        raise ValueError("metal_source: a loader line not understood")
    src = engine + LOADER_HEAD + load + LOADER_TAIL
    defs = [d for d in defines[name] if not d.startswith(("-DDK_ADJ_CLAMP_KV=", "-DDK_ADJ_NORMAL="))]
    E = engines.modules(m)
    from nablaengine import features
    lay = features.layout(m, terrain=options.get("terrain"), params=options.get("params"), bam=options.get("bam"),
                          motor=options.get("motor"), max_contacts=options.get("max_contacts"),
                          max_rows=options.get("max_rows"), contact_forces=options.get("contact_forces", False),
                          capacity_diag=options.get("capacity_diag", False), foot_pairs=foot_pairs)
    meta = dict(nq=m.nq, nv=m.nv, nu=m.nu, nbody=m.nbody, maxcon=_define(engine, "MAXCON"), nefc=_define(engine, "NEFC"),
                rec_words=_define(engine, "REC_WORDS"),
                com_words=lay.com_words, gu_words=lay.gu_words, gu_layout={k: list(v) for k, v in lay.gu().items()},
                act_words=lay.act_words,
                terrain=options.get("terrain") is not None,
                con_words=jax_ffi.con_words(m, options.get("contact_forces", False)), bam=False,
                contact_info=jax_ffi.contact_info(m, options.get("contact_forces")),
                info_words=6 if options.get("capacity_diag") else 4, contact_grad=bool(options.get("contact_grad")),
                nconst=len(consts), timestep=float(m.opt.timestep), engine=E.name,
                kinematics="k_kin(" in engine)
    return src, consts, defs, meta
