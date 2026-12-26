"""nablaengine.torch_ffi on Apple GPUs (Metal). On macOS arm64 `nablaengine.torch_ffi` is this module
(nablaengine._backend; DK_BACKEND=cuda|metal overrides): the same functions on CPU tensors, the physics on the GPU
through memory both share."""
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SLOTS = int(os.environ.get("DK_METAL_FFI_SLOTS", "40"))
_STATE = {}


_TOOLS = {}


def _metal_compiler():
    if os.environ.get("DK_METAL_RUNTIME", "0") == "1":
        return False
    if "metal" not in _TOOLS:
        try:
            ok = subprocess.run(["xcrun", "-sdk", "macosx", "metal", "--version"], capture_output=True).returncode == 0
        except FileNotFoundError:
            ok = False
        _TOOLS["metal"] = ok
        if not ok:
            import warnings
            warnings.warn("torch_ffi (Metal): Xcode's Metal compiler (xcrun metal) is not available: the engine's Metal source is "
                          "compiled at run time in every process (same results). For offline builds install Xcode and its "
                          "Metal Toolchain (xcodebuild -downloadComponent MetalToolchain)", RuntimeWarning, stacklevel=3)
    return _TOOLS["metal"]


HOST_SRC = HERE / "engine.swift"
HOST_TARGET = "arm64-apple-macos14.0"
PREBUILT = HERE / "prebuilt" / "libnabla_metal.dylib"


def _quarantined(path):
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    libc.getxattr.restype = ctypes.c_ssize_t
    libc.getxattr.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32, ctypes.c_int]
    return libc.getxattr(str(path).encode(), b"com.apple.quarantine", None, 0, 0, 0) >= 0


def host_library():
    """The engines' host library (engine.swift: model-independent), one per process and source: built once per
    engine.swift into the cache with swiftc, or, where swiftc is missing or fails, the prebuilt one in prebuilt/
    (if it was built from this engine.swift). DK_METAL_PREBUILT_HOST=1 uses the prebuilt one without trying swiftc."""
    if "host" in _TOOLS:
        return _TOOLS["host"]
    sha = hashlib.sha256(HOST_SRC.read_bytes()).hexdigest()
    out = _cache() / f"host_{sha[:16]}" / "libnabla_metal.dylib"
    err = None
    if not out.exists() and os.environ.get("DK_METAL_PREBUILT_HOST", "0") != "1":
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(f".{os.getpid()}.tmp")
        try:
            _run(["swiftc", "-O", "-target", HOST_TARGET, "-module-name", "nabla_metal_ffi", "-emit-library", str(HOST_SRC),
                  "-o", str(tmp)])
            tmp.replace(out)
        except FileNotFoundError:
            err = "swiftc not found"
        except RuntimeError as e:
            err = f"swiftc failed ({e})"
    if not out.exists() or os.environ.get("DK_METAL_PREBUILT_HOST", "0") == "1":
        meta = PREBUILT.with_suffix(".json")
        if not (PREBUILT.exists() and meta.exists() and json.loads(meta.read_text()).get("engine_swift_sha256") == sha):
            raise RuntimeError(
                f"torch_ffi (Metal): no host library for the engine: {err or 'DK_METAL_PREBUILT_HOST=1'}, and the prebuilt "
                "one is not from this engine.swift. Install the Command Line Tools (xcode-select --install) for swiftc")
        if _quarantined(PREBUILT):
            raise RuntimeError(
                f"torch_ffi (Metal): the prebuilt host library {PREBUILT} carries macOS's quarantine attribute (the repository came "
                "from a browser download or an archive unpacked from one), and loading it would wait on Gatekeeper. If "
                f"you trust the copy, clear it: xattr -d com.apple.quarantine {PREBUILT}; or install the Command Line "
                f"Tools (xcode-select --install) so that it is built locally ({err})")
        out = PREBUILT
    _TOOLS["host"] = out
    return out


def library(d):
    """The library a cache entry's engines load: its offline metallib, or its Metal source (compiled at run time) where
    there is no metallib or DK_METAL_RUNTIME=1."""
    d = Path(d)
    if os.environ.get("DK_METAL_RUNTIME", "0") != "1" and (d / "engine.metallib").exists():
        return d / "engine.metallib"
    return d / "engine.metal"


def _cache():
    return Path(os.environ.get("DK_METAL_CACHE", Path.home() / ".cache" / "nablaengine_metal"))


def _run(cmd, **kw):
    r = subprocess.run(cmd, capture_output=True, text=True, **kw)
    if r.returncode:
        raise RuntimeError(f"{' '.join(map(str, cmd[:3]))} ...: {r.stderr[-2000:]}")
    return r.stdout


def metal_defaults(forest):
    """The engines' source-generation switches the Metal builds default to (each overridable by setting it): the tree
    engine's tree-sparse Cholesky with reciprocal pivots (DK_TREE_CHOL=1, DK_TREE_CHOL_EMIT=recip; NEWTON_REUSE, on for
    every tree-engine Metal build, needs its re-solve below 33 dofs); the forest engine's DK_FOREST_TREE_CHOL=1 (single-tree
    models: M, and the Newton factor where every contact pair is with the world or within one chain), DK_FOREST_REUSE_SMALL=1
    (the Newton factor's re-use below 33 dofs where the tree Cholesky does not take it), DK_FOREST_BAM_C2=1 (BAM's
    adjoint), DK_ADJ_STAGE=auto (this part, bitwise the tree factor's gradients, where no contact pair joins two moving bodies).
    docs/configuration.md."""
    os.environ.setdefault("DK_TREE_CHOL_EMIT", "recip")
    if forest:
        for k, v in (("DK_FOREST_TREE_CHOL", "1"), ("DK_FOREST_REUSE_SMALL", "1"), ("DK_FOREST_BAM_C2", "1"),
                     ("DK_ADJ_STAGE", "auto")):
            os.environ.setdefault(k, v)
    else:
        os.environ.setdefault("DK_TREE_CHOL", "1")


def _user_defines():
    out = [d for d in (x.removeprefix("-D") for x in os.environ.get("DK_METAL_FFI_DEFINES", "").split()) if d]
    for d in out:
        if not re.fullmatch(r"[A-Za-z_]\w*(=.*)?", d):
            raise ValueError(f"$DK_METAL_FFI_DEFINES: {d!r} is not NAME or NAME=VALUE (separated by spaces, e.g. "
                             "DK_ADJ_STAGE=2)")
    return out


def build(m, foot_pairs=None, com_body=None, clamp_kv=0, normal=3, clamp_soft=None, sur=None, **options):
    """The Metal build of model m's engine as the package's FFI library builds it (ffi_source.metal_source: every option
    of library_sources applied), for the adjoint variant clamp_kv / normal: a directory with engine.metal, meta.json and,
    with Xcode's Metal compiler, engine.metallib; cached by the source, its constants and the translation's files."""
    from nablaengine.metal.ffi_source import metal_source
    from nablaengine import engines
    metal_defaults(engines.is_forest(m))
    import warnings
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=r"\$DK_FOREST_REUSE_SMALL=1: no effect")
        src, consts, defs, meta = metal_source(m, foot_pairs if foot_pairs is not None else [], com_body, **options)
    soft = [f"DK_METAL_CLAMP_SOFT={_flit(_soft(clamp_kv, clamp_soft))}"] if int(clamp_kv) == 2 else []
    if sur is not None:
        soft += [f"DK_METAL_CONE_MU={_flit(sur[0])}", f"DK_METAL_IMPULSE_CLIP={_flit(sur[1]) if sur[1] else 'INFINITY'}"]
    defines = " ".join([f"DK_ADJ_CLAMP_KV={int(clamp_kv)}", f"DK_ADJ_NORMAL={int(normal)}"] + soft + [d[2:] for d in defs]
                       + _user_defines())
    key = hashlib.sha256((src + defines + (HERE / "to_metal.py").read_text() + (HERE / "prelude.metal").read_text()
                          + (HERE / "engine.swift").read_text() + (HERE / "ffi_source.py").read_text()
                          + Path(__file__).read_text()).encode() + consts.tobytes()).hexdigest()[:16]
    d = _cache() / key
    offline = _metal_compiler()
    if (d / "meta.json").exists() and (d / "engine.metal").exists() and (
            (d / "engine.metallib").exists() or not offline):
        return d
    d.mkdir(parents=True, exist_ok=True)
    (d / "engine.cu").write_text(src)
    consts.tofile(d / "consts.bin")
    meta.update(adj_clamp_kv=int(clamp_kv), adj_normal=int(normal))
    if any(k.startswith("object_") for k in meta["gu_layout"]):
        raise NotImplementedError("torch_ffi (Metal): the adjoint's gctrl rows of the object slots' motion / material "
                                  "words are not wired on Metal (TerrainConfig.object_velocity / object_material)")
    env = dict(os.environ, DK_DEFINES=defines)
    out = _run([sys.executable, str(HERE / "to_metal.py"), str(d / "engine.cu"), str(d / "consts.bin"), str(d / "engine.metal")],
               env=env)
    meta["split"] = "kernel void k_pre(" in (d / "engine.metal").read_text()
    (d / "meta.json").write_text(json.dumps(meta, indent=1))
    (d / "prelude.metal").write_text((HERE / "prelude.metal").read_text())
    if offline:
        _run(["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-fno-fast-math", "-w", "-I", str(HERE), "-c",
              str(d / "engine.metal"), "-o", str(d / "engine.air")])
        _run(["xcrun", "-sdk", "macosx", "metallib", str(d / "engine.air"), "-o", str(d / "engine.metallib")])
    del out
    return d


def init(device=None, artifact=None, model_dir=None, model=None, foot_pairs=None, terrain=None, com_body=None,
         params=None, max_contacts=None, max_rows=None, motor_limits=None, contact_forces=False, actuator=None,
         contact_surrogate=False, foot_wrench=None, contact_frame=False, contact_grad=False, noslip_pairs=None,
         foot_normal=False, capacity_diag=False, clamp_kv=0, normal=3, clamp_soft=None):
    """torch_ffi.init on Metal: the model's engine built (ffi_source: the FFI library's source with these options) and
    translated; returns its info (as torch_ffi's: maxcon, nefc, com_words, con_words, engine, ...). Unlike torch_ffi's
    one library per process, a later init() replaces the current build (e.g. several envs tasks in one process; the
    earlier build's engines are dropped). clamp_kv / normal: the adjoint variant step() and backward() use when they
    are not given one; a call with another builds that variant (once, cached) and uses it from then on."""
    if sys.platform != "darwin":
        raise RuntimeError(f"torch_ffi (Metal): the Metal backend needs macOS on Apple silicon, this is {sys.platform}; "
                           "unset DK_BACKEND or set DK_BACKEND=cuda")
    from nablaengine import actuators, engines, jax_ffi
    from nablaengine.params import as_params
    from nablaengine import compat
    params, act = as_params(params), actuators.resolve(actuator, motor_limits, "torch_ffi (Metal).init")
    m, fp, com = jax_ffi._model(model_dir, model, foot_pairs, com_body)
    E = engines.modules(m)
    compat.check(compat.features(m, interface="torch", backend="metal", forest=E.forest, foot_pairs=fp, terrain=terrain,
                                 params=params, actuator=act, contact_forces=contact_forces, foot_wrench=foot_wrench,
                                 contact_frame=contact_frame, foot_normal=foot_normal, contact_grad=contact_grad,
                                 contact_surrogate=contact_surrogate, noslip_pairs=noslip_pairs,
                                 capacity_diag=capacity_diag, artifact=artifact), "torch_ffi (Metal).init")
    actuators.check_engine(act, E.forest, "torch_ffi (Metal).init")
    act = actuators.bind(act, m)
    m = actuators.prepare_model(act, m)
    motor = act.motor if act is not None else None
    bam = act.bam if act is not None else None
    engines.require(m, fp, com, "torch_ffi (Metal).init")
    mc_in, mr_in, _, _ = jax_ffi.capacity(m, terrain, max_contacts, max_rows)
    cspec = jax_ffi.contact_spec(m, contact_forces, foot_wrench, contact_frame, terrain, foot_normal)
    if cspec is None and contact_grad:
        from nablaengine.g1_engine import contact_forces as _cf
        cspec = _cf.as_spec("last", None, False, terrain is not None, m)
    nsp = jax_ffi._noslip_pairs(m, fp, noslip_pairs)
    opts = {k: v for k, v in (("params", params or None), ("max_contacts", mc_in), ("max_rows", mr_in), ("motor", motor),
                              ("contact_forces", cspec), ("noslip_pairs", nsp), ("bam", bam), ("terrain", terrain),
                              ("surrogate", True if contact_surrogate else None),
                              ("contact_grad", True if contact_grad else None),
                              ("capacity_diag", True if capacity_diag else None))
            if v is not None}
    v = (int(clamp_kv), int(normal), _soft(clamp_kv, clamp_soft), _C._sur(0.0, None) if contact_surrogate else None)
    d = build(m, fp, com, *v, **opts)
    host_library()
    from nablaengine.metal.engine import MetalEngine
    meta = json.loads((d / "meta.json").read_text())
    _STATE.update(dir=d, base_dir=d, meta=meta, ME=MetalEngine, engines={}, lock=threading.Lock(), model=m,
                  variant=v, terrain_cfg=terrain, build_args=(m, fp, com, opts), variants={})
    _STATE["variants"][v] = (d, meta, _STATE["engines"])
    info = dict(maxcon=meta["maxcon"], nefc=meta["nefc"], com_words=meta["com_words"], con_words=meta["con_words"],
                rec_words=meta["rec_words"], artifact=str(library(d)), backend="metal", engine=meta["engine"],
                foot_pairs=list(fp), com_body=com, params=list(params.fields) if params else None,
                actuator=(actuator if isinstance(actuator, str) else motor_limits if isinstance(motor_limits, str)
                          else None if act is None else "custom"),
                act_words=int(meta["act_words"]), bam=bam is not None, nv=m.nv, nu=m.nu,
                contact_forces=jax_ffi.contact_info(m, cspec), kinematics=bool(meta.get("kinematics")), split=bool(meta.get("split")),
                terrain=terrain.key() if terrain is not None else None,
                com_layout={k: list(v) for k, v in jax_ffi.com_layout(m, terrain, params or None).items()},
                adj_clamp_kv=v[0], adj_normal=v[1], adj_clamp_soft=v[2], contact_surrogate=bool(contact_surrogate),
                contact_grad=bool(contact_grad), capacity_diag=bool(capacity_diag), info_words=6 if capacity_diag else 4)
    _STATE["info"] = info
    return info


def _soft(clamp_kv, clamp_soft):
    d = _C._soft(clamp_kv, clamp_soft)
    return None if d is None else float(np.float32(d))


def _put_ctrl(eng, t, ctrl, kv):
    if kv == 2:
        if ctrl is None:
            raise ValueError("torch_ffi (Metal).backward: clamp_kv=2 needs ctrl= (the step's controls)")
        u = np.ascontiguousarray(ctrl if isinstance(ctrl, np.ndarray) else _np(ctrl), dtype=np.float32).reshape(-1)
        eng.state(t)["bam"].reshape(-1)[:u.size] = u


def _put_gcon(eng, gcon):
    if eng.gcon is None:
        return
    if gcon is None:
        eng.gcon[0] = 0.0
        return
    g = np.ascontiguousarray(gcon if isinstance(gcon, np.ndarray) else _np(gcon), dtype=np.float32)
    if g.ndim != 2 or g.shape[1] != eng.con_width:
        raise ValueError(f"g_contacts: (B, {eng.con_width}), got {tuple(g.shape)}")
    eng.gcon[0] = 1.0
    eng.gcon[4:4 + g.size] = g.reshape(-1)


def _use_variant(clamp_kv, normal, clamp_soft=None, cone_mu=0.0, impulse_clip=None):
    cur = _STATE["variant"]
    kv = cur[0] if clamp_kv is None else int(clamp_kv)
    if cur[3] is None and (cone_mu or impulse_clip is not None):
        raise ValueError("cone_mu / impulse_clip need a library built with init(contact_surrogate=True)")
    v = (kv, cur[1] if normal is None else int(normal), _soft(kv, clamp_soft),
         None if cur[3] is None else _C._sur(cone_mu, impulse_clip))
    if v == cur:
        return
    if (v[0], v[1]) not in VARIANTS:
        raise ValueError(f"torch_ffi (Metal): adjoint variant clamp_kv={v[0]}, normal={v[1]}: one of {VARIANTS}")
    if v[0] == 2 and _STATE["info"].get("act_words"):
        raise ValueError("torch_ffi (Metal): the BAM servo model's adjoint: clamp_kv 0 or 1 (its servo force has no kv; as on CUDA)")
    if _STATE.get("terrain_cfg"):
        raise NotImplementedError("torch_ffi (Metal): another adjoint variant than init()'s in a terrain build")
    with _STATE["lock"]:
        if v not in _STATE["variants"]:
            m, fp, com, opts = _STATE["build_args"]
            d = build(m, fp, com, *v, **opts)
            _STATE["variants"][v] = (d, json.loads((d / "meta.json").read_text()), {})
        d, meta, eng = _STATE["variants"][v]
        _STATE.update(dir=d, base_dir=d, meta=meta, engines=eng, variant=v)
        _STATE["info"].update(adj_clamp_kv=v[0], adj_normal=v[1], adj_clamp_soft=v[2])



_TER_FIELDS = (("box", "boxes", "float"), ("hfh", "hf_head", "float"), ("hfi", "hf_int", "int"), ("hfd", "hf_data", "float"),
               ("grid", "grid", "float"), ("cstart", "cell_start", "int"), ("citems", "cell_items", "int"),
               ("ecell", "elem_cell", "int"))


def _terrain_text(packed):
    out = ["// a terrain's data (set_terrain), included before engine.metal"]
    for name, key, typ in _TER_FIELDS:
        a = np.asarray(packed[key]).reshape(-1)
        if a.size == 0:
            a = np.zeros(1, np.float32 if typ == "float" else np.int32)
        vals = ", ".join(_flit(x) if typ == "float" else str(int(x)) for x in a)
        out.append(f"constant {typ} dk_ter_{name}[{a.size}] = {{{vals}}};")
    out.append("#define DK_TERRAIN_INIT {" + ", ".join(f"dk_ter_{n}" for n, _, _ in _TER_FIELDS) + "}")
    return "\n".join(out) + "\n"


def _flit(x):
    s = "%.9g" % float(x)
    return (s if any(c in s for c in ".en") else s + ".0") + "f"


def set_terrain(terrain, device=None, cell=1.0):
    """torch_ffi.set_terrain on Metal: a nablaengine.terrain.Terrain for a terrain build (init(terrain=)); replaces the
    previous one. The terrain is compiled into the build (cached by its data): the first set of a terrain takes a
    compilation, and the engines are made again (call it before stepping, as a new terrain's worlds start anew)."""
    if not _STATE.get("terrain_cfg"):
        raise RuntimeError("set_terrain needs a terrain build: init(terrain=TerrainConfig(...))")
    packed = terrain.pack(cell)
    from nablaengine import jax_ffi
    jax_ffi._terrain_material_check(packed, _STATE["info"])
    text = _terrain_text(packed)
    if getattr(_STATE["terrain_cfg"], "terrain_material", False):
        mat = np.asarray(terrain.material_upload(_STATE["terrain_cfg"]), np.float32).reshape(-1)
        if mat.size == 0:
            mat = np.zeros(1, np.float32)
        text += (f"constant float dk_ter_tmat[{mat.size}] = {{{', '.join(_flit(x) for x in mat)}}};\n"
                 "#define DK_TERRAIN_TMAT dk_ter_tmat\n")
    _STATE["terrain_sand"] = packed.get("sand")
    base = _STATE["base_dir"]
    key = hashlib.sha256(text.encode() + (base / "engine.metal").read_bytes()).hexdigest()[:16]
    d = base / f"terrain_{key}"
    offline = _metal_compiler()
    if not (d / "engine.metal").exists() or (offline and not (d / "engine.metallib").exists()):
        d.mkdir(parents=True, exist_ok=True)
        (d / "terrain.metal").write_text(text)
        (d / "engine.metal").write_text(text + (base / "engine.metal").read_text())
        (d / "prelude.metal").write_text((base / "prelude.metal").read_text())
        if offline:
            _run(["xcrun", "-sdk", "macosx", "metal", "-std=metal3.1", "-fno-fast-math", "-w", "-I", str(base), "-I",
                  str(HERE), "-include", str(d / "terrain.metal"), "-c", str(base / "engine.metal"), "-o",
                  str(d / "engine.air")])
            _run(["xcrun", "-sdk", "macosx", "metallib", str(d / "engine.air"), "-o", str(d / "engine.metallib")])
        (d / "meta.json").write_text((base / "meta.json").read_text())
    with _STATE["lock"]:
        _STATE["dir"], _STATE["engines"] = d, {}
        _STATE.pop("last", None)


def grid_pattern(size=(1.0, 1.0), resolution=0.1, direction=(0.0, 0.0, -1.0), device=None):
    """torch_ffi.grid_pattern: (offsets (N, 3), directions (N, 3)) of a grid of parallel rays in the frame."""
    import torch
    x = torch.arange(-size[0] / 2, size[0] / 2 + resolution * 0.5, resolution, device=device, dtype=torch.float32)
    y = torch.arange(-size[1] / 2, size[1] / 2 + resolution * 0.5, resolution, device=device, dtype=torch.float32)
    gx, gy = torch.meshgrid(x, y, indexing="xy")
    off = torch.zeros((gx.numel(), 3), device=device, dtype=torch.float32)
    off[:, 0], off[:, 1] = gx.flatten(), gy.flatten()
    d = torch.tensor(direction, device=device, dtype=torch.float32)
    return off, (d / d.norm()).unsqueeze(0).expand(gx.numel(), 3).clone()


def _yaw_rotation(rot):
    import torch
    x = rot[:, :, 0].clone()
    x[:, 2] = 0
    xn = x.norm(dim=1)
    sing = xn < 0.1
    if sing.any():
        y = rot[:, :, 1].clone()
        y[:, 2] = 0
        y = y / y.norm(dim=1).clamp(min=1e-6).unsqueeze(-1)
        xy = torch.zeros_like(y)
        xy[:, 0], xy[:, 1] = y[:, 1], -y[:, 0]
        x[sing] = xy[sing]
        xn[sing] = 1.0
    x = x / xn.clamp(min=1e-6).unsqueeze(-1)
    out = torch.zeros((rot.shape[0], 3, 3), device=rot.device, dtype=rot.dtype)
    out[:, 0, 0], out[:, 1, 0], out[:, 0, 1], out[:, 1, 1], out[:, 2, 2] = x[:, 0], x[:, 1], -x[:, 1], x[:, 0], 1
    return out


def raycast(pos, rot, offsets, directions, alignment="base", max_distance=10.0):
    """torch_ffi.raycast on Metal: rays from frames against the terrain (dict distances (B, N), normals_w (B, N, 3),
    hit_pos_w (B, N, 3)); forward only."""
    import ctypes
    import torch
    if not _STATE.get("terrain_cfg"):
        raise RuntimeError("raycast needs a terrain build: init(terrain=TerrainConfig(...)) and set_terrain()")
    if alignment == "base":
        R = rot
    elif alignment == "yaw":
        R = _yaw_rotation(rot)
    elif alignment == "world":
        R = torch.eye(3, device=rot.device, dtype=rot.dtype).unsqueeze(0).expand(rot.shape[0], -1, -1)
    else:
        raise ValueError(f"alignment {alignment!r}: 'base', 'yaw' or 'world'")
    B, N = pos.shape[0], offsets.shape[0]
    origins = (pos.unsqueeze(1) + torch.einsum("bij,nj->bni", R, offsets)).contiguous()
    rays = torch.einsum("bij,nj->bni", R, directions).contiguous()
    o, v = _np(origins).reshape(-1), _np(rays).reshape(-1)
    dist, nrm = np.empty(B * N, np.float32), np.empty(B * N * 3, np.float32)
    eng = _engine(1, 4)[0]
    L = eng._L
    L.dkm_rays.restype = ctypes.c_int32
    L.dkm_rays.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_float,
                           ctypes.c_void_p, ctypes.c_void_p]
    rc = L.dkm_rays(eng._h, B * N, o.ctypes.data, v.ctypes.data, float(max_distance), dist.ctypes.data, nrm.ctypes.data)
    if rc:
        raise RuntimeError(f"dkm_rays: {rc}")
    dist_t = torch.from_numpy(dist.reshape(B, N)).to(pos.device)
    nrm_t = torch.from_numpy(nrm.reshape(B, N, 3)).to(pos.device)
    hit = dist_t >= 0
    hit_pos = torch.where(hit.unsqueeze(-1), origins + rays * dist_t.clamp(min=0).unsqueeze(-1), origins)
    return dict(distances=dist_t, normals_w=nrm_t, hit_pos_w=hit_pos)


def _engine(B, nsub, i=0):
    pools = _STATE["engines"].setdefault((B, nsub, threading.get_ident()), [])
    while len(pools) <= i:
        d = _STATE["dir"]
        eng = _STATE["ME"](library(d), d, B, horizon=SLOTS, lib=host_library(), nsub=nsub,
                           strict=False)
        if _STATE["meta"].get("kinematics"):
            eng.kin_setup(library(d), _STATE["meta"]["nbody"])
        pools.append([eng, 0, set()])
    return pools[i]


def _tape_slot(B, nsub):
    i = 0
    while True:
        e = _engine(B, nsub, i)
        T = e[0].T
        for _ in range(T):
            t, e[1] = e[1], (e[1] + 1) % T
            if t not in e[2]:
                e[2].add(t)
                return e, t
        i += 1


def _np(x):
    import torch
    return x.detach().to("cpu", torch.float32).contiguous().numpy()


def _forward(qpos, qvel, warm, ctrl, friction, com, iterations, substeps, tape, act=None):
    B = qpos.shape[0]
    if tape:
        e, t = _tape_slot(B, int(substeps))
    else:
        e, t = _engine(B, int(substeps)), 0
    eng = e[0]
    s = eng.state(t)
    s["qpos"][:], s["qvel"][:], s["warm"][:] = _np(qpos), _np(qvel), _np(warm)
    s["bam"][:] = 0.0 if act is None else _np(act)
    eng.ctrl[t] = _np(ctrl)
    eng.fric[:], eng.com[:] = _np(friction), _np(com)[:, :eng.com_words]
    eng.forward(t, t + 1, iterations=int(iterations), tape=tape)
    _count_forward(eng.flags[:B])
    _STATE["last"] = (eng, B, qpos.device)
    o = eng.state(t + 1)
    return [o["qpos"].copy(), o["qvel"].copy(), o["warm"].copy()] + ([o["bam"].copy()] if act is not None else []), (e, t)


def step(qpos, qvel, warm, ctrl, friction, com, *, iterations=10, substeps=4, clamp_kv=None, normal=None, clamp_soft=None,
         grad_decay=1.0, kinematics=False, contacts=False, act=None, cone_mu=0.0, impulse_clip=None):
    """torch_ffi.step on Metal: (qpos', qvel', warm'); kinematics=True: + (qpos_n, xpos, xquat, cvel, subtree_com) of the
    output state (differentiable); contacts=True: the last substep's contact table (B, maxcon * con_words) after warm'
    (not differentiable); act: the BAM servo model's state (B, act_words) in a BAM build (required there, refused
    elsewhere): (qpos', qvel', warm', act'[, contacts]), differentiable in act too, no kinematics outputs.
    clamp_kv / normal / clamp_soft / cone_mu / impulse_clip: as torch_ffi's; another adjoint variant than the
    current one builds it (not with terrain)."""
    import torch
    aw = _STATE["info"].get("act_words", 0)
    if (act is None) != (not aw):
        raise ValueError("torch_ffi (Metal).step: a BAM build needs act= (its state rows); other builds refuse it")
    if act is not None and kinematics:
        raise ValueError("torch_ffi (Metal).step: the BAM servo model's step has no kinematics outputs (as torch_ffi's)")
    _use_variant(clamp_kv, normal, clamp_soft, cone_mu, impulse_clip)
    dev = qpos.device
    args = (qpos, qvel, ctrl) + ((act,) if act is not None else ())
    want_con = bool(contacts) and bool(_STATE["info"].get("contact_grad")) and act is None
    if torch.is_grad_enabled() and any(x.requires_grad for x in args):
        r = _Step.apply(qpos, qvel, warm, ctrl, friction, com, act, int(iterations), int(substeps), float(grad_decay),
                        want_con)
        if want_con:
            kin = tuple(_Kin.apply(r[0], r[1], com)) if kinematics else ()
            return tuple(r[:3]) + (r[3],) + kin
    else:
        out, _ = _forward(qpos, qvel, warm, ctrl, friction, com, iterations, substeps, False, act)
        r = tuple(torch.from_numpy(x).to(dev) for x in out)
    con = (_contact_tensor(dev),) if contacts else ()
    kin = tuple(_Kin.apply(r[0], r[1], com)) if kinematics else ()
    return tuple(r) + con + kin


def _tensor(x, dev):
    import torch
    return torch.from_numpy(np.array(x, copy=True, order="C")).to(dev)


def forward(qpos, qvel, warm, ctrl, friction, com, *, iterations=10, substeps=4, tape=False, kinematics=False,
            contacts=False, act=None):
    """torch_ffi.forward on Metal (no autograd): (qpos', qvel', warm', info (B, 4) int32[, contacts][, tape][, the
    kinematics outputs]); a BAM build: (qpos', qvel', warm', act', info[, contacts][, tape]). The tape is a copy of the
    engine's record (B, substeps * rec_words), for backward()."""
    import torch
    with torch.no_grad():
        dev = qpos.device
        out, (e, t) = _forward(qpos, qvel, warm, ctrl, friction, com, iterations, substeps, bool(tape), act)
        eng = e[0]
        B = qpos.shape[0]
        info = torch.from_numpy(eng.info[:B].copy()).to(dev)
        tp = ()
        if tape:
            tp = (_tensor(eng.tape[t, :B], dev),)
            e[2].discard(t)
        base = tuple(_tensor(x, dev) for x in out[:3])
        con = (_contact_tensor(dev),) if contacts else ()
        if act is not None:
            if kinematics:
                raise ValueError("torch_ffi (Metal).forward: the BAM servo model's step has no kinematics outputs (as "
                                 "torch_ffi's)")
            return base + (_tensor(out[3], dev), info) + con + tp
        kin = tuple(_Kin.apply(base[0], base[1], com)) if kinematics else ()
        return base + (info,) + con + tp + kin


def backward(tape, friction, com, g_qpos, g_qvel, *, substeps=4, clamp_kv=None, normal=None, ctrl=None, clamp_soft=None,
             kinematics=None, act=None, g_act=None, cone_mu=0.0, impulse_clip=None, g_contacts=None):
    """torch_ffi.backward on Metal: the adjoint of one control step from forward()'s tape: (g_qpos, g_qvel, g_ctrl, info
    (B,) int32); with per-world parameters (g_qpos, g_qvel, g_ctrl, info, g_params, g_friction); a BAM build: act (the
    step's input state) and g_act (the cotangent of act'; None: zeros) -> (g_qpos, g_qvel, g_ctrl, g_act, info), with
    per-world parameters then (g_params, g_friction)."""
    import torch
    if kinematics is not None:
        if _STATE["info"].get("act_words"):
            raise ValueError("torch_ffi (Metal).backward: the BAM servo model's adjoint has no kinematics outputs")
        kin = tuple(kinematics)
        if len(kin) != 7:
            raise ValueError("kinematics = (qpos', qvel', g_qpos_n, g_xpos, g_xquat, g_cvel, g_subtree_com)")
        with torch.no_grad():
            gq, gv = _kin_vjp(kin[0], kin[1], com, kin[2:])
        return backward(tape, friction, com, g_qpos + gq, g_qvel + gv, substeps=substeps, clamp_kv=clamp_kv,
                        normal=normal, ctrl=ctrl, clamp_soft=clamp_soft, cone_mu=cone_mu, impulse_clip=impulse_clip,
                        g_contacts=g_contacts)
    if g_contacts is not None and not _STATE["info"].get("contact_grad"):
        raise ValueError("g_contacts needs a library built with init(contact_grad=True)")
    _use_variant(clamp_kv, normal, clamp_soft, cone_mu, impulse_clip)
    aw = _STATE["info"].get("act_words", 0)
    if aw and act is None:
        raise ValueError("torch_ffi (Metal).backward: a BAM build needs act= (the step's input state)")
    with torch.no_grad():
        dev = tape.device
        B = tape.shape[0]
        with _STATE["lock"]:
            e, t = _tape_slot(B, int(substeps))
            e[2].discard(t)
            eng = e[0]
            eng.tape[t, :B] = _np(tape)
            eng.state(t)["bam"][:] = 0.0 if act is None else _np(act)
            _put_ctrl(eng, t, ctrl, _STATE["variant"][0])
            _put_gcon(eng, g_contacts)
            c = eng.cot(t + 1)
            c["gq"][:], c["gv"][:] = _np(g_qpos), _np(g_qvel)
            c["gb"][:] = 0.0 if g_act is None else _np(g_act)
            eng.fric[:], eng.com[:] = _np(friction), _np(com)[:, :eng.com_words]
            eng.adjoint(t, t + 1, loss=False)
            _count_backward(B)
            c0 = eng.cot(t)
            gq, gv, gu = _tensor(c0["gq"], dev), _tensor(c0["gv"], dev), eng.gctrl[t]
            info = torch.from_numpy(eng.adj_info[:B].copy()).to(dev)
            npw = eng.gu_words - eng.nu - 1
            if aw:
                pw = ((_tensor(gu[:, eng.nu:eng.nu + npw], dev), _tensor(gu[:, eng.nu + npw], dev)) if npw > 0 else ())
                return (gq, gv, _tensor(gu[:, :eng.nu], dev), _tensor(c0["gb"], dev), info) + pw
            if npw > 0:
                return (gq, gv, _tensor(gu[:, :eng.nu], dev), info, _tensor(gu[:, eng.nu:eng.nu + npw], dev),
                        _tensor(gu[:, eng.nu + npw], dev))
            return gq, gv, _tensor(gu[:, :eng.nu], dev), info


def _contact_tensor(dev):
    import torch
    eng, B, _ = _STATE["last"]
    return torch.from_numpy(eng.con[:B].reshape(B, -1).copy()).to(dev)


def contact_table(con, substeps=None):
    """torch_ffi.contact_table: the contact output of forward / step (contacts=True), (B, width), as last_contacts'
    dict (per-substep tables, foot wrenches, tangents, terrain element with contact_forces' options)."""
    import torch
    from nablaengine.g1_engine import contact_forces as _cf
    out = _cf.decode(con, _STATE["info"], substeps, _STATE.get("terrain_sand"))
    out["pair"] = out["pair"].to(torch.int32)
    out["valid"] = out["pair"] >= 0
    return out


def kinematics(qpos, qvel, com):
    """torch_ffi.kinematics on Metal: (qpos_n, xpos, xquat, cvel, subtree_com), differentiable in qpos and qvel."""
    return tuple(_Kin.apply(qpos, qvel, com))


def _kin_engine(B):
    if not _STATE["meta"].get("kinematics"):
        raise ValueError("torch_ffi (Metal): this build has no kinematics kernels")
    return _engine(B, 4)[0]


def _make_kin():
    import torch

    class Kin(torch.autograd.Function):
        @staticmethod
        def forward(ctx, qpos, qvel, com):
            B = qpos.shape[0]
            eng = _kin_engine(B)
            with _STATE["lock"]:
                eng.kin_in["q"][:], eng.kin_in["v"][:] = _np(qpos), _np(qvel)
                eng.kin_in["com"][:] = _np(com)[:, :eng.com_words]
                eng.kinematics()
                out = [torch.from_numpy(eng.kin_out[k].copy()).to(qpos.device)
                       for k in ("qpos_n", "xpos", "xquat", "cvel", "subtree_com")]
            ctx.save_for_backward(qpos, qvel, com)
            return tuple(out)

        @staticmethod
        def backward(ctx, *g):
            qpos, qvel, com = ctx.saved_tensors
            return _kin_vjp(qpos, qvel, com, g) + (None,)
    return Kin


def _kin_vjp(qpos, qvel, com, g):
    import torch
    B = qpos.shape[0]
    eng = _kin_engine(B)
    with _STATE["lock"]:
        eng.kin_in["q"][:], eng.kin_in["v"][:] = _np(qpos), _np(qvel)
        eng.kin_in["com"][:] = _np(com)[:, :eng.com_words]
        for k, gk in zip(("qpos_n", "xpos", "xquat", "cvel", "subtree_com"), g):
            eng.kin_cot[k][:] = 0.0 if gk is None else _np(gk)
        eng.kin_gin["gq"][:], eng.kin_gin["gv"][:] = 0.0, 0.0
        eng.kinematics_vjp()
        gq = torch.from_numpy(eng.kin_grad["gq"].copy()).to(qpos.device)
        gv = torch.from_numpy(eng.kin_grad["gv"].copy()).to(qpos.device)
    return gq, gv


class _LazyKin:
    def __getattr__(self, name):
        global _Kin
        _Kin = _make_kin()
        return getattr(_Kin, name)


_Kin = _LazyKin()


def last_contacts(device=None):
    """torch_ffi.last_contacts: the contacts of the last substep of the most recent forward, a dict of (B, maxcon) tensors
    valid, pair, dist, pos, normal (and force, force_normal with the forest engine); None before any forward."""
    import torch
    last = _STATE.get("last")
    if last is None:
        return None
    eng, B, dev = last
    return contact_table(torch.from_numpy(eng.con[:B].copy()).to(dev))


def _make_step():
    import torch

    class Step(torch.autograd.Function):
        @staticmethod
        def forward(ctx, qpos, qvel, warm, ctrl, friction, com, act, iterations, substeps, grad_decay, want_con=False):
            out, (e, t) = _forward(qpos, qvel, warm, ctrl, friction, com, iterations, substeps, True, act)
            ctx.has_act, ctx.want_con = act is not None, bool(want_con)
            if want_con:
                out = out + [e[0].con[:qpos.shape[0]].copy()]
            ctx.e, ctx.t, ctx.dev, ctx.gd = e, t, qpos.device, grad_decay
            ctx.fric, ctx.com = _np(friction).copy(), _np(com)[:, :e[0].com_words].copy()
            ctx.ctrl = _np(ctrl).copy() if _STATE["variant"][0] == 2 else None
            res = tuple(torch.from_numpy(x).to(qpos.device) for x in out)
            ctx.mark_non_differentiable(res[2])
            return res

        @staticmethod
        def backward(ctx, gq, gv, _gw, *rest):
            ga = rest[0] if ctx.has_act else None
            gc = rest[-1] if ctx.want_con else None
            e, t = ctx.e, ctx.t
            eng = e[0]
            c = eng.cot(t + 1)
            c["gq"][:] = 0.0 if gq is None else _np(gq)
            c["gv"][:] = 0.0 if gv is None else _np(gv)
            c["gb"][:] = 0.0 if ga is None else _np(ga)
            eng.fric[:], eng.com[:] = ctx.fric, ctx.com
            _put_ctrl(eng, t, ctx.ctrl, 2 if ctx.ctrl is not None else 0)
            _put_gcon(eng, gc)
            eng.adjoint(t, t + 1, loss=False)
            _count_backward(eng.nw)
            c0 = eng.cot(t)
            T = lambda x, f=1.0: torch.from_numpy(np.ascontiguousarray(x) * np.float32(f)).to(ctx.dev)
            gu = eng.gctrl[t]
            gfr = gcom = None
            npw = eng.gu_words - eng.nu - 1
            if npw > 0:
                gcom = torch.zeros((gu.shape[0], eng.com_words), dtype=torch.float32)
                gcom[:, eng.com_words - npw:] = torch.from_numpy(np.ascontiguousarray(gu[:, eng.nu:eng.nu + npw]))
                gcom, gfr = gcom.to(ctx.dev), T(gu[:, eng.nu + npw])
            gact = T(c0["gb"], ctx.gd) if ctx.has_act else None
            r = (T(c0["gq"], ctx.gd), T(c0["gv"], ctx.gd), None, T(gu[:, :eng.nu]), gfr, gcom, gact, None, None, None,
                 None)
            e[2].discard(t)
            return r
    return Step


class _Lazy:
    def __getattr__(self, name):
        global _Step
        _Step = _make_step()
        return getattr(_Step, name)


_Step = _Lazy()



def _cuda_module():
    import importlib.util
    name = "nablaengine._torch_ffi_cuda"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, HERE.parent / "torch_ffi.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


_C = _cuda_module()
(ITERATIONS, SUBSTEPS, CLAMP_KV, NORMAL, CLAMP_SOFT, GRAD_DECAY, DIAG, OVERFLOW_CONTACTS, OVERFLOW_ROWS, NONFINITE_QPOS,
 NONFINITE_QVEL, NONFINITE_CTRL, NONFINITE_COT, NONFINITE_SHIFT, VARIANTS) = (
    _C.ITERATIONS, _C.SUBSTEPS, _C.CLAMP_KV, _C.NORMAL, _C.CLAMP_SOFT, _C.GRAD_DECAY, _C.DIAG, _C.OVERFLOW_CONTACTS,
    _C.OVERFLOW_ROWS, _C.NONFINITE_QPOS, _C.NONFINITE_QVEL, _C.NONFINITE_CTRL, _C.NONFINITE_COT, _C.NONFINITE_SHIFT,
    _C.VARIANTS)
scale_grad, capacity_counts, warn_overflow, set_overflow_warnings = (_C.scale_grad, _C.capacity_counts, _C.warn_overflow,
                                                                     _C.set_overflow_warnings)
_DIAG_ON = [True]


def cache_dir():
    """Where the Metal builds are cached ($DK_METAL_CACHE, default ~/.cache/nablaengine_metal)."""
    return _cache()


def tape_bytes(nworld, substeps=SUBSTEPS, steps=1):
    """Bytes of the tapes of `steps` differentiated control steps."""
    if not _STATE:
        init()
    return 4 * _STATE["info"]["rec_words"] * substeps * nworld * steps


_DIAG_COUNT = dict.fromkeys(DIAG, 0)


def _count_forward(flags):
    if not _DIAG_ON[0]:
        return
    c = _DIAG_COUNT
    c["fwd_calls"] += 1
    c["fwd_worlds"] += int(flags.size)
    c["fwd_unsupported_worlds"] += int(((flags & ~(4 | 16)) != 0).sum())
    c["fwd_contact_overflow_worlds"] += int(((flags & 4) != 0).sum())
    c["fwd_row_overflow_worlds"] += int(((flags & 16) != 0).sum())


def _count_backward(B):
    if _DIAG_ON[0]:
        _DIAG_COUNT["bwd_calls"] += 1
        _DIAG_COUNT["bwd_rows"] += int(B)


def set_diagnostics(enabled):
    """Switch the counters on (the default) or off; returns the previous setting."""
    prev = _DIAG_ON[0]
    _DIAG_ON[0] = bool(enabled)
    return prev


def diagnostics(device=None):
    """The counters (int64 (len(DIAG),) tensor, DIAG order). On Metal only fwd_calls, fwd_worlds,
    fwd_unsupported_worlds, the two overflow counts, bwd_calls and bwd_rows are counted; the others stay 0."""
    import torch
    return torch.tensor([_DIAG_COUNT[k] for k in DIAG], dtype=torch.int64)


def read_diagnostics(device=None, reset=True):
    """The counters as {name: int} (diagnostics()); reset=True zeroes them afterwards."""
    out = dict(_DIAG_COUNT)
    if reset:
        for k in _DIAG_COUNT:
            _DIAG_COUNT[k] = 0
    if _C._OVERFLOW_WARN[0]:
        warn_overflow(out)
    return out
