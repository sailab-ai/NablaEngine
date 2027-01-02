"""The costly contact geometry of the adjoint in kernels of its own ahead of k_adjoint (DK_ADJ_POOL; default 0, the text
unchanged).

k_adjoint replays each contact's collision over dual numbers, along the 12 pose directions of its two geoms, on the
contact's lane. For box-box (separating axis), sphere-box and capsule-box pairs (forest_engine.adj_pool_box) and for convex
pairs with a cylinder or a mesh (forest_engine.adj_pool_convex) that code dominates the kernel: the warp, and every world
of its wave, waits for the slowest lane, and its registers and code size set how many worlds fit an SM. The replay reads
the substep's poses and not the cotangents, so with the pool it runs before k_adjoint, for all worlds and substeps side by
side:

  1. k_apool_prep (one block per world and substep) replays the poses and rows as adj_substep / adj_contacts do (their
     own text), stores the geom poses and queues the contacts with a quadratic row;
  2. the parts' kernels run the queued replays and write each contact's values and 12 x 7 tangents (dist, pos, normal);
  3. k_adjoint loads them in place of its replay and contracts the tangents with the contact's cotangent.

Gradients: bitwise the default build's for sphere-box, capsule-box and cylinder pairs, to rounding for box-box and
mesh pairs (nvcc fuses other multiply-adds in the other kernels; built with -fmad=false, adj_pool_check's scenes are
bitwise there too). The forward is not touched.

The pool's memory (apool_bytes, one buffer per device) belongs to the FFI unit: JAX reserves it when backward is traced,
other callers at the first call, neither inside a CUDA graph capture; a smaller earlier buffer is kept (a captured graph
may hold its address). The calls of one device share it and must run one after the other. Metal builds
refuse the switch (nablaengine.compat). A model with $DK_CONTACT_REFRESH > 1 has no such pairs: its text is unchanged."""
import os
import re

from nablaengine.features import hooks

VAR = "DK_ADJ_POOL"
MODES = {"0": (), "1": ("box", "convex"), "box": ("box",), "convex": ("convex",)}


def parts():
    """$DK_ADJ_POOL's parts: 0 (default) none, box, convex, 1 both."""
    v = (os.environ.get(VAR) or "0").strip()
    if v not in MODES:
        raise ValueError(f"${VAR}={v!r}: one of {', '.join(MODES)}")
    return MODES[v]


ADJ = "template <bool DBG>\n__device__ __noinline__ void adj_contacts(Adj& s, int lane, float* dbg_in) {\n"
POSES = "  for (int g = lane; g < NGEOMC; g += 32) {  // geom_poses (step.py)\n"
B3 = "    const unsigned b3 = __ballot_sync(0xffffffffu, dim >= 3);\n"
ZONE_END = "      zone = (unsigned)(zz >> (r0x & 31)) & ((1u << nr) - 1u);\n    }\n"
HDR = "  int hdr;  // the record's header: "
RECORD = "    const size_t r = (size_t)w * nsub + k;\n"
KERNEL = "__global__ void k_adjoint("
GATE = re.compile(r"\n    if \(use && (\(zone \|\| dbg[^\n{]*\))\) \{")  # adj_contacts' condition for adj_contact_one
SMEM = ("  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_adjoint, cudaFuncAttributeMaxDynamicSharedMemorySize, "
        "(int)smem);\n")

STATE = "struct Adj {\n"
GLOBALS = r"""// (forest_engine.adj_pool) per record wk = w nsub + k its geom poses: x (NGEOMC, 3), q (NGEOMC, 4); null: no pool
__device__ float* g_apool_pose;
"""

PREP = r"""// (forest_engine.adj_pool) the pool's kernels
static inline size_t apool_al(size_t x) { return (x + 255) & ~(size_t)255; }
@DEVICE@
// the pool's bytes for nw worlds and nsub substeps
static inline long long apool_bytes(int nw, int nsub) {
  const size_t wk = (size_t)nw * nsub;
  return (long long)(256 + apool_al(wk * NGEOMC * 7 * sizeof(float))@BYTES@);
}
// record wk of k_apool_prep: the state and the contacts' rows from the tape, the poses, the geom poses into the pool, and
// the parts' queues. all: also the contacts without a quadratic row (the backward may take any contact's VJP)
__device__ __noinline__ void apool_prep(Adj& s, const float* rec, int lane, int wk, bool all) {
  for (int i = lane; i < NQ; i += 32) s.q[i] = __ldcs(rec + OFF_QPOS + i);
  for (int i = lane; i < NV; i += 32) { s.v[i] = __ldcs(rec + OFF_QVEL + i); s.a[i] = __ldcs(rec + OFF_QACC + i); }
  if (lane < (NEFC + 31) / 32) s.zone[lane] = __float_as_uint(__ldcs(rec + OFF_ZONE + lane));
  for (int c = lane; c < MAXCON; c += 32) s.con[c] = __float_as_uint(__ldcs(rec + OFF_CON + c));
  if (lane == 0) s.hdr = (int)__float_as_uint(__ldcs(rec + OFF_HDR));
@NLIMW@  __syncwarp();
  adj_poses(s, lane);
  __syncwarp();
@POSES@  __syncwarp();
  float* P = g_apool_pose + (size_t)wk * NGEOMC * 7;
  for (int g = lane; g < NGEOMC; g += 32) {
    for (int k = 0; k < 3; k++) P[3 * g + k] = s.gx[g][k];
    for (int k = 0; k < 4; k++) P[3 * NGEOMC + 4 * g + k] = s.gq[g][k];
  }
  const int ncon = uniform_int(s.hdr & 255, 8);
  const int nlim = @NLIM@;
  const unsigned below = (1u << lane) - 1u;
  int ntri = 0, nquad = 0;
  (void)nquad;
  for (int c0 = 0; c0 < ncon; c0 += 32) {  // (adj_contacts' batches)
    const int c = c0 + lane;
    const bool on = c < ncon;
    const unsigned e = on ? s.con[c] : 0u;
    const int pair = e & 0xFFFFu, slot = e >> 16, dim = on ? PDIM(pair) : 0;
@ROWS@
    const bool take = use && (zone || all);
@QUEUE@  }
}
__global__ void __launch_bounds__(32) k_apool_prep(int nw, int nsub, const float* tape, const float* com, bool all) {
  extern __shared__ __align__(16) unsigned char dk_smem[];
  Adj& s = *reinterpret_cast<Adj*>(dk_smem);
  const int lane = threadIdx.x & 31, w = blockIdx.x / nsub;
  adj_init(s, lane);
@LOAD@  __syncwarp();
  apool_prep(s, tape + (size_t)blockIdx.x * REC_WORDS, lane, blockIdx.x, all);
}
__global__ void k_apool_set(@SET_P@float* pose) {
@SET@  g_apool_pose = pose;
}
// the launches ahead of k_adjoint's, on its stream; mem: apool_bytes(nw, nsub) bytes, 256-byte aligned
static inline void apool_launch(void* mem, int nw, int nsub, const float* tape, const float* com, bool all, cudaStream_t st) {
  const size_t wk = (size_t)nw * nsub;
  char* q = (char*)mem;
  float* pose = (float*)q;
  q += apool_al(wk * NGEOMC * 7 * sizeof(float));
@CARVE@  k_apool_set<<<1, 1, 0, st>>>(@SET_A@pose);
  k_apool_prep<<<nw * nsub, 32, sizeof(Adj), st>>>(nw, nsub, tape, com, all);
@JOBS@}
"""


def one(src, a, b, what="adj_pool"):
    if src.count(a) != 1:
        raise RuntimeError(f"{what}: anchor found {src.count(a)} times: {a[:80]!r}")
    return src.replace(a, b)


def between(src, a, b, start=0):
    """src's text from a (at or after start) through b."""
    i = src.index(a, start)
    return src[i:src.index(b, i + len(a)) + len(b)]


def gate(src):
    """adj_contacts' condition on a contact for calling adj_contact_one (the surrogates also take the contacts without a
    quadratic row, with cone_mu > 0): the convex part's jobs are these contacts'."""
    hits = GATE.findall(src)
    if len(hits) != 1:
        raise RuntimeError(f"adj_pool: adj_contacts' gate found {len(hits)} times")
    return hits[0]


def contact_grad(src):
    """The pool of an engine text in a contact_grad build (forest_engine.contact_vjp.engine's, applied after apply()):
    the convex part's jobs also for the contacts adj_contact_one takes for the contact output's cotangents, and none
    of its values in the pre-pass cg_pre (whose cs holds no such values)."""
    if f"#define {VAR} 1" not in src:
        return src
    from nablaengine.forest_engine import adj_pool_convex as C
    src = one(src, "blockIdx.x, all);", "blockIdx.x,\n             all && (CF_SUB || CF_NFOOT || blockIdx.x % nsub == nsub - 1)"
              ");  // (the substeps contact_vjp's cg_set gives cotangents)")
    if C.PRE_IF in src:
        n = src.count(C.MINE)
        if n != 2:
            raise RuntimeError(f"adj_pool: the convex part's gate found {n} times")
        src = src.replace(C.MINE, C.MINE.replace("(zone || dbg)", "(zone || dbg || s.cgt || s.cgw)"))
        src = one(src, C.PRE_IF, C.PRE_IF.replace("if (", "if (!CGPRE && "))
    return src


def apply(src, m):
    """src (adjoint.cuda_source's text after the edits of the rows, the parameters and the poses, before object_size's)
    with the pool for the pairs of m its parts have; unchanged without the switch or such a pair."""
    from nablaengine.forest_engine import adj_pool_box, adj_pool_convex
    on = [p for p in (adj_pool_box, adj_pool_convex) if p.PART in parts() and p.pairs(m)]
    if not on:
        return src
    mask = gate(src)
    for p in on:
        src = p.apply(src, m)
    src = src.replace("@GATE@", mask)
    # the pre pass, from adj_contacts' and k_adjoint's own text
    at = src.index(ADJ)
    poses = between(src, POSES, "\n  }\n", at)
    rows = between(src, B3, ZONE_END, at)
    k = src.index(KERNEL)
    load = between(src, hooks.END + "adj.init\n", "  load_fixtures(s, com, w, lane);\n", k)
    load = "".join(x for x in load.splitlines(True) if not x.lstrip().startswith("//@@"))
    nlim = src[src.index(", nlim = ", at) + len(", nlim = "):]
    nlim = nlim[:nlim.index(";")]
    wide = "s.nlimw" in nlim  # (nv128: the limit row count in a word of its own)
    frag = {f: "".join(getattr(p, f) for p in on) for f in ("DEVICE", "QUEUE", "SET", "CARVE", "JOBS")}
    text = PREP
    for a, b in (("@DEVICE@\n", frag["DEVICE"]), ("@QUEUE@", frag["QUEUE"]), ("@SET@", frag["SET"]),
                 ("@CARVE@", frag["CARVE"]), ("@JOBS@", frag["JOBS"]),
                 ("@BYTES@", "".join(f" + {p.BYTES}" for p in on)),
                 ("@SET_P@", "".join(f"{p.SET_P}, " for p in on)), ("@SET_A@", "".join(f"{p.SET_A}, " for p in on)),
                 ("@POSES@", poses.replace("// geom_poses (step.py)", "// (adj_contacts' geom poses)")),
                 ("@ROWS@\n", rows), ("@NLIM@", nlim), ("@LOAD@", load),
                 ("@NLIMW@", "  if (lane == 0) s.nlimw = (int)__float_as_uint(__ldcs(rec + OFF_RESERVED));  // (nv128)\n"
                  if wide else "")):
        text = one(text, a, b)
    src = one(src, STATE, GLOBALS + "".join(p.GLOBALS for p in on) + STATE)
    src = one(src, HDR, "  int apool_wk;  // (adj_pool) the record's index w nsub + k\n" + HDR)
    src = one(src, RECORD, RECORD + "    if (threadIdx.x == 0) s.apool_wk = (int)r;  // (adj_pool)\n")
    src = one(src, SMEM, SMEM + "  if (e == cudaSuccess) e = cudaFuncSetAttribute(k_apool_prep, "
              "cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sizeof(Adj));  // (adj_pool)\n")
    return f"#define {VAR} 1  // (forest_engine.adj_pool)\n" + one(src, KERNEL, text + KERNEL)


# ---- the FFI library ----------------------------------------------------------------------------------------------
LAUNCH = re.compile(r"  k_adjoint<<<nw, (?:32|64), g_adj_smem\[dev\], st>>>\(nw, nsub, ")  # (64: the latency mode)
# the backward's arguments with which it takes the VJP of contacts without a quadratic row
ALL = (("float cone_mu, float impulse_clip) {", "cone_mu > 0.f"), ("const float* gcon) {", "gcon != nullptr"))
LAUNCH_NEW = """  void* apool_mem = dk_apool_get ? dk_apool_get(dev, st, apool_bytes(nw, nsub)) : nullptr;  // (adj_pool)
  if (!apool_mem) return (int)cudaErrorMemoryAllocation;
  apool_launch(apool_mem, nw, nsub, tape, com, @ALL@, st);
"""
DECL = """extern "C" __attribute__((weak)) void* dk_apool_get(int dev, cudaStream_t st, long long bytes);  // (adj_pool: FFI)
extern "C" long long @PFX@_apool_bytes(int nw, int nsub) { return apool_bytes(nw, nsub); }
"""
FFI = r"""
#include <mutex>
// (forest_engine.adj_pool) the pool's memory per device
static std::mutex g_apool_mu;
static void* g_apool_mem[16];
static long long g_apool_have[16];
static int apool_grow(int dev, long long bytes) {  // (g_apool_mu held)
  if (dev < 0 || dev >= 16) return (int)cudaErrorInvalidDevice;
  if (g_apool_have[dev] >= bytes) return 0;
  int old = -1;
  cudaGetDevice(&old);
  cudaError_t e = cudaSetDevice(dev);
  void* p = nullptr;
  if (e == cudaSuccess) e = cudaMalloc(&p, (size_t)bytes);
  cudaSetDevice(old);
  if (e != cudaSuccess) return (int)e;
  g_apool_mem[dev] = p;
  g_apool_have[dev] = bytes;
  return 0;
}
extern "C" int dk_apool_reserve(int dev, long long bytes) {
  std::lock_guard<std::mutex> lock(g_apool_mu);
  return apool_grow(dev, bytes);
}
// at least `bytes` of the pool for a call on stream st, or null
extern "C" void* dk_apool_get(int dev, cudaStream_t st, long long bytes) {
  std::lock_guard<std::mutex> lock(g_apool_mu);
  if (dev < 0 || dev >= 16) return nullptr;
  cudaStreamCaptureStatus c = cudaStreamCaptureStatusNone;
  if (g_apool_have[dev] < bytes
      && (cudaStreamIsCapturing(st, &c) != cudaSuccess || c != cudaStreamCaptureStatusNone || apool_grow(dev, bytes)))
    return nullptr;
  return g_apool_mem[dev];
}
"""


def library(units, ffi_unit):
    """The library's units (in place): the pool's launch in the variant units that have it, its memory in ffi_unit."""
    on = [u for u in units if units[u].startswith(f"#define {VAR} 1") or f"\n#define {VAR} 1" in units[u]]
    for u in on:
        if "dk_apool_get" in units[u]:  # (torch_ffi: library_sources' units)
            continue
        hits = LAUNCH.findall(units[u])
        if not hits:
            continue
        every = " || ".join(b for a, b in ALL if a in units[u]) or "false"
        t = one(units[u], hits[0], LAUNCH_NEW.replace("@ALL@", every) + hits[0])
        k = t.index('extern "C" int ')
        pfx = t[k:].split("(", 1)[0].split()[-1].rsplit("_", 1)[0]  # (<pfx>_upload)
        units[u] = t[:k] + DECL.replace("@PFX@", pfx) + t[k:]
    if on:
        units[ffi_unit] += FFI
