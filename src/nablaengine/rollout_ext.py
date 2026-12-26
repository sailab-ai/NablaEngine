"""Rollout extensions: application kernels built into a rollout library without living in this package."""
from typing import NamedTuple

API = 1

_METHODS = ("key", "device_source", "host_source", "ffi_source", "handlers")


class ExtContext(NamedTuple):
    prefix: str
    seq: bool
    model: object
    com_words: int
    api: int = API


def as_extension(rollout):
    """rollout when it is an extension (has every method of the protocol), else None (True / False / None)."""
    if rollout is None or isinstance(rollout, bool):
        return None
    missing = [k for k in _METHODS if not callable(getattr(rollout, k, None))]
    if missing:
        raise TypeError(f"nablaengine.rollout_ext: init(rollout=...) is neither a bool nor an extension (missing {missing})")
    return rollout


def key_of(rollout):
    ext = as_extension(rollout)
    return None if ext is None else str(ext.key())


SEQ_END = "__global__ void SEQ_BOUNDS k_rollout_seq("
SPLIT_HEAD = "static inline cudaError_t dk_forward_split("

DEVICE_API = r"""
// ---- rollout extension API (nablaengine.rollout_ext, DK_EXT_API) ----
#define DK_EXT_THREADS PRE_THREADS
#if DK_EXT_SEQ
#define DK_EXT_BOUNDS SEQ_BOUNDS
static __device__ __forceinline__ void dk_ext_seq_step(Hand* work, int w, int lane, const float* qi, const float* vi,
    const float* wi, const float* u, const float* fric, const float* com, int iterations, int nsub, float* qo,
    float* vo, float* wo, int* info_h, float* ocon) {
  extern __shared__ __align__(16) unsigned char dk_smem[];
  for (int k = 0; k < nsub; k++) {
    pre_world_seq(*reinterpret_cast<SimP*>(dk_smem), work[w], w, lane, k ? qo : qi, k ? vo : vi, u, fric, com, k,
                  nsub, ocon, nullptr);
    __syncthreads();
    if (threadIdx.x < 32)
      post_world_seq(dk_smem, work[w], w, lane, qi, vi, k ? wo : wi, iterations, k, nsub, qo, vo, wo, info_h, nullptr,
                     ocon);
    __syncthreads();
  }
}
#endif
// ---- end of the rollout extension API ----
"""

HOST_API = r"""
// ---- rollout extension API, host part (nablaengine.rollout_ext) ----
static inline size_t dk_ext_al16(size_t n) { return rollout_al16(n); }
static inline size_t dk_ext_rollout_work_bytes(int nw) { return (size_t)@PFX@_rollout_work_bytes(nw); }
struct DkExtRollout { float* wbuf; float* ocon; Hand* hand; };
static inline DkExtRollout dk_ext_rollout_parts(void* work, int nw) {
  DkExtRollout r;
  char* p = reinterpret_cast<char*>(work);
  r.wbuf = reinterpret_cast<float*>(p);
  p += rollout_al16((size_t)2 * nw * NV * sizeof(float));
  r.ocon = reinterpret_cast<float*>(p);
  p += rollout_al16((size_t)nw * MAXCON * CON_WORDS * sizeof(float));
  r.hand = reinterpret_cast<Hand*>(p);
  return r;
}
static inline size_t dk_ext_smem() { return sizeof(SimP) > sizeof(SimN) ? sizeof(SimP) : sizeof(SimN); }
static inline int dk_ext_resident(const void* k) {
  const size_t smem = dk_ext_smem();
  int dev = 0, per_sm = 0, nsm = 0;
  cudaGetDevice(&dev);
  if (smem > 48 * 1024) cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k, DK_EXT_THREADS, smem);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  return per_sm * nsm;
}
// ---- end ----
"""

FFI_API = r"""
// ---- rollout extension API, FFI part (nablaengine.rollout_ext) ----
#ifndef DK_EXT_API
#define DK_EXT_API @API@
#endif
static ffi::Error dk_ext_finish_forward(cudaStream_t st, int64_t B, int64_t H, int substeps, int iterations,
                                        int32_t* info) {
  k_diag_fwd<<<diag_grid(H * B), 256, 0, st>>>((int)(H * B), substeps, iterations, info, nullptr, nullptr, nullptr);
  ffi::Error rd = cuda_error(cudaGetLastError(), "k_diag_fwd launch");
  if (rd.failure()) return rd;
  k_last_fwd<<<1, 1024, 0, st>>>((int)B, info + (size_t)(H - 1) * B * 4, last_slot(B));
  return cuda_error(cudaGetLastError(), "k_last_fwd launch");
}
// ---- end ----
"""


def edit_units(units, fp, ext, m, com_words, seq):
    """Insert the API and the extension's source into a rollout build's units (in place; after
    nablaengine.rollout.edit_units)."""
    ctx = ExtContext(prefix=fp, seq=bool(seq), model=m, com_words=int(com_words))
    u = units[f"{fp}.cu"]
    head = SEQ_END if seq else SPLIT_HEAD
    assert u.count(head) == 1, f"nablaengine.rollout_ext: the forward unit has {u.count(head)} rollout anchors"
    at = u.index("\n}\n", u.index(head)) + 3
    dev = f"#define DK_EXT_API {API}\n#define DK_EXT_SEQ {1 if seq else 0}\n" + DEVICE_API + ext.device_source(ctx)
    u = u[:at] + dev + u[at:]
    if "#include <string.h>" not in u:
        u = "#include <string.h>\n" + u
    units[f"{fp}.cu"] = u + HOST_API.replace("@PFX@", fp) + ext.host_source(ctx)
    if "dk_ffi.cu" in units:
        units["dk_ffi.cu"] += FFI_API.replace("@API@", str(API)) + ext.ffi_source(ctx)
