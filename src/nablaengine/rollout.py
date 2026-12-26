"""Forward-only rollouts of H control steps in one call (jax_ffi.init(rollout=True), jax_ffi.rollout,
torch_ffi.rollout): the library edits of a rollout build."""
import os
import re

HEADER = "__global__ void k_substep("

KERNEL = r"""
// (nablaengine.rollout) k_substep's body as a device function, then k_rollout: nh control steps of a world in one
// block, step h reading step h - 1's outputs (the same lanes wrote them), the warm starts between steps in wbuf
static __device__ __forceinline__ void k_substep_body(@PARAMS@) {
@BODY@
}
__global__ void k_rollout(int nw, int nh, const float* qpos, const float* qvel, const float* warm, const float* ctrl,
                          const float* fric, const float* com, int iterations, int nsub, float* oqpos, float* oqvel,
                          float* owarm, float* wbuf, int* info, float* ocon) {
  const size_t q0 = (size_t)nw * NQ, v0 = (size_t)nw * NV;
  for (int h = 0; h < nh; h++) {
    k_substep_body(nw, h ? oqpos + (h - 1) * q0 : qpos, h ? oqvel + (h - 1) * v0 : qvel,
                   h ? wbuf + ((h - 1) & 1) * v0 : warm, ctrl + (size_t)h * nw * NU, fric, com, iterations, nsub,
                   oqpos + h * q0, oqvel + h * v0, h == nh - 1 ? owarm : wbuf + (h & 1) * v0, info + (size_t)h * nw * 4,
                   ocon, nullptr);
    __syncwarp();
  }
}
"""

SHIM = r"""
// (nablaengine.rollout) work memory: the warm starts between steps (2 nw nv), one contact table (not returned), then
// the split forward's work memory
static inline size_t rollout_al16(size_t n) { return (n + 15) / 16 * 16; }
extern "C" long long @PFX@_rollout_work_bytes(int nw) {
  return (long long)(rollout_al16((size_t)2 * nw * NV * sizeof(float))
                     + rollout_al16((size_t)nw * MAXCON * CON_WORDS * sizeof(float))
                     + (DK_SPLIT ? dk_work_bytes(nw) : 0));
}
extern "C" int @PFX@_rollout(cudaStream_t st, int nw, int nh, const float* qpos, const float* qvel, const float* warm,
                           const float* ctrl, const float* fric, const float* com, int iterations, int nsub,
                           float* oqpos, float* oqvel, float* owarm, int* info, void* work) {
  char* p = reinterpret_cast<char*>(work);
  float* wbuf = reinterpret_cast<float*>(p);
  p += rollout_al16((size_t)2 * nw * NV * sizeof(float));
  float* ocon = reinterpret_cast<float*>(p);
  p += rollout_al16((size_t)nw * MAXCON * CON_WORDS * sizeof(float));
  const size_t q0 = (size_t)nw * NQ, v0 = (size_t)nw * NV;
#if DK_SPLIT
  for (int h = 0; h < nh; h++) {
    cudaError_t e = dk_forward_split(st, nw, h ? oqpos + (h - 1) * q0 : qpos, h ? oqvel + (h - 1) * v0 : qvel,
                                     h ? wbuf + ((h - 1) & 1) * v0 : warm, ctrl + (size_t)h * nw * NU, fric, com,
                                     iterations, nsub, oqpos + h * q0, oqvel + h * v0,
                                     h == nh - 1 ? owarm : wbuf + (h & 1) * v0, info + (size_t)h * nw * 4, ocon,
                                     nullptr, p);
    if (e != cudaSuccess) return (int)e;
  }
  return 0;
#else
  (void)q0; (void)v0;
  k_rollout<<<nw, 32, sizeof(Sim), st>>>(nw, nh, qpos, qvel, warm, ctrl, fric, com, iterations, nsub, oqpos, oqvel,
                                         owarm, wbuf, info, ocon);
  return (int)cudaGetLastError();
#endif
}
"""

SEQ_VAR = "DK_ROLLOUT_SEQ"


def seq_mode():
    """$DK_ROLLOUT_SEQ: "1" makes a rollout build's (init(rollout=True)) split-forward rollout entry one launch of
    k_rollout_seq (module docstring), "0" or unset the H x substeps launches of dk_forward_split. Without
    init(rollout=True) the text is unchanged. Part of the forward unit's text, so it keys the library cache."""
    v = (os.environ.get(SEQ_VAR) or "0").strip()
    if v not in ("0", "1"):
        raise ValueError(f"${SEQ_VAR}={v!r}: 0 or 1")
    return v == "1"


SEQ_KERNEL = r"""
// (nablaengine.rollout seq) nh control steps of nsub substeps of a world in one block: per substep the split forward's
// pre half (all PRE_THREADS threads), then its post half (warp 0) on the world's Hand record, as k_pre / k_post would
@PRE@
// (the tape pointer as a run-time argument (null) as in k_pre / k_post: the same code paths for the compiler)
#if DK_PRE2W
#define SEQ_BOUNDS __launch_bounds__(64)
#elif SPLIT_PRE_MINB > 0
#define SEQ_BOUNDS __launch_bounds__(32, SPLIT_PRE_MINB)
#else
#define SEQ_BOUNDS
#endif
__global__ void SEQ_BOUNDS k_rollout_seq(int nw, int nh, const float* qpos, const float* qvel,
    const float* warm, const float* ctrl, const float* fric, const float* com, int iterations, int nsub,
    float* oqpos, float* oqvel, float* owarm, float* wbuf, int* info, float* ocon, Hand* work, float* tape) {
  extern __shared__ __align__(16) unsigned char dk_smem[];
  const int lane = threadIdx.x & 31, w = blockIdx.x;
  if (w >= nw) return;
  const size_t q0 = (size_t)nw * NQ, v0 = (size_t)nw * NV;
  for (int h = 0; h < nh; h++) {
    const float *qi = h ? oqpos + (h - 1) * q0 : qpos, *vi = h ? oqvel + (h - 1) * v0 : qvel;
    const float* wi = h ? wbuf + ((h - 1) & 1) * v0 : warm;
    float *qo = oqpos + h * q0, *vo = oqvel + h * v0, *wo = h == nh - 1 ? owarm : wbuf + (h & 1) * v0;
    const float* u = ctrl + (size_t)h * nw * NU;
    for (int k = 0; k < nsub; k++) {
      pre_world_seq(*reinterpret_cast<SimP*>(dk_smem), work[w], w, lane, k ? qo : qi, k ? vo : vi, u, fric, com, k,
                    nsub, ocon, tape);
      __syncthreads();
      if (threadIdx.x < 32)
        post_world_seq(dk_smem, work[w], w, lane, qi, vi, k ? wo : wi, iterations, k, nsub, qo, vo, wo,
                   info + (size_t)h * nw * 4, tape, ocon);
      __syncthreads();
    }
  }
}
"""
SEQ_SHIM_AT = "#if DK_SPLIT\n  for (int h = 0; h < nh; h++) {"
SEQ_LAUNCH = r"""#if DK_SPLIT
  {  // (nablaengine.rollout seq) the whole rollout in one launch of k_rollout_seq when every world's block is resident
     // at once (one wave) and the worlds are at most $DK_ROLLOUT_SEQ_PER_SM per SM; more worlds: the per-step launches
     // below (a second wave would serialize whole rollouts; a full wave of k_rollout_seq loses to them in throughput)
    const size_t smem = sizeof(SimP) > sizeof(SimN) ? sizeof(SimP) : sizeof(SimN);
    static int seq_dev = -1, seq_resident = 0;  // (per device: the > 48 KB opt-in and the resident block count)
    int dev = 0;
    cudaGetDevice(&dev);
    if (seq_dev != dev) {
      if (smem > 48 * 1024) {
        cudaError_t e = cudaFuncSetAttribute(k_rollout_seq, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
        if (e != cudaSuccess) return (int)e;
      }
      int per_sm = 0, nsm = 0;
      cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_rollout_seq, PRE_THREADS, smem);
      cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
      seq_resident = per_sm * nsm;
      if (@PERSM@ > 0 && @PERSM@ * nsm < seq_resident) seq_resident = @PERSM@ * nsm;  // ($DK_ROLLOUT_SEQ_PER_SM)
      seq_dev = dev;
    }
    if (nw <= seq_resident) {
      k_rollout_seq<<<nw, PRE_THREADS, smem, st>>>(nw, nh, qpos, qvel, warm, ctrl, fric, com, iterations, nsub, oqpos,
                                                   oqvel, owarm, wbuf, info, ocon, reinterpret_cast<Hand*>(p),
                                                   nullptr);
      return (int)cudaGetLastError();
    }
  }
"""
SEQ_RESIDENT = r"""
extern "C" int @PFX@_rollout_seq_resident() {  // worlds k_rollout_seq runs in one launch on the current device
  const size_t smem = sizeof(SimP) > sizeof(SimN) ? sizeof(SimP) : sizeof(SimN);
  int dev = 0, per_sm = 0, nsm = 0;
  cudaGetDevice(&dev);
  if (smem > 48 * 1024)
    cudaFuncSetAttribute(k_rollout_seq, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_rollout_seq, PRE_THREADS, smem);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  return per_sm * nsm;
}
extern "C" int @PFX@_rollout_seq_sms() {  // the current device's SM count ($DK_ROLLOUT_SEQ_PER_SM's unit)
  int dev = 0, nsm = 0;
  cudaGetDevice(&dev);
  cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev);
  return nsm;
}
"""
PRE_HEAD = "// the pre half of substep k for world w\n__device__ __forceinline__ void pre_world("
POST_HEAD = "__device__ __forceinline__ void post_world("
SPLIT_HEAD = "static inline cudaError_t dk_forward_split("


SEQ_INLINE_VAR = "DK_ROLLOUT_SEQ_INLINE"
SEQ_INLINE_DEFAULT = "post"
SEQ_MINB_VAR = "DK_ROLLOUT_SEQ_MINB"
SEQ_MINB_DEFAULT = "0"
SEQ_PER_SM_VAR = "DK_ROLLOUT_SEQ_PER_SM"


def seq_per_sm():
    """$DK_ROLLOUT_SEQ_PER_SM: a $DK_ROLLOUT_SEQ=1 rollout runs as one launch only up to this many worlds per SM (and
    one wave); unset: 2, 1 with $DK_FOREST_LATENCY=1; 0: up to one wave."""
    v = (os.environ.get(SEQ_PER_SM_VAR) or "").strip()
    if not v:
        from nablaengine import jax_ffi
        return 1 if jax_ffi.latency_mode() else 2
    if not v.isdigit():
        raise ValueError(f"${SEQ_PER_SM_VAR}={v!r}: worlds per SM (0: up to one wave)")
    return int(v)


SEQ_WARPS_VAR = "DK_ROLLOUT_SEQ_WARPS"
SP_HEAD = "template <int PHASE = 0, class S>\n__device__ void substep_pre("
SP_SIG = "__device__ void substep_pre(S& s, const float* ctrl, int lane, float* rec) {"
SP_LOOP = "    for (int i = lane; i < ncand; i += 32) collide_pair(s, s.cand[i]);\n"
SP_LOOP_MW = ("    if (lane == 0) { mb.ncand = ncand; mb.n = 0; }  // (seq warps) the candidates for warps 1 .. n - 1\n"
              "    __syncwarp();\n"
              "    mw_help(s, mb, 1, lane);\n"
              "    for (int i = lane; i < ncand; i += 32) collide_pair_mw(s, s.cand[i], mb, mb.idx[i]);\n")
SP_W1 = "  if (!TWO || warp == 1) {\n  // collision\n"
SP_W1_MW = "  if (TWO && warp >= 2) mw_help(s, mb, warp, lane);  // (seq warps) the box pairs' narrow phase\n" + SP_W1
CP_HEAD = "template <class S>\n__device__ DK_INL_COLLIDE void collide_pair(S& s, int pair) {"
CP_BOX = "    box_pair(g1, t1, p1, q1, g2, p2, q2, o);\n"
CP_BOX_MW = "    box_pair_mw(g1, t1, p1, q1, g2, p2, q2, o, mb.sink, pre);  // (seq warps) precomputed, or box_pair\n"
PRE_SIG_END = "float* ocon, float* tape) {\n"
PRE_CALL = "  substep_pre(s, ctrl + (size_t)w * NU, lane, tape ? tape + ((size_t)w * nsub + k) * REC_WORDS : nullptr);\n"
PRE_CALL_MW = ("  substep_pre_mw(s, ctrl + (size_t)w * NU, lane, tape ? tape + ((size_t)w * nsub + k) * REC_WORDS : "
               "nullptr, mb);\n")
MW_HEAD = r"""
// (nablaengine.rollout seq warps) the narrow phase of the candidate box pairs on warps 1 .. SEQ_WARPS - 1
#if !DK_PRE2W
#error "DK_ROLLOUT_SEQ_WARPS > 1: with DK_FOREST_LATENCY=1"
#endif
#ifndef MW_CAP
#define MW_CAP 32  // contact sinks (pairs past the OBB test) per substep; more: computed in collide_pair as before
#endif
#define MW_NONE 255  // not precomputed
#define MW_SEP 254   // separated (OBB test): no contacts
static_assert(MW_CAP < MW_SEP, "sink indices in a byte");
struct MwBuf {
  CSink sink[MW_CAP];
  int ncand, n;
  unsigned short list[MW_CAP];  // the candidates (indices into s.cand) past the OBB test, sink j for list[j]
  unsigned char idx[NPAIR];     // per candidate: its sink, MW_SEP or MW_NONE
};
#define SEQ_MW_OFF (((sizeof(SimP) > sizeof(SimN) ? sizeof(SimP) : sizeof(SimN)) + 15) / 16 * 16)
#define SEQ_SMEM (SEQ_MW_OFF + sizeof(MwBuf))
// collide_pair_mw's box branch: the same call as box_pair's (one __noinline__ call in the same place of the same
// control flow, so the contacts are added in the same order): the precomputed sink when there is one
#if HAS_BOX
__device__ __noinline__ void box_pair_mw(int g1, int t1, const float* p1, const float* q1, int g2, const float* p2,
                                         const float* q2, CSink& o, const CSink* sk, int pre) {
  if (pre < MW_CAP) { o = sk[pre]; return; }
  box_pair(g1, t1, p1, q1, g2, p2, q2, o);
}
#endif
#define MW_BAR() asm volatile("bar.sync 2, %0;" ::"r"(32 * (SEQ_WARPS - 1)) : "memory")
// warps 1 .. SEQ_WARPS - 1 (H of them): the OBB tests of the candidate box pairs one per lane, then the narrow phase
// (box_pair) of those past it one per warp (pair j on warp 1 + j % H, lane j / H), so that pairs on different code
// paths of the CCD do not wait for each other as lanes of one warp would
template <class S>
__device__ __forceinline__ void mw_help(S& s, MwBuf& mb, int warp, int lane) {
  constexpr int H = SEQ_WARPS - 1;
  MW_BAR();  // warp 1's candidates
  const int nc = mb.ncand;
  for (int i = (warp - 1) * 32 + lane; i < nc; i += 32 * H) {
    int r = MW_NONE;
#if HAS_BOX  // (a model without box pairs: nothing to precompute, the loop as before)
    const int pair = s.cand[i], g1 = PG1(pair), g2 = PG2(pair), t1 = c_gtype[g1], t2 = c_gtype[g2];
    if ((t1 == 2 || t1 == 3) && t2 == 3 && !DEFER_BOX) {  // collide_pair's capsule-box and box-box branch
      float p1[3], q1[4], p2[3], q2[4];
      for (int k = 0; k < 3; k++) { p1[k] = s.gx[g1][k]; p2[k] = s.gx[g2][k]; }
      for (int k = 0; k < 4; k++) { q1[k] = s.gq[g1][k]; q2[k] = s.gq[g2][k]; }
      if (obb_separated(g1, p1, q1, g2, p2, q2)) r = MW_SEP;
      else {
        const int at = atomicAdd(&mb.n, 1);
        if (at < MW_CAP) { mb.list[at] = (unsigned short)i; r = at; }
      }
    }
#endif
    mb.idx[i] = (unsigned char)r;
  }
  MW_BAR();
#if HAS_BOX
  const int n = min(mb.n, MW_CAP);
  for (int j = (warp - 1) + H * lane; j < n; j += 32 * H) {
    const int pair = s.cand[mb.list[j]], g1 = PG1(pair), g2 = PG2(pair), t1 = c_gtype[g1];
    float p1[3], q1[4], p2[3], q2[4];
    for (int k = 0; k < 3; k++) { p1[k] = s.gx[g1][k]; p2[k] = s.gx[g2][k]; }
    for (int k = 0; k < 4; k++) { q1[k] = s.gq[g1][k]; q2[k] = s.gq[g2][k]; }
    box_pair(g1, t1, p1, q1, g2, p2, q2, mb.sink[j]);
  }
#endif
  MW_BAR();  // the sinks for warp 1's loop
}
"""
SEQ_MW_EDITS = (
    ("#if DK_PRE2W\n#define SEQ_BOUNDS __launch_bounds__(64)", "#if DK_PRE2W\n#define SEQ_BOUNDS __launch_bounds__(32 * SEQ_WARPS)"),
    ("                    nsub, ocon, tape);",
     "                    nsub, ocon, tape, *reinterpret_cast<MwBuf*>(dk_smem + SEQ_MW_OFF));"),
)
SEQ_SMEM_EXPR = "const size_t smem = sizeof(SimP) > sizeof(SimN) ? sizeof(SimP) : sizeof(SimN);"
SEQ_THREADS_EXPR = (("k_rollout_seq, PRE_THREADS, smem", "k_rollout_seq, 32 * SEQ_WARPS, smem"),
                    ("k_rollout_seq<<<nw, PRE_THREADS, smem, st>>>", "k_rollout_seq<<<nw, 32 * SEQ_WARPS, smem, st>>>"))


def _function(text, head, name, inline=False):
    i = text.index(head)
    j = text.index("\n}\n", i) + 3
    assert text.count(head) == 1
    old = head.split("void ")[1]
    attr = "__forceinline__" if inline else "__noinline__"
    return text[i:j].replace("__device__ __forceinline__ void " + old, f"__device__ {attr} void " + name + "(")


def seq_inline():
    """The halves k_rollout_seq inlines ($DK_ROLLOUT_SEQ_INLINE: "post" (unset), "pre", "none" or "pre,post")."""
    v = (os.environ.get(SEQ_INLINE_VAR) or SEQ_INLINE_DEFAULT).strip()
    inl = {x.strip() for x in v.split(",") if x.strip()} - {"none"}
    if v != "none" and not (inl and inl <= {"pre", "post"}):
        raise ValueError(f"${SEQ_INLINE_VAR}={v!r}: post (default), pre, none or pre,post")
    return inl


def seq_warps():
    """$DK_ROLLOUT_SEQ_WARPS: warps per world of k_rollout_seq's collision (1, unset: the kernel as before; 2-8 with
    $DK_FOREST_LATENCY=1: the box pairs' narrow phase spread over warps 1 .. n - 1, module docstring)."""
    v = (os.environ.get(SEQ_WARPS_VAR) or "1").strip()
    if v not in [str(i) for i in range(1, 9)]:
        raise ValueError(f"${SEQ_WARPS_VAR}={v!r}: 1 .. 8 warps per world")
    return int(v)


def _block(text, head):
    assert text.count(head) == 1, head
    i = text.index(head)
    return text[i:text.index("\n}\n", i) + 3]


def _mw_functions(text):
    sp = _block(text, SP_HEAD)
    assert sp.count(SP_SIG) == 1 and sp.count(SP_LOOP) == 1 and sp.count(SP_W1) == 1
    sp = sp.replace(SP_SIG, SP_SIG.replace("substep_pre(", "substep_pre_mw(").replace(") {", ", MwBuf& mb) {"))
    sp = sp.replace(SP_LOOP, SP_LOOP_MW).replace(SP_W1, SP_W1_MW)
    cp = _block(text, CP_HEAD)
    assert cp.count(CP_BOX) == 1
    cp = cp.replace(CP_HEAD, CP_HEAD.replace("collide_pair(S& s, int pair)", "collide_pair_mw(S& s, int pair, "
                                                                              "MwBuf& mb, int pre)"))
    cp = cp.replace(CP_BOX, CP_BOX_MW)
    return MW_HEAD + cp + sp


def _seq_kernel(text):
    inl = seq_inline()
    nw = seq_warps()
    pre = _function(text, PRE_HEAD, "pre_world_seq", "pre" in inl).replace("#if CV_DEFER\n", "#if 0  // (seq)\n")
    post = _function(text, POST_HEAD, "post_world_seq", "post" in inl)
    assert text.count(SPLIT_HEAD) == 1
    k = text.index("\n}\n", text.index(SPLIT_HEAD)) + 3
    if nw > 1:
        from nablaengine import jax_ffi
        if not jax_ffi.latency_mode():
            raise ValueError(f"${SEQ_WARPS_VAR} > 1: with $DK_FOREST_LATENCY=1 (the two-warp pre half and its "
                             "shared-memory layout); set it, or unset the warps")
        assert pre.count(PRE_SIG_END) == 1 and pre.count(PRE_CALL) == 1
        pre = pre.replace(PRE_SIG_END, PRE_SIG_END[:-4] + ", MwBuf& mb) {\n").replace(PRE_CALL, PRE_CALL_MW)
        pre = f"#define SEQ_WARPS {nw}\n" + _mw_functions(text) + pre
    text = SEQ_KERNEL.replace("@PRE@", pre + post)
    if nw > 1:
        for a, b in SEQ_MW_EDITS:
            assert text.count(a) == 1, a
            text = text.replace(a, b)
    minb = (os.environ.get(SEQ_MINB_VAR) or SEQ_MINB_DEFAULT).strip()
    if not minb.isdigit():
        raise ValueError(f"${SEQ_MINB_VAR}={minb!r}: a number of blocks per SM (0: no minimum)")
    bounds = "__launch_bounds__(32, SPLIT_PRE_MINB)"
    assert text.count(bounds) == 1
    text = text.replace(bounds, f"__launch_bounds__(32, {int(minb)})" if int(minb) else "__launch_bounds__(32)")
    return k, text


FFI = r"""
// (nablaengine.rollout) jax_ffi.rollout: nh = ctrl's leading dimension control steps of B worlds in one call
extern "C" int @FP@_rollout(cudaStream_t, int, int, const float*, const float*, const float*, const float*,
                            const float*, const float*, int, int, float*, float*, float*, int*, void*);
extern "C" long long @FP@_rollout_work_bytes(int);
static ffi::Error rollout_impl(cudaStream_t st, ffi::ScratchAllocator scratch, BufF qpos, BufF qvel, BufF warm,
                               BufF ctrl, BufF fric, BufF com, int32_t iterations, int32_t substeps, RetF qo, RetF vo,
                               RetF wo, ffi::Result<ffi::Buffer<ffi::S32>> info) {
  auto d = qpos.dimensions();
  if (d.size() != 2 || d[1] != NQ) return bad("rollout: qpos must be (B, nq) float32");
  const int64_t B = d[0];
  auto dc = ctrl.dimensions();
  if (dc.size() != 3 || dc[1] != B || dc[2] != NU) return bad("rollout: ctrl must be (H, B, nu) float32");
  const int64_t H = dc[0];
  if (!dims_are(qvel, {B, NV}) || !dims_are(warm, {B, NV}) || !dims_are(fric, {B}) || !dims_are(com, {B, @COMW@}))
    return bad("rollout: shapes: qpos (B, nq), qvel (B, nv), warm (B, nv), friction (B,), com (B, com_words)");
  if (substeps < 1 || iterations < 0) return bad("rollout: substeps >= 1 and iterations >= 0");
  if (!dims_are(*qo, {H, B, NQ}) || !dims_are(*vo, {H, B, NV}) || !dims_are(*wo, {B, NV})
      || !dims_are(*info, {H, B, 4}))
    return bad("rollout: outputs: qpos (H, B, nq), qvel (H, B, nv), warm' (B, nv) float32, info (H, B, 4) int32");
  if (B > INT_MAX || H > INT_MAX || H * B > INT_MAX) return bad("rollout: B or H too large");
  if (B == 0 || H == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  std::optional<void*> a = scratch.Allocate((size_t)@FP@_rollout_work_bytes((int)B), 16);
  if (!a) return ffi::Error::Internal("nablaengine.jax_ffi: no scratch memory for the rollout's work buffer");
  int rc = @FP@_rollout(st, (int)B, (int)H, qpos.typed_data(), qvel.typed_data(), warm.typed_data(), ctrl.typed_data(),
                        fric.typed_data(), com.typed_data(), iterations, substeps, qo->typed_data(), vo->typed_data(),
                        wo->typed_data(), info->typed_data(), *a);
  if (rc) return cuda_error((cudaError_t)rc, "rollout launch");
  k_diag_fwd<<<diag_grid(H * B), 256, 0, st>>>((int)(H * B), substeps, iterations, info->typed_data(), nullptr,
                                                qo->typed_data(), vo->typed_data());
  ffi::Error rd = cuda_error(cudaGetLastError(), "k_diag_fwd launch");
  if (rd.failure()) return rd;
  k_last_fwd<<<1, 1024, 0, st>>>((int)B, info->typed_data() + (size_t)(H - 1) * B * 4, last_slot(B));
  return cuda_error(cudaGetLastError(), "k_last_fwd launch");
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkRollout, rollout_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Ctx<ffi::ScratchAllocator>()
                                  .Arg<BufF>().Arg<BufF>().Arg<BufF>().Arg<BufF>().Arg<BufF>().Arg<BufF>()
                                  .Attr<int32_t>("iterations").Attr<int32_t>("substeps")
                                  .Ret<BufF>().Ret<BufF>().Ret<BufF>().Ret<ffi::Buffer<ffi::S32>>());
"""


def _kernel(text):
    i = text.index(HEADER)
    j = text.index("\n}\n", i)
    k = text.index(") {\n", i)
    params = text[i + len(HEADER):k]
    body = text[k + 4:j]
    assert text.count(HEADER) == 1 and "__syncthreads" not in body
    return j + 3, KERNEL.replace("@PARAMS@", params).replace("@BODY@", body)


FUSED_ATTR = re.compile(r"  if \(cudaFuncSetAttribute\(k_substep, (.*?)\n  \}\n", re.S)


def edit_units(units, fp, fused, com_words, seq=False):
    """The rollout entries in a build's units (in place); fp: the forward unit's prefix; seq: k_rollout_seq for the
    split forward ($DK_ROLLOUT_SEQ=1; not with fused)."""
    u = units[f"{fp}.cu"]
    if seq:
        if fused:
            raise ValueError(f"${SEQ_VAR}=1: the split forward's; with $DK_FOREST_FUSED=1 the rollout is already one "
                             "launch (k_rollout); unset one of them")
        at, kern = _seq_kernel(u)
        u = u[:at] + kern + u[at:]
    if fused:
        at, kern = _kernel(u)
        u = u[:at] + kern + u[at:]
        m = FUSED_ATTR.search(u)
        assert m is not None and FUSED_ATTR.search(u, m.end()) is None
        u = u[:m.end()] + m.group(0).replace("k_substep", "k_rollout") + u[m.end():]
    shim = SHIM.replace("@PFX@", fp)
    if seq:
        assert shim.count(SEQ_SHIM_AT) == 1
        shim = shim.replace(SEQ_SHIM_AT, SEQ_LAUNCH.replace("@PERSM@", str(seq_per_sm()))
                            + SEQ_SHIM_AT[len("#if DK_SPLIT\n"):])
    if seq:
        shim += SEQ_RESIDENT.replace("@PFX@", fp)
        if seq_warps() > 1:
            assert shim.count(SEQ_SMEM_EXPR) == 2
            shim = shim.replace(SEQ_SMEM_EXPR, "const size_t smem = SEQ_SMEM;")
            for a, b in SEQ_THREADS_EXPR:
                assert shim.count(a) >= 1, a
                shim = shim.replace(a, b)
    units[f"{fp}.cu"] = u + shim
    if "dk_ffi.cu" in units:
        units["dk_ffi.cu"] += FFI.replace("@FP@", fp).replace("@COMW@", str(int(com_words)))
