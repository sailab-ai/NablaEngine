"""The rollout-extension hook (nablaengine.rollout_ext) with a minimal reference extension: per step, the sum of qvel^2.

The extension `QvelSq` builds one FFI entry, `ext_qv2`: H control steps of B worlds, returning the states, the warm
start, the info rows and cost (H, B) = sum_i qvel_i^2 of each step's final state (summed in index order, float32,
explicit rounding). With $DK_ROLLOUT_SEQ=1 and B within one wave it is one launch of its own kernel around
dk_ext_seq_step; otherwise it runs dk_forward_split per step plus a cost kernel. Checks: states, warm start and info
bitwise equal to jax_ffi.rollout in the same library, the cost bitwise equal to the same sum on the host, and
build_info()["ext_api"] == nablaengine.rollout_ext.API. Run once per rollout mode (DK_ROLLOUT_SEQ unset / 1); exit status 0
when every check passes.

  DK_ENGINE=forest python scripts/ext_hook_check.py [--worlds 64] [--steps 6]
"""
import argparse
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

DEVICE = r"""
#if DK_EXT_API != 1
#error ext_hook_check: written for DK_EXT_API 1
#endif
static __device__ void qv2_cost(const float* v, float* c) {
  float s = 0.f;
  for (int i = 0; i < NV; i++) s = __fadd_rn(s, __fmul_rn(v[i], v[i]));
  *c = s;
}
__global__ void k_qv2_cost(int nw, const float* vo, float* cost) {
  const int w = blockIdx.x * blockDim.x + threadIdx.x;
  if (w < nw) qv2_cost(vo + (size_t)w * NV, cost + w);
}
#if DK_EXT_SEQ
__global__ void DK_EXT_BOUNDS k_qv2(int nw, int nh, const float* qpos, const float* qvel, const float* warm,
    const float* ctrl, const float* fric, const float* com, int iterations, int nsub, float* oqpos, float* oqvel,
    float* owarm, float* wbuf, int* info, float* ocon, Hand* work, float* cost) {
  const int lane = threadIdx.x & 31, w = blockIdx.x;
  if (w >= nw) return;
  const size_t q0 = (size_t)nw * NQ, v0 = (size_t)nw * NV;
  for (int h = 0; h < nh; h++) {
    const float *qi = h ? oqpos + (h - 1) * q0 : qpos, *vi = h ? oqvel + (h - 1) * v0 : qvel;
    const float* wi = h ? wbuf + ((h - 1) & 1) * v0 : warm;
    float *qo = oqpos + h * q0, *vo = oqvel + h * v0, *wo = h == nh - 1 ? owarm : wbuf + (h & 1) * v0;
    dk_ext_seq_step(work, w, lane, qi, vi, wi, ctrl + (size_t)h * nw * NU, fric, com, iterations, nsub, qo, vo, wo,
                    info + (size_t)h * nw * 4, ocon);
    if (threadIdx.x == 0) qv2_cost(vo + (size_t)w * NV, cost + (size_t)h * nw + w);
  }
}
#endif
"""

HOST = r"""
extern "C" long long @PFX@_qv2_work_bytes(int nw) { return (long long)dk_ext_rollout_work_bytes(nw); }
extern "C" int @PFX@_qv2_resident() {
#if DK_EXT_SEQ
  return dk_ext_resident((const void*)k_qv2);
#else
  return 0;
#endif
}
extern "C" int @PFX@_qv2(cudaStream_t st, int nw, int nh, const float* qpos, const float* qvel, const float* warm,
                         const float* ctrl, const float* fric, const float* com, int iterations, int nsub, float* oqpos,
                         float* oqvel, float* owarm, int* info, float* cost, void* work) {
  const DkExtRollout rp = dk_ext_rollout_parts(work, nw);
  const size_t q0 = (size_t)nw * NQ, v0 = (size_t)nw * NV, u0 = (size_t)nw * NU;
#if DK_EXT_SEQ
  if (nw <= @PFX@_qv2_resident()) {
    k_qv2<<<nw, DK_EXT_THREADS, dk_ext_smem(), st>>>(nw, nh, qpos, qvel, warm, ctrl, fric, com, iterations, nsub,
                                                     oqpos, oqvel, owarm, rp.wbuf, info, rp.ocon, rp.hand, cost);
    return (int)cudaGetLastError();
  }
#endif
  for (int h = 0; h < nh; h++) {
    cudaError_t e = dk_forward_split(st, nw, h ? oqpos + (h - 1) * q0 : qpos, h ? oqvel + (h - 1) * v0 : qvel,
                                     h ? rp.wbuf + ((h - 1) & 1) * v0 : warm, ctrl + (size_t)h * u0, fric, com,
                                     iterations, nsub, oqpos + h * q0, oqvel + h * v0,
                                     h == nh - 1 ? owarm : rp.wbuf + (h & 1) * v0, info + (size_t)h * nw * 4, rp.ocon,
                                     nullptr, rp.hand);
    if (e != cudaSuccess) return (int)e;
    k_qv2_cost<<<(nw + 63) / 64, 64, 0, st>>>(nw, oqvel + h * v0, cost + (size_t)h * nw);
  }
  return (int)cudaGetLastError();
}
"""

FFI = r"""
#if DK_EXT_API != 1
#error ext_hook_check: written for DK_EXT_API 1
#endif
extern "C" int @PFX@_qv2(cudaStream_t, int, int, const float*, const float*, const float*, const float*, const float*,
                         const float*, int, int, float*, float*, float*, int*, float*, void*);
extern "C" long long @PFX@_qv2_work_bytes(int);
static ffi::Error qv2_impl(cudaStream_t st, ffi::ScratchAllocator scratch, BufF qpos, BufF qvel, BufF warm, BufF ctrl,
                           BufF fric, BufF com, int32_t iterations, int32_t substeps, RetF qo, RetF vo, RetF wo,
                           ffi::Result<ffi::Buffer<ffi::S32>> info, RetF cost) {
  auto dc = ctrl.dimensions();
  if (dc.size() != 3 || dc[2] != NU) return bad("ext_qv2: ctrl must be (H, B, nu)");
  const int64_t H = dc[0], B = dc[1];
  if (!dims_are(qpos, {B, NQ}) || !dims_are(qvel, {B, NV}) || !dims_are(warm, {B, NV}) || !dims_are(fric, {B})
      || !dims_are(com, {B, @COMW@}))
    return bad("ext_qv2: input shapes");
  if (!dims_are(*qo, {H, B, NQ}) || !dims_are(*vo, {H, B, NV}) || !dims_are(*wo, {B, NV})
      || !dims_are(*info, {H, B, 4}) || !dims_are(*cost, {H, B}))
    return bad("ext_qv2: output shapes");
  if (B == 0 || H == 0) return ffi::Error::Success();
  ffi::Error r = ensure_ready(st);
  if (r.failure()) return r;
  std::optional<void*> a = scratch.Allocate((size_t)@PFX@_qv2_work_bytes((int)B), 16);
  if (!a) return ffi::Error::Internal("ext_qv2: no scratch memory");
  int rc = @PFX@_qv2(st, (int)B, (int)H, qpos.typed_data(), qvel.typed_data(), warm.typed_data(), ctrl.typed_data(),
                     fric.typed_data(), com.typed_data(), iterations, substeps, qo->typed_data(), vo->typed_data(),
                     wo->typed_data(), info->typed_data(), cost->typed_data(), *a);
  if (rc) return cuda_error((cudaError_t)rc, "ext_qv2 launch");
  return dk_ext_finish_forward(st, B, H, substeps, iterations, info->typed_data());
}
XLA_FFI_DEFINE_HANDLER_SYMBOL(DkExtQv2, qv2_impl,
                              ffi::Ffi::Bind().Ctx<ffi::PlatformStream<cudaStream_t>>().Ctx<ffi::ScratchAllocator>()
                                  .Arg<BufF>().Arg<BufF>().Arg<BufF>().Arg<BufF>().Arg<BufF>().Arg<BufF>()
                                  .Attr<int32_t>("iterations").Attr<int32_t>("substeps")
                                  .Ret<BufF>().Ret<BufF>().Ret<BufF>().Ret<ffi::Buffer<ffi::S32>>().Ret<BufF>());
"""


class QvelSq:
    """The reference rollout extension (nablaengine.rollout_ext protocol)."""

    def key(self):
        return "qv2:" + hashlib.sha256((DEVICE + HOST + FFI).encode()).hexdigest()[:12]

    def device_source(self, ctx):
        return DEVICE

    def host_source(self, ctx):
        return HOST.replace("@PFX@", ctx.prefix)

    def ffi_source(self, ctx):
        return FFI.replace("@PFX@", ctx.prefix).replace("@COMW@", str(ctx.com_words))

    def handlers(self):
        return (("ext_qv2", "DkExtQv2"),)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--worlds", type=int, default=64)
    ap.add_argument("--steps", type=int, default=6)
    ap.add_argument("--corpus", default="mf_s0")
    a = ap.parse_args()
    import jax
    import jax.numpy as jnp
    from nablaengine import fixtures, jax_ffi, rollout_ext as ext
    info = jax_ffi.init(rollout=QvelSq())
    bi = jax_ffi.build_info()
    ok = bi.get("ext_api") == ext.API and bi.get("rollout_ext") == QvelSq().key()
    print(f"ext_api {bi.get('ext_api')} (module {ext.API}), rollout_ext key ok: {ok}; seq {bool(bi.get('rollout_seq'))}")
    z = fixtures.load_corpus(a.corpus)
    rng = np.random.default_rng(0)
    B, H, nq, nv, nu = a.worlds, a.steps, info["nq"], info["nv"], info["nu"]
    i = rng.choice(len(z["qpos"]), B, replace=len(z["qpos"]) < B)
    f32 = lambda x: jnp.asarray(x, jnp.float32)
    q, v, w = f32(z["qpos"][i]), f32(z["qvel"][i]), f32(z["qacc_warmstart"][i])
    fr, com = jnp.ones((B,), jnp.float32), jnp.zeros((B, jax_ffi._com_words()), jnp.float32)
    u = f32(z["ctrl"][i])[None] + 0.02 * f32(rng.standard_normal((H, B, nu)))
    it = jax_ffi.resolve_iterations(None)
    outs = [jax.ShapeDtypeStruct((H, B, nq), jnp.float32), jax.ShapeDtypeStruct((H, B, nv), jnp.float32),
            jax.ShapeDtypeStruct((B, nv), jnp.float32), jax.ShapeDtypeStruct((H, B, 4), jnp.int32),
            jax.ShapeDtypeStruct((H, B), jnp.float32)]
    call = jax_ffi.ext_call("ext_qv2", outs, B)
    e = jax.jit(lambda *x: call(*x, iterations=np.int32(it), substeps=np.int32(4)))(q, v, w, u, fr, com)
    r = jax.jit(lambda *x: jax_ffi.rollout(*x, info=True))(q, v, w, u, fr, com)
    names = ("qpos", "qvel", "warm", "info")
    for n, x, y in zip(names, e[:4], r):
        same = np.asarray(x).tobytes() == np.asarray(y).tobytes()
        ok &= same
        print(f"{n}: bitwise {same}")
    vs = np.asarray(e[1])
    host = np.zeros((H, B), np.float32)
    for k in range(nv):
        host = (host + vs[:, :, k] * vs[:, :, k]).astype(np.float32)
    same = np.asarray(e[4]).tobytes() == host.tobytes()
    ok &= same
    print(f"cost: bitwise to the host sum {same} (max {float(np.abs(np.asarray(e[4]) - host).max()):.3g})")
    resident = jax_ffi.ext_symbol(f"{bi['forward_unit']}_qv2_resident")()
    print(f"one-launch path: {bool(bi.get('rollout_seq')) and B <= resident} (resident {resident})")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
