// The CUDA subset of NablaEngine's generated device code, in Metal Shading Language terms (to_metal.py).
// One threadgroup of 32 threads = one warp = one world; on Apple GPUs a threadgroup of 32 is one SIMD group and the
// thread's index in it is the lane (checked in ../../nabla_metal_spike).
#include <metal_stdlib>
using namespace metal;

struct KParams { int nw, iterations, nsub, has_tape, has_gbam, k; };  // k: the split forward's substep

// ---- qualifiers
#define __device__
#define __forceinline__ inline __attribute__((always_inline))
#define __noinline__ __attribute__((noinline))
#define __builtin_assume(x)

// ---- warp intrinsics (full masks)
template <class T> inline T dk_shfl(T v, ushort l) { return simd_shuffle(v, l); }
inline ulong dk_shfl(ulong v, ushort l) {  // (64-bit: two 32-bit shuffles; terrain_sort_contacts' keys)
  return (ulong)simd_shuffle((uint)(v & 0xffffffffu), l) | ((ulong)simd_shuffle((uint)(v >> 32), l) << 32);
}
inline long dk_shfl(long v, ushort l) { return (long)dk_shfl((ulong)v, l); }
inline bool dk_shfl(bool v, ushort l) { return simd_shuffle((uint)v, l) != 0u; }   // (simd_shuffle takes no bool)
#define __shfl_sync(m, v, l) dk_shfl((v), (ushort)(l))
#define __shfl_xor_sync(m, v, x) simd_shuffle_xor((v), (ushort)(x))
#define __shfl_up_sync(m, v, d) simd_shuffle_up((v), (ushort)(d))  // (lanes below d: callers do not use them)
#define __ballot_sync(m, p) ((uint)(ulong)(simd_vote::vote_t)simd_ballot((bool)(p)))
#define __any_sync(m, p) simd_any((bool)(p))
#define __all_sync(m, p) simd_all((bool)(p))
#if DK_SIMD_BARRIER  // several worlds per threadgroup (to_metal.py DK_METAL_WPT): synchronize this world's SIMD group only
#define __syncwarp() simdgroup_barrier(mem_flags::mem_threadgroup)
#else
#define __syncwarp() threadgroup_barrier(mem_flags::mem_threadgroup)
#endif
template <class T> inline uint dk_match_any(T v) {  // the lanes holding this lane's value
  uint b = 0u;
  for (ushort l = 0; l < 32; l++) b |= (uint)(simd_shuffle(v, l) == v) << l;
  return b;
}
#define __match_any_sync(m, v) dk_match_any((v))

// ---- bits and atomics (on ints of the shared state)
// a read-only float pointer into constant, device, threadgroup or thread memory (MSL has no generic address space):
// world_params' pointers that select a model constant or the world's own value (sref / simp, dampw; to_metal.py)
struct dk_rof {  // (a plain struct: the threadgroup states that hold one stay default-constructible)
  constant float* c; const device float* d; const threadgroup float* g; const thread float* t;
#define DK_ROF_GET(SP) \
  float operator[](int i) const SP { return c ? c[i] : d ? d[i] : g ? g[i] : t[i]; }
  DK_ROF_GET(thread) DK_ROF_GET(threadgroup) DK_ROF_GET(device)
#undef DK_ROF_GET
#define DK_ROF_SET(SP) \
  SP dk_rof& operator=(constant float* p) SP { c = p; d = nullptr; g = nullptr; t = nullptr; return *this; } \
  SP dk_rof& operator=(const device float* p) SP { c = nullptr; d = p; g = nullptr; t = nullptr; return *this; } \
  SP dk_rof& operator=(const threadgroup float* p) SP { c = nullptr; d = nullptr; g = p; t = nullptr; return *this; } \
  SP dk_rof& operator=(const thread float* p) SP { c = nullptr; d = nullptr; g = nullptr; t = p; return *this; } \
  SP dk_rof& operator=(const device dk_rof& o) SP { c = o.c; d = o.d; g = o.g; t = o.t; return *this; } \
  SP dk_rof& operator=(const threadgroup dk_rof& o) SP { c = o.c; d = o.d; g = o.g; t = o.t; return *this; } \
  SP dk_rof& operator=(const thread dk_rof& o) SP { c = o.c; d = o.d; g = o.g; t = o.t; return *this; }
  DK_ROF_SET(thread) DK_ROF_SET(threadgroup) DK_ROF_SET(device)
#undef DK_ROF_SET
  dk_rof operator+(int i) const thread { dk_rof r = *this; if (c) r.c += i; else if (d) r.d += i; else if (g) r.g += i; else r.t += i; return r; }
};
// the forest engine's two-warp modes only (compiled out on Metal: to_metal.two_warp_paths)
#define __syncthreads() threadgroup_barrier(mem_flags::mem_threadgroup)
#define __threadfence_block() threadgroup_barrier(mem_flags::mem_threadgroup)
inline int __popc(uint x) { return (int)popcount(x); }
inline int __ffs(int x) { return x ? (int)ctz((uint)x) + 1 : 0; }
inline int __ffsll(long x) { return x ? (int)ctz((ulong)x) + 1 : 0; }  // (more than 32 bodies: 64-bit masks)
inline int __popcll(ulong x) { return (int)popcount(x); }
#define __float_as_uint(x) as_type<uint>((float)(x))
#define __float_as_int(x) as_type<int>((float)(x))
#define __uint_as_float(x) as_type<float>((uint)(x))
#define __int_as_float(x) as_type<float>((int)(x))
// atomicAdd on an int of the shared state, or of a device buffer (the split forward's DK_SPLIT_ORDER counters)
template <class T> inline int dk_atomic_add(threadgroup T* p, int v) { return atomic_fetch_add_explicit((threadgroup atomic_int*)p, v, memory_order_relaxed); }
template <class T> inline int dk_atomic_add(device T* p, int v) { return atomic_fetch_add_explicit((device atomic_int*)p, v, memory_order_relaxed); }
#define atomicAdd(p, v) dk_atomic_add((p), (v))
template <class T> inline int dk_atomic_or(threadgroup T* p, int v) { return atomic_fetch_or_explicit((threadgroup atomic_int*)p, v, memory_order_relaxed); }
template <class T> inline int dk_atomic_or(device T* p, int v) { return atomic_fetch_or_explicit((device atomic_int*)p, v, memory_order_relaxed); }
#define atomicOr(p, v) dk_atomic_or((p), (v))
#define atomicMin(p, v) atomic_fetch_min_explicit((threadgroup atomic_int*)(p), (v), memory_order_relaxed)
#define __stcs(p, v) (*(p) = (v))
#define __ldcs(p) (*(p))
#define __ldg(p) (*(p))
#define make_int2(a, b) int2((a), (b))
// pointers of possibly different address spaces (chol_solve_tc's A != L): different spaces are different memory
template <class P, class Q> inline bool dk_ptr_ne(P, Q) { return true; }
template <class P> inline bool dk_ptr_ne(P a, P b) { return a != b; }

// ---- math. Explicit roundings: one operation per function, so nothing is contracted across them (fast math off)
inline float __fmaf_rn(float a, float b, float c) { return fma(a, b, c); }
inline float __fmul_rn(float a, float b) { float r = a * b; return r; }
inline float __fadd_rn(float a, float b) { float r = a + b; return r; }
inline float __fsub_rn(float a, float b) { float r = a - b; return r; }
inline float __fdiv_rn(float a, float b) { float r = a / b; return r; }
inline float __frcp_rn(float a) { float r = 1.0f / a; return r; }
inline float __fsqrt_rn(float a) { return sqrt(a); }
inline float rsqrtf(float x) { return 1.0f / sqrt(x); }
#define TC_RSQRT(x) fast::rsqrt(x)  // (the tree Cholesky's reciprocal square root, DK_TREE_CHOL_EMIT=recip: refined there by one Newton step)
#define sincosf(x, s, c) do { *(s) = sin(x); *(c) = cos(x); } while (0)
// (functions, not macros: the engine's source has locals named fmin / fmax, e.g. lam_soft's fmax)
inline float fminf(float a, float b) { return metal::fmin(a, b); }
inline float fmaxf(float a, float b) { return metal::fmax(a, b); }
inline float fabsf(float a) { return metal::fabs(a); }
#define sqrtf sqrt
#define ceilf ceil
#define rintf rint
#define expf exp
#define logf log
#define powf pow
#define sinf sin
#define cosf cos
#define tanf tan
#define acosf acos
#define asinf asin
#define atan2f atan2
#define copysignf copysign
#define fmaf fma
#define floorf floor
#define make_float2(x, y) float2((x), (y))
#define make_float4(x, y, z, w) float4((x), (y), (z), (w))

// zero n ints (host helper: the split forward's DK_SPLIT_ORDER counters before each control step)
kernel void k_zero(device int* p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i] = 0; }

// float4 views of float pointers in each address space (to_metal.py: reinterpret_cast<float4*>)
inline thread float4* dk_f4(thread float* p) { return reinterpret_cast<thread float4*>(p); }
inline const thread float4* dk_f4(const thread float* p) { return reinterpret_cast<const thread float4*>(p); }
inline threadgroup float4* dk_f4(threadgroup float* p) { return reinterpret_cast<threadgroup float4*>(p); }
inline const threadgroup float4* dk_f4(const threadgroup float* p) { return reinterpret_cast<const threadgroup float4*>(p); }
inline device float4* dk_f4(device float* p) { return reinterpret_cast<device float4*>(p); }
inline const device float4* dk_f4(const device float* p) { return reinterpret_cast<const device float4*>(p); }
inline device uint4* dk_u4(device unsigned char* p) { return reinterpret_cast<device uint4*>(p); }
inline const device uint4* dk_u4(const device unsigned char* p) { return reinterpret_cast<const device uint4*>(p); }
inline threadgroup uint4* dk_u4(threadgroup unsigned char* p) { return reinterpret_cast<threadgroup uint4*>(p); }
inline const threadgroup uint4* dk_u4(const threadgroup unsigned char* p) { return reinterpret_cast<const threadgroup uint4*>(p); }
// the engine's dk_is_ptr (con_jv: contact arrays in the state, or pointers into the split forward's Hand), per address space
template <class T> struct dk_is_ptr { enum { value = 0 }; };
template <class T> struct dk_is_ptr<device T*> { enum { value = 1 }; };
template <class T> struct dk_is_ptr<threadgroup T*> { enum { value = 1 }; };
template <class T> struct dk_is_ptr<thread T*> { enum { value = 1 }; };
template <class T> struct dk_is_ptr<constant T*> { enum { value = 1 }; };

// ---- host helpers (not engine code)
kernel void k_add(device float* dst [[buffer(0)]], const device float* src [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  dst[i] += src[i];  // per-step loss cotangents onto the state cotangents, between two adjoint dispatches
}

// dst[w] |= src[w * stride + off]: a rollout's steps overwrite the per-world flags (info[w * 4 + 3], adj_info[w]), so
// the library host accumulates them after each step (engine.swift; nabla_metal.MetalEngine checks them)
struct OrP { uint stride; uint off; };
kernel void k_or(device int* dst [[buffer(0)]], device const int* src [[buffer(1)]], constant OrP& p [[buffer(2)]],
                 uint w [[thread_position_in_grid]]) {
  dst[w] |= src[w * p.stride + p.off];
}

// dk_as<T>(p): reinterpret_cast<T*>(p) in p's address space (to_metal.py: the casts of templated pointer parameters)
template <class T, class U> inline thread T* dk_as(thread U* p) { return reinterpret_cast<thread T*>(p); }
template <class T, class U> inline threadgroup T* dk_as(threadgroup U* p) { return reinterpret_cast<threadgroup T*>(p); }
template <class T, class U> inline device T* dk_as(device U* p) { return reinterpret_cast<device T*>(p); }
template <class T, class U> inline const thread T* dk_as(const thread U* p) { return reinterpret_cast<const thread T*>(p); }
template <class T, class U> inline const threadgroup T* dk_as(const threadgroup U* p) { return reinterpret_cast<const threadgroup T*>(p); }
template <class T, class U> inline const device T* dk_as(const device U* p) { return reinterpret_cast<const device T*>(p); }
template <class T, class U> inline const constant T* dk_as(const constant U* p) { return reinterpret_cast<const constant T*>(p); }

// dk_mut(p): p without const, in p's address space (to_metal.py: ec_J, the connect rows' J behind a const state reference)
inline thread float* dk_mut(const thread float* p) { return const_cast<thread float*>(p); }
inline threadgroup float* dk_mut(const threadgroup float* p) { return const_cast<threadgroup float*>(p); }
inline device float* dk_mut(const device float* p) { return const_cast<device float*>(p); }

// a body set of more than 64 bodies (CUDA: unsigned __int128, forest_engine.nb128), bit b = body b
struct dk_mask128 { ulong lo, hi; };
inline dk_mask128 bm_word(uint x) { return dk_mask128{(ulong)x, 0ul}; }
inline dk_mask128 operator^(dk_mask128 a, dk_mask128 b) { return dk_mask128{a.lo ^ b.lo, a.hi ^ b.hi}; }
inline dk_mask128 operator&(dk_mask128 a, dk_mask128 b) { return dk_mask128{a.lo & b.lo, a.hi & b.hi}; }
inline dk_mask128 operator~(dk_mask128 a) { return dk_mask128{~a.lo, ~a.hi}; }
inline dk_mask128 operator>>(dk_mask128 a, int k) {  // (0 <= k < 128; a shift by 64 is undefined on a ulong)
  if (k == 0) return a;
  return k < 64 ? dk_mask128{(a.lo >> k) | (a.hi << (64 - k)), a.hi >> k} : dk_mask128{a.hi >> (k - 64), 0ul};
}
inline uint operator&(dk_mask128 a, uint x) { return (uint)a.lo & x; }   // (a bit test: the low word)
inline int operator&(dk_mask128 a, int x) { return (int)((uint)a.lo & (uint)x); }
inline bool bm_any(dk_mask128 a) { return (a.lo | a.hi) != 0ul; }
inline dk_mask128 bm_drop(dk_mask128 a) { return a.lo ? dk_mask128{a.lo & (a.lo - 1ul), a.hi} : dk_mask128{0ul, a.hi & (a.hi - 1ul)}; }  // x & (x - 1)
inline dk_mask128 bm_shfl(dk_mask128 a, int src) { return dk_mask128{__shfl_sync(0xffffffffu, a.lo, src), __shfl_sync(0xffffffffu, a.hi, src)}; }
inline int bm_ffs(dk_mask128 a) { return a.lo ? __ffsll((long)a.lo) : (a.hi ? 64 + __ffsll((long)a.hi) : 0); }
