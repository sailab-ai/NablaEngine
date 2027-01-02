"""The box part of forest_engine.adj_pool: box-box contacts of the separating-axis primitive (NATIVECCD disabled: bb_slot_t)
and sphere-box / capsule-box contacts (cb_slot_t). One queue and one kernel per primitive, 12 threads per contact, one pose
direction each; the queues hold every contact (MAXCON per world and substep), so none is left to k_adjoint, whose text
loses both primitives (a -DDK_ADJ_DEBUG build keeps them: its debug entries come from the replay)."""
import re

from nablaengine.forest_engine.adj_pool import one

PART = "box"


def _types(m):
    from nablaengine.forest_engine import model_hooks
    return bool(model_hooks.box_prim(m)), bool(model_hooks.has_sphere_box(m) or model_hooks.has_capsule_box(m))


def pairs(m):
    """The model has a pair of this part."""
    return any(_types(m))


HEAD = r"""#define AGP_BB_ON @BB@  // (forest_engine.adj_pool_box) box-box
#define AGP_CB_ON @CB@  // sphere-box, capsule-box
#define AGP_BB_PAIR(pair) (AGP_BB_ON && (pair) < NPAIR && c_gtype[PG1(pair)] == 3 && c_gtype[PG2(pair)] == 3)
#define AGP_CB_PAIR(pair) (AGP_CB_ON && (pair) < NPAIR && (c_gtype[PG1(pair)] == 1 || c_gtype[PG1(pair)] == 2) && c_gtype[PG2(pair)] == 3)
#define AGP_PAIR(pair) (AGP_BB_PAIR(pair) || AGP_CB_PAIR(pair))
#define AGP_RW 100  // 0: dist, 1..3: pos, 4..12: frame, 13: 1 / -1 (no contact `slot`), 14: br, 16..99: 12 x 7 tangents
"""

GLOBALS = r"""// (forest_engine.adj_pool_box) cnt: the queued box-box and capsule-box contacts and the results given out; idx: each
// contact's result or -1; job_bb, job_cb: (record, pair, slot, result)
struct AgpPool { int* cnt; int* idx; int* job_bb; int* job_cb; float* res; int cap; };
__device__ AgpPool g_agp;
"""

DEVICE = r"""// (forest_engine.adj_pool_box)
static inline size_t agp_bytes(size_t wk) {
  const size_t cap = wk * MAXCON;
  return 256 + apool_al(cap * sizeof(int)) + 2 * apool_al(cap * 4 * sizeof(int)) + apool_al(cap * AGP_RW * sizeof(float));
}
static inline AgpPool agp_carve(char*& q, size_t wk) {
  const size_t cap = wk * MAXCON;
  AgpPool a{};
  a.cnt = (int*)q; q += 256;
  a.idx = (int*)q; q += apool_al(cap * sizeof(int));
  a.job_bb = (int*)q; q += apool_al(cap * 4 * sizeof(int));
  a.job_cb = (int*)q; q += apool_al(cap * 4 * sizeof(int));
  a.res = (float*)q; q += apool_al(cap * AGP_RW * sizeof(float));
  a.cap = (int)cap;
  return a;
}
struct AgpS {  // (the world's parameters, for object_size's per-world sizes)
  const float* pw;
};

#if AGP_BB_ON
__device__ __noinline__ void agp_bb_run(AgpS& s, int tid) {
  (void)s;
  const int ci = tid / 12, j = tid - 12 * ci;
  const int* J = g_agp.job_bb + 4 * (size_t)ci;
  const int wk = J[0], pair = J[1], slot = J[2], rslot = J[3];
  const float* P = g_apool_pose + (size_t)wk * NGEOMC * 7;
  const float (*gx)[3] = reinterpret_cast<const float (*)[3]>(P);
  const float (*gq)[4] = reinterpret_cast<const float (*)[4]>(P + 3 * NGEOMC);
  const int g1 = PG1(pair), g2 = PG2(pair);
  const float *p1 = gx[g1], *p2 = gx[g2], *sz1 = c_gsize + 3 * g1, *sz2 = c_gsize + 3 * g2;
  float R1[9], R2[9];
  quat2mat(gq[g1], R1);
  quat2mat(gq[g2], R2);
  D1 P1[3], Q1[9], P2[3], Q2[9], dd, pp[3], nn[3];
  const int b = j / 6, a = j % 3;
  const bool rot = (j % 6) >= 3;
  for (int k = 0; k < 3; k++) {
    P1[k] = D1(p1[k], !rot && b == 0 && k == a ? 1.f : 0.f);
    P2[k] = D1(p2[k], !rot && b == 1 && k == a ? 1.f : 0.f);
  }
  const float* R = b ? R2 : R1;
  float e[3] = {0.f, 0.f, 0.f};
  e[a] = 1.f;
  for (int c = 0; c < 3; c++) {  // ([e_a] R)_rc = (e_a x R_col c)_r
    float x[3] = {0.f, 0.f, 0.f};
    if (rot) {
      float col[3] = {R[c], R[3 + c], R[6 + c]};
      cross(e, col, x);
    }
    for (int r = 0; r < 3; r++) {
      Q1[3 * r + c] = D1(R1[3 * r + c], b == 0 ? x[r] : 0.f);
      Q2[3 * r + c] = D1(R2[3 * r + c], b == 1 ? x[r] : 0.f);
    }
  }
  const int ok = bb_slot_t<D1>(P1, Q1, sz1, P2, Q2, sz2, slot, &dd, pp, nn);
  float* out = g_agp.res + (size_t)rslot * AGP_RW;
  if (j == 0) {
    if (ok) {
      float nrm[3] = {nn[0].v, nn[1].v, nn[2].v}, fr[9];
      make_frame(nrm, fr);
      __stcs(out + 0, dd.v);
      for (int k = 0; k < 3; k++) __stcs(out + 1 + k, pp[k].v);
      for (int k = 0; k < 9; k++) __stcs(out + 4 + k, fr[k]);
      __stcs(out + 13, 1.f);
      __stcs(out + 14, (!(-0.5f < nrm[1] && nrm[1] < 0.5f)) ? (float)ADJ_BR_FRAME_Z : 0.f);
    } else {
      __stcs(out + 13, -1.f);
    }
  }
  float* td = out + 16 + 7 * j;
  if (ok) {
    __stcs(td + 0, dd.d);
    for (int k = 0; k < 3; k++) { __stcs(td + 1 + k, pp[k].d); __stcs(td + 4 + k, nn[k].d); }
  } else {
    for (int k = 0; k < 7; k++) __stcs(td + k, 0.f);
  }
}

__global__ void __launch_bounds__(64) k_agp_bb(int nsub, const float* com) {
  const int n = g_agp.cnt[0] * 12;
  for (int tid = blockIdx.x * 64 + threadIdx.x; tid < n; tid += gridDim.x * 64) {
    AgpS s;
#ifdef PW_OFF
    s.pw = com + (size_t)(g_agp.job_bb[4 * (size_t)(tid / 12)] / nsub) * COM_STRIDE + PW_OFF;
#else
    (void)nsub; (void)com;
    s.pw = nullptr;
#endif
    agp_bb_run(s, tid);
  }
}
#endif

#if AGP_CB_ON
__device__ __noinline__ void agp_cb_run(AgpS& s, int tid) {
  (void)s;
  const int ci = tid / 12, j = tid - 12 * ci;
  const int* J = g_agp.job_cb + 4 * (size_t)ci;
  const int wk = J[0], pair = J[1], slot = J[2], rslot = J[3];
  const float* P = g_apool_pose + (size_t)wk * NGEOMC * 7;
  const float (*gx)[3] = reinterpret_cast<const float (*)[3]>(P);
  const float (*gq)[4] = reinterpret_cast<const float (*)[4]>(P + 3 * NGEOMC);
  const int g1 = PG1(pair), g2 = PG2(pair), t1 = c_gtype[g1];
  const int b = j / 6, a = j % 3;
  const bool rot = (j % 6) >= 3;
  float* out = g_agp.res + (size_t)rslot * AGP_RW;
  float* td = out + 16 + 7 * j;
  if (t1 == 1 && b == 0 && rot) {  // a sphere's contact does not turn with it (j != 0: b == 0 && rot)
    for (int k = 0; k < 7; k++) __stcs(td + k, 0.f);
    return;
  }
  const float *p1 = gx[g1], *p2 = gx[g2], *sz1 = c_gsize + 3 * g1, *sz2 = c_gsize + 3 * g2;
  float R2[9], a1[3] = {0.f, 0.f, 1.f};
  quat2mat(gq[g2], R2);
  if (t1 == 2) zaxis_rn(gq[g1], a1);
  float e[3] = {0.f, 0.f, 0.f}, ta[3];
  e[a] = 1.f;
  cross(e, a1, ta);
  D1 P1[3], A1[3], P2[3], Q2[9], dd, pp[3], nn[3];
  for (int k = 0; k < 3; k++) {
    P1[k] = D1(p1[k], !rot && b == 0 && k == a ? 1.f : 0.f);
    A1[k] = D1(a1[k], rot && b == 0 ? ta[k] : 0.f);
    P2[k] = D1(p2[k], !rot && b == 1 && k == a ? 1.f : 0.f);
  }
  for (int c = 0; c < 3; c++) {
    float col[3] = {R2[c], R2[3 + c], R2[6 + c]}, x[3];
    cross(e, col, x);
    for (int r = 0; r < 3; r++) Q2[3 * r + c] = D1(R2[3 * r + c], rot && b == 1 ? x[r] : 0.f);
  }
  const int ok = cb_slot_t<D1>(t1, slot, P1, A1, sz1, P2, Q2, sz2, &dd, pp, nn);
  if (j == 0) {
    if (ok) {
      float nrm[3] = {nn[0].v, nn[1].v, nn[2].v}, fr[9];
      make_frame(nrm, fr);
      __stcs(out + 0, dd.v);
      for (int k = 0; k < 3; k++) __stcs(out + 1 + k, pp[k].v);
      for (int k = 0; k < 9; k++) __stcs(out + 4 + k, fr[k]);
      __stcs(out + 13, 1.f);
      __stcs(out + 14, (!(-0.5f < nrm[1] && nrm[1] < 0.5f)) ? (float)ADJ_BR_FRAME_Z : 0.f);
    } else {
      __stcs(out + 13, -1.f);
    }
  }
  if (ok) {
    __stcs(td + 0, dd.d);
    for (int k = 0; k < 3; k++) { __stcs(td + 1 + k, pp[k].d); __stcs(td + 4 + k, nn[k].d); }
  } else {
    for (int k = 0; k < 7; k++) __stcs(td + k, 0.f);
  }
}

__global__ void __launch_bounds__(64) k_agp_cb(int nsub, const float* com) {
  const int n = g_agp.cnt[1] * 12;
  for (int tid = blockIdx.x * 64 + threadIdx.x; tid < n; tid += gridDim.x * 64) {
    AgpS s;
#ifdef PW_OFF
    s.pw = com + (size_t)(g_agp.job_cb[4 * (size_t)(tid / 12)] / nsub) * COM_STRIDE + PW_OFF;
#else
    (void)nsub; (void)com;
    s.pw = nullptr;
#endif
    agp_cb_run(s, tid);
  }
}
#endif
"""
BYTES, SET_P, SET_A, SET = "agp_bytes(wk)", "AgpPool agp", "agp", "  g_agp = agp;\n"
CARVE = """  const AgpPool agp = agp_carve(q, wk);
  cudaMemsetAsync(agp.cnt, 0, 3 * sizeof(int), st);
"""
JOBS = """  const long long agp_blocks = ((long long)agp.cap * 12 + 63) / 64;
  const int agp_grid = (int)(agp_blocks < 4096 ? agp_blocks : 4096);  // (each block strides over the queue)
#if AGP_BB_ON
  k_agp_bb<<<agp_grid, 64, 0, st>>>(nsub, com);
#endif
#if AGP_CB_ON
  k_agp_cb<<<agp_grid, 64, 0, st>>>(nsub, com);
#endif
"""
QUEUE = """    {  // (adj_pool_box)
      const bool is_bb = take && AGP_BB_PAIR(pair);
      const bool is_cb = take && AGP_CB_PAIR(pair);
      const unsigned mbb = __ballot_sync(0xffffffffu, is_bb);
      const unsigned mcb = __ballot_sync(0xffffffffu, is_cb);
      const int nbb = __popc(mbb), ncb = __popc(mcb);
      int b_bb = 0, b_cb = 0, b_res = 0;
      if (lane == 0 && (nbb + ncb) > 0) {
        b_res = atomicAdd(g_agp.cnt + 2, nbb + ncb);
        if (nbb) b_bb = atomicAdd(g_agp.cnt + 0, nbb);
        if (ncb) b_cb = atomicAdd(g_agp.cnt + 1, ncb);
      }
      b_res = __shfl_sync(0xffffffffu, b_res, 0);
      b_bb = __shfl_sync(0xffffffffu, b_bb, 0);
      b_cb = __shfl_sync(0xffffffffu, b_cb, 0);
      int my_idx = -1;
      if (is_bb) {
        const int u = __popc(mbb & below);
        const int rslot = b_res + u, qslot = b_bb + u;
        my_idx = rslot;
        int* J = g_agp.job_bb + 4 * (size_t)qslot;
        J[0] = wk; J[1] = pair; J[2] = slot; J[3] = rslot;
      } else if (is_cb) {
        const int u = __popc(mcb & below);
        const int rslot = b_res + nbb + u, qslot = b_cb + u;
        my_idx = rslot;
        int* J = g_agp.job_cb + 4 * (size_t)qslot;
        J[0] = wk; J[1] = pair; J[2] = slot; J[3] = rslot;
      }
      if (on) g_agp.idx[(size_t)wk * MAXCON + c] = my_idx;
    }
"""


ONE = "__device__ __forceinline__ float adj_contact_one("
CONTACT = r"""// (forest_engine.adj_pool_box) contact j = record x MAXCON + c: the pool's result slot (-1: none), the replay's values
__device__ __forceinline__ int agp_load(size_t j, float* d, float* p, float* fr, float* nu, int* br) {
  const int slot = g_agp.idx[j];
  const float* r = g_agp.res + (size_t)slot * AGP_RW;
  if (slot < 0 || !(__ldcs(r + 13) > 0.f)) return slot;
  *d = __ldcs(r);
  for (int t = 0; t < 3; t++) p[t] = __ldcs(r + 1 + t);
  for (int t = 0; t < 9; t++) fr[t] = __ldcs(r + 4 + t);
  *nu = __int_as_float(0x7f800000);
  *br = (int)__ldcs(r + 14);
  return slot;
}
// the VJP: the result's tangents with the contact's cotangent
__device__ __forceinline__ void agp_vjp(int slot, const float* fr, const float* cot, float* gb) {
  const float* r = g_agp.res + (size_t)slot * AGP_RW + 16;
  float nbar[3];
  make_frame_vjp(fr, cot + 4, nbar);
  for (int j = 0; j < 12; j++) {
    float g = cot[0] * __ldcs(r + 7 * j);
    for (int q = 0; q < 3; q++) g += cot[1 + q] * __ldcs(r + 7 * j + 1 + q) + nbar[q] * __ldcs(r + 7 * j + 4 + q);
    gb[j] = g;
  }
}
"""
REPLAY = """@I@int agp_br = -1, agp_slot = -1;  // (adj_pool_box) a pooled contact's replay
@I@const bool agp = !dbg && AGP_PAIR(pair) && g_apool_pose;
@I@if (agp) agp_slot = agp_load((size_t)s.apool_wk * MAXCON + c, &d, p, fr, &nu, &agp_br);
@I@const int br = agp ? agp_br : """


def _guard(src, start, macro):
    """The `if (...) { ... return br; }` branch of adj_contact_geom at start, out of a build with macro on."""
    if src.count(start) != 1:
        raise RuntimeError(f"adj_pool_box: anchor found {src.count(start)} times: {start!r}")
    i = src.index(start)
    end = "    return br;\n  }\n"
    j = src.index(end, i) + len(end)
    return src[:i] + f"#if !{macro} || defined(DK_ADJ_DEBUG)\n" + src[i:j] + "#endif\n" + src[j:]


def apply(src, m):
    """adj_contact_one with the pool's values and tangents, adj_contact_geom without the primitives."""
    bb, cb = _types(m)
    head = HEAD.replace("@BB@", str(int(bb))).replace("@CB@", str(int(cb)))
    pos = min(src.index(a) for a in ("#ifndef DK_CAPBOX_COOP\n", "__device__ __noinline__ int adj_contact_geom(") if a in src)
    src = src[:pos] + head + src[pos:]
    keep = "void adj_sur_hessian(Adj& s, int lane) {" in src  # (surrogate: its Hessian replays the pairs itself)
    if bb and not keep:
        src = _guard(src, "  if (t1 == 3 && t2 == 3) {  // box-box, the separating-axis primitive", "AGP_BB_ON")
    if cb:
        coop, ter = "#define CB_COOP_ON DK_CAPBOX_COOP\n", "#define CB_COOP_PAIR(pair, slot) (((pair) < NPAIR && "
        if ter in src:  # (forest_engine.terrain.coop_dispatch: the pass keeps the terrain's capsule-box contacts)
            src = one(src, ter, "#define CB_COOP_PAIR(pair, slot) (((pair) < NPAIR && !AGP_CB_PAIR(pair) && ")
        elif coop in src:
            src = one(src, coop, "#define CB_COOP_ON 0  // (adj_pool_box)\n")
        if not keep:
            src = _guard(src, "  if ((t1 == 1 || t1 == 2) && t2 == 3) {  // sphere-box / capsule-box contact", "AGP_CB_ON")
    mt = re.search(r"\n( *)const int br = (adj_pair_geom(?:_aux)?\(pair, slot, [^\n]*\);\n)", src)
    if mt is None or src.count(mt.group(0)) != 1:
        raise RuntimeError("adj_pool_box: no single replay call in adj_contact_one")
    src = src[:mt.start() + 1] + REPLAY.replace("@I@", mt.group(1)) + mt.group(2) + src[mt.end():]
    mt = re.search(r"\n( *)adj_pair_geom(?:_aux)?\(pair, slot, [^\n]*cot, gb[^\n]*\);\n", src)
    if mt is None or src.count(mt.group(0)) != 1:
        raise RuntimeError("adj_pool_box: no single VJP call in adj_contact_one")
    src = (src[:mt.start()] + f"\n{mt.group(1)}if (agp_slot >= 0) agp_vjp(agp_slot, fr, cot, gb); else {{  // (adj_pool_box)"
           + mt.group(0) + mt.group(1) + "}\n" + src[mt.end():])
    return one(src, ONE, CONTACT + ONE)
