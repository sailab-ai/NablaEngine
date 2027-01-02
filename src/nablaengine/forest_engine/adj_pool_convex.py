"""The convex part of forest_engine.adj_pool: contacts of the convex collision (g1_engine.cylccd: GJK, EPA, multicontact)
with a cylinder or a mesh. A job is one dual pass: a pair, CY_NT of its 12 pose directions, and up to 4 of its contacts,
which all read the same pass (without the pool each contact runs all 12 / CY_NT passes on its own lane).

adj_contacts calls cy_pre ahead of a batch's adj_contact_one calls: the jobs' values go to the contacts in place of their
replay, and each contact leaves its record (cot[0..3], nbar = make_frame_vjp(fr, cot + 4), a marker in cw[19]); cy_post
contracts the tangents with the records after the calls. A batch the pool has no room for (CYP_JPW jobs per world and
substep on average) runs its jobs in cy_pre, spread over the warp: the same results.

A cylinder pair's gradients are bitwise the default build's. A mesh pair's are to rounding: nvcc fuses other
multiply-adds in the jobs' kernel (with -fmad=false adj_pool_check's mesh scene is bitwise). The default build starts its
passes from the replay's record where it can, a job runs the full search."""
import re

from nablaengine.forest_engine.adj_pool import ADJ, one

PART = "convex"

# forest_engine.cylinder.CCD_COND, and a mesh (type 4, always geom 2) against anything but a plane
PAIR_T = "((t1) == 2 && (t2) == 5) || ((t1) == 5 && ((t2) == 5 || (t2) == 3)) || ((t2) == 4 && (t1) != 0)"


def pairs(m):
    """The model has a pair of this part."""
    from nablaengine.forest_engine import cylinder, model_hooks
    return bool(cylinder.ccd_pairs(m) or model_hooks.ccd_pairs(m)[0])


HEAD = r"""#define CY_PRE_R (12 / CY_NT)  // rounds of 32 jobs cy_pre keeps: a batch of 32 pairs
#define CY_COOP_T(t1, t2) (@PAIR_T@)
#define CY_COOP_PAIR(pair) ((pair) < NPAIR && CY_COOP_T(c_gtype[PG1(pair)], c_gtype[PG2(pair)]))
"""

DEFER = """    if (cot && CY_COOP_T(t1, t2)) return br;  // (the VJP: cy_post, forest_engine.adj_pool_convex)
"""

G2B = ("    if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);\n"
       "    geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);\n")
G2B_NEW = ("    if (CY_COOP_PAIR(pair)) {  // the record for cy_post (forest_engine.adj_pool_convex), marked in fg[7]\n"
           "      for (int t = 0; t < 4; t++) fg[t] = cot[t];\n"
           "      make_frame_vjp(fr, cot + 4, fg + 4);\n"
           "      fg[7] = 1.f;\n"
           "    } else {\n" + G2B + "    }\n")

SKIP = "    const unsigned skip = __ballot_sync(0xffffffffu, on && !use), mis = __ballot_sync(0xffffffffu, bad);\n"
POST_CALL = ("    if (cyp) cy_post(s, lane, use && @GATE@ && CY_COOP_PAIR(pair), pair, cw, cyt);  "
             "// (adj_pool_convex)\n")

CW = "    for (int k = 0; k < CS_N; k++) cw[k] = 0.f;\n"  # (adj_contacts' contact buffer, zeroed)
PRE_CALL = ("    // (forest_engine.adj_pool_convex) the batch's convex pairs' passes: values into cw[0..13], tangents into cyt\n"
            "    float cyt[CY_PRE_R][4][7][CY_NT];\n"
            "    const bool cyp = cy_pre(s, lane, use && @GATE@ && CY_COOP_PAIR(pair), pair, slot, cw, cyt,\n"
            "                            dbg ? -1 : c0 >> 5);\n")
REC = "  if (!rec) { rec = &lrec; rec->kind = -1; }\n"
REC_PRE = """  if (!cot && rec->kind == 3) {  // (forest_engine.adj_pool_convex) cy_pre's values: the replay's
    *dist = rec->dist;
    for (int k = 0; k < 3; k++) pos[k] = rec->pos[k];
    for (int k = 0; k < 9; k++) fr[k] = rec->fr[k];
    return 0;
  }
  if (!cot && rec->kind == -3) { rec->kind = -1; return -1; }  // (cy_pre: no contact `slot`)
"""
MINE = "use && (zone || dbg) && CY_COOP_PAIR(pair)"  # (cy_pre's and cy_post's mask, adj_pool.gate)
PRE_IF = "if (CY_COOP_PAIR(pair) && cs[13] != 0.f) {"
ONE_PRE = """@I@if (CY_COOP_PAIR(pair) && cs[13] != 0.f) {  // (forest_engine.adj_pool_convex) cy_pre's values for the replay call
@I@  crec.kind = cs[13] > 0.f ? 3 : -3;
@I@  crec.dist = cs[0];
@I@  for (int k = 0; k < 3; k++) crec.pos[k] = cs[1 + k];
@I@  for (int k = 0; k < 9; k++) crec.fr[k] = cs[4 + k];
@I@  for (int k = 0; k < 14; k++) cs[k] = 0.f;
@I@}
"""

GLOBALS = r"""// (forest_engine.adj_pool_convex) cnt: the queued jobs; base: each batch's first job and their number; job:
// (record, pair, direction group, contacts, 4 slots); res: CYP_JW words per job
struct CyPool { int* cnt; int2* base; int* job; float* res; int cap; };
__device__ CyPool g_cyp;
"""

# ahead of adj_contacts
CONTACT = r"""// adj_contact_one's geom_to_body_vjp of a deferred contact's pose cotangents gb[12] into
// cw[12..23]
__device__ __forceinline__ void ct_g2b(Adj& s, int pair, const float* gb, float* cw) {
  const int g1 = PG1(pair), g2 = PG2(pair), b1 = c_gbody[g1], b2 = c_gbody[g2];
  float fg[12];
  for (int t = 0; t < 12; t++) fg[t] = 0.f;
  if (b1) geom_to_body_vjp(s.gx[g1], s.X[b1], gb, gb + 3, fg, fg + 3);
  geom_to_body_vjp(s.gx[g2], s.X[b2], gb + 6, gb + 9, fg + 6, fg + 9);
  for (int t = 0; t < 12; t++) cw[12 + t] = fg[t];
}
#define CY_NJ (12 / CY_NT)  // jobs (direction groups) per pair
// job jj of convex pair `pair`: cyc_adj's dual pass (the full search) along pose directions CY_NT jj ..
// CY_NT jj + CY_NT - 1; per contact i < nm of the pair (slot sl[i]) its values val[i] (dist, pos, frame: the replay's
// bits; val[i][13] 1, or -1 where the pass has no contact `slot`) and tangents tan[i] (dist, pos, normal)
__device__ __noinline__ void cy_job(const float (*gx)[3], const float (*gq)[4], int pair, int jj, int nm,
                                    const int* sl, float (*val)[14], float (*tan)[7][CY_NT]) {
  const int g1 = PG1(pair), g2 = PG2(pair), t1 = CYT(c_gtype[g1]), t2 = CYT(c_gtype[g2]);
  const float *p1 = gx[g1], *p2 = gx[g2], *s1 = c_gsize + 3 * g1, *s2 = c_gsize + 3 * g2;
  float R1[9], R2[9];
  quat2mat(gq[g1], R1);
  quat2mat(gq[g2], R2);
  const int j0 = CY_NT * jj;
  DN P1[3], Q1[9], S1[3], P2[3], Q2[9], S2[3];
  cyc_geom<DN>(t1, p1, R1, s1, P1, Q1, S1);
  cyc_geom<DN>(t2, p2, R2, s2, P2, Q2, S2);
  for (int k = 0; k < CY_NT; k++) {
    const int j = j0 + k, g = j / 6, jd = j % 6;  // geom g, direction jd
    const float* R = g == 0 ? R1 : R2;
    float ea[3] = {0.f, 0.f, 0.f};
    ea[jd % 3] = 1.f;
    DN* P = g == 0 ? P1 : P2;
    DN* Q = g == 0 ? Q1 : Q2;
    if (jd < 3) DN_D(P[jd], k) = 1.f;
    else
      for (int cc = 0; cc < 3; cc++) {  // d col = e x col
        float col[3] = {R[cc], R[3 + cc], R[6 + cc]}, dc[3];
        cross(ea, col, dc);
        for (int r = 0; r < 3; r++) DN_D(Q[3 * r + cc], k) = dc[r];
      }
  }
  cycd::Sink d;
  cycd::cy_pair(cyc_cgeom<cycd::CGeom, DN>(t1, g1, P1, Q1, S1),
                cyc_cgeom<cycd::CGeom, DN>(t2, g2, P2, Q2, S2), d, nullptr, false);
  for (int i = 0; i < 4; i++) {
    int cd = -1;
    if (i < nm)
      for (int q = 0; q < d.n; q++) if (d.slot[q] == sl[i]) cd = q;
    for (int v = 0; v < 14; v++) val[i][v] = 0.f;
    for (int o = 0; o < 7; o++)
      for (int k = 0; k < CY_NT; k++) tan[i][o][k] = 0.f;
    if (i < nm) val[i][13] = cd < 0 ? -1.f : 1.f;
    if (cd < 0) continue;
    val[i][0] = d.dist[cd].v;
    for (int t = 0; t < 3; t++) val[i][1 + t] = d.pos[cd][t].v;
    for (int t = 0; t < 9; t++) val[i][4 + t] = d.fr[cd][t].v;
    for (int k = 0; k < CY_NT; k++) {
      tan[i][0][k] = DN_D(d.dist[cd], k);
      for (int t = 0; t < 3; t++) { tan[i][1 + t][k] = DN_D(d.pos[cd][t], k); tan[i][4 + t][k] = DN_D(d.nrm[cd][t], k); }
    }
  }
}
#define CYP_NBT ((MAXCON + 31) / 32)  // contact batches per substep
#define CYP_JW (4 * 14 + 4 * 7 * CY_NT)  // a job's results: the pair's contacts' values and tangents
#define CYP_JPW 24  // jobs per world and substep the pool holds on average (more: those batches run in k_adjoint)
__device__ __forceinline__ void cyp_load(int j, float (*val)[14], float (*tan)[7][CY_NT]) {
  const float* r = g_cyp.res + (size_t)j * CYP_JW;
  for (int i = 0; i < 4; i++)
    for (int v = 0; v < 14; v++) val[i][v] = __ldcs(r + 14 * i + v);
  r += 56;
  for (int i = 0; i < 4; i++)
    for (int o = 0; o < 7; o++)
      for (int k = 0; k < CY_NT; k++) tan[i][o][k] = __ldcs(r + (7 * i + o) * CY_NT + k);
}
// before the batch's adj_contact_one calls: per convex pair of the batch (mine: this lane's contact (pair,
// slot) will be replayed) its CY_NJ jobs (cy_job) over the warp, the contacts' values into their lanes' cw[0..13] (adj_contact_one's replay call takes them), the jobs' tangents kept in cyt (round r: jobs 32 r ..);
// false (cw untouched) where the batch has no such pair. cbatch: the batch's index in the pool, -1: not from the pool
__device__ __forceinline__ bool cy_pre(Adj& s, int lane, bool mine, int pair, int slot, float* cw,
                                       float (*cyt)[4][7][CY_NT], int cbatch) {
  if (!__ballot_sync(0xffffffffu, mine)) return false;  // (uniform)
  const unsigned grp = __match_any_sync(0xffffffffu, mine ? pair : -1 - lane);
  const int ld = __ffs(grp) - 1;
  const unsigned L = __ballot_sync(0xffffffffu, mine && ld == lane);
  const int nj = CY_NJ * __popc(L), u0 = __popc(L & ((1u << ld) - 1u)), ci = __popc(grp & ((1u << lane) - 1u));
  int pst = -1;  // this batch's jobs in the pool, run by k_cyp_job before k_adjoint: the first one's index
  if (g_apool_pose && cbatch >= 0) {
    const int2 bj = g_cyp.base[(size_t)s.apool_wk * CYP_NBT + cbatch];
    if (bj.x >= 0 && bj.y == nj) pst = bj.x;  // (else the pre pass saw other jobs, or the pool was full: computed here)
  }
#pragma unroll 1
  for (int r = 0; r < CY_PRE_R; r++) {
    const int i0 = 32 * r;
    if (i0 >= nj) break;  // (uniform)
    const int t = i0 + lane, u = t < nj ? t / CY_NJ : 0, jj = t - CY_NJ * u;
    int c = 0;  // the leader lane of pair u
#pragma unroll
    for (int b = 16; b; b >>= 1)
      if (__popc(L & ((1u << (c + b)) - 1u)) <= u) c += b;
    const unsigned gm = __shfl_sync(0xffffffffu, grp, c);
    const int pr = __shfl_sync(0xffffffffu, pair, c);
    int sl[4], nm = 0;
    unsigned mm = gm;
#pragma unroll
    for (int i = 0; i < 4; i++) {  // the pair's contacts in lane order (CY_SINK_MAX 4)
      const int src = mm ? __ffs(mm) - 1 : c;
      sl[i] = __shfl_sync(0xffffffffu, slot, src);
      if (mm) { nm++; mm &= mm - 1u; }
    }
    float val[4][14];
    if (t < nj) {
      if (pst >= 0) cyp_load(pst + t, val, cyt[r]);
      else cy_job(s.gx, s.gq, pr, jj, nm, sl, val, cyt[r]);
    } else {
      for (int i = 0; i < 4; i++)
        for (int v = 0; v < 14; v++) val[i][v] = 0.f;
    }
    const int sk = CY_NJ * u0 - i0;  // this lane's pair's first job
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int v = 0; v < 14; v++) {
        const float x = __shfl_sync(0xffffffffu, val[i][v], sk & 31);
        if (mine && ci == i && sk >= 0 && sk < 32) cw[v] = x;
      }
  }
  return true;
}
// after the batch's calls (mine: cy_pre's mask): each job's tangents (cyt) against its pair's contacts' records (the
// lanes whose VJP adj_contact_one deferred, marked in cw[19]), gathered into the contact lanes, their pose cotangents on
// the bodies into cw[12..23]
__device__ __forceinline__ void cy_post(Adj& s, int lane, bool mine, int pair, float* cw,
                                        const float (*cyt)[4][7][CY_NT]) {
  if (!__ballot_sync(0xffffffffu, mine)) return;  // (uniform)
  const unsigned grp = __match_any_sync(0xffffffffu, mine ? pair : -1 - lane);
  const int ld = __ffs(grp) - 1;
  const unsigned L = __ballot_sync(0xffffffffu, mine && ld == lane);
  const int nj = CY_NJ * __popc(L), u0 = __popc(L & ((1u << ld) - 1u)), ci = __popc(grp & ((1u << lane) - 1u));
  const bool mk = mine && cw[19] != 0.f;  // its VJP deferred (adj_contact_one's record)
  float gb[12];
#pragma unroll
  for (int k = 0; k < 12; k++) gb[k] = 0.f;
#pragma unroll 1
  for (int r = 0; r < CY_PRE_R; r++) {
    const int i0 = 32 * r;
    if (i0 >= nj) break;  // (uniform)
    const int t = i0 + lane, u = t < nj ? t / CY_NJ : 0;
    int c = 0;  // the leader lane of pair u
#pragma unroll
    for (int b = 16; b; b >>= 1)
      if (__popc(L & ((1u << (c + b)) - 1u)) <= u) c += b;
    const unsigned gm = __shfl_sync(0xffffffffu, grp, c);
    float out[4][CY_NT];
    unsigned mm = gm;
#pragma unroll
    for (int i = 0; i < 4; i++) {  // the pair's contacts in lane order: their records (cot, nbar)
      const int src = mm ? __ffs(mm) - 1 : c;
      const bool ok = __shfl_sync(0xffffffffu, (int)mk, src) && mm;
      float cr[7];
#pragma unroll
      for (int k = 0; k < 7; k++) cr[k] = __shfl_sync(0xffffffffu, cw[12 + k], src);
      if (mm) mm &= mm - 1u;
      const float *cot = cr, *nbar = cr + 4;
      for (int k = 0; k < CY_NT; k++) {
        if (!(t < nj && ok)) { out[i][k] = 0.f; continue; }
        float gj = cot[0] * cyt[r][i][0][k];
        for (int q = 0; q < 3; q++) gj += cot[1 + q] * cyt[r][i][1 + q][k] + nbar[q] * cyt[r][i][4 + q][k];
        out[i][k] = gj;
      }
    }
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
      for (int k = 0; k < 12; k++) {  // direction k of this lane's contact: job CY_NJ u0 + k / CY_NT, tangent k % CY_NT
        const int sk = CY_NJ * u0 + k / CY_NT - i0;
        const float x = __shfl_sync(0xffffffffu, out[i][k % CY_NT], sk & 31);
        if (mk && ci == i && sk >= 0 && sk < 32) gb[k] = x;
      }
  }
  if (mk) ct_g2b(s, pair, gb, cw);
}
"""

# with the pre pass
DEVICE = r"""// (forest_engine.adj_pool_convex)
static inline size_t cyp_bytes(size_t wk) {
  const size_t cap = wk * CYP_JPW;
  return 256 + apool_al(wk * CYP_NBT * sizeof(int2)) + apool_al(cap * 8 * sizeof(int)) + apool_al(cap * CYP_JW * sizeof(float));
}
static inline CyPool cyp_carve(char*& q, size_t wk) {
  const size_t cap = wk * CYP_JPW;
  CyPool c{};
  c.cnt = (int*)q; q += 256;
  c.base = (int2*)q; q += apool_al(wk * CYP_NBT * sizeof(int2));
  c.job = (int*)q; q += apool_al(cap * 8 * sizeof(int));
  c.res = (float*)q; q += apool_al(cap * CYP_JW * sizeof(float));
  c.cap = (int)cap;
  return c;
}
struct CypS {  // (k_cyp_job's state: the world's parameters, for the per-world geom sizes of object_size)
  const float* pw;
};
__device__ __noinline__ void cyp_run(CypS& s, int j) {
  (void)s;
  const int* J = g_cyp.job + 8 * (size_t)j;
  const int wk = J[0], pr = J[1], jj = J[2], nm = J[3];
  const int sl[4] = {J[4], J[5], J[6], J[7]};
  const float* P = g_apool_pose + (size_t)wk * NGEOMC * 7;
  float val[4][14], tan[4][7][CY_NT];
  cy_job(reinterpret_cast<const float (*)[3]>(P), reinterpret_cast<const float (*)[4]>(P + 3 * NGEOMC), pr, jj, nm, sl,
         val, tan);
  float* r = g_cyp.res + (size_t)j * CYP_JW;
  for (int i = 0; i < 4; i++)
    for (int v = 0; v < 14; v++) __stcs(r + 14 * i + v, val[i][v]);
  r += 56;
  for (int i = 0; i < 4; i++)
    for (int o = 0; o < 7; o++)
      for (int k = 0; k < CY_NT; k++) __stcs(r + (7 * i + o) * CY_NT + k, tan[i][o][k]);
}
__global__ void __launch_bounds__(64) k_cyp_job(int nsub, const float* com) {
  const int j = blockIdx.x * 64 + threadIdx.x;
  if (j >= min(*g_cyp.cnt, g_cyp.cap)) return;
  if (g_cyp.job[8 * (size_t)j] < 0) return;  // (a batch the pool had no room for)
  CypS s;
#ifdef PW_OFF
  s.pw = com + (size_t)(g_cyp.job[8 * (size_t)j] / nsub) * COM_STRIDE + PW_OFF;
#else
  (void)nsub; (void)com;
  s.pw = nullptr;
#endif
  cyp_run(s, j);
}
"""
BYTES, SET_P, SET_A, SET = "cyp_bytes(wk)", "CyPool cyp", "cyp", "  g_cyp = cyp;\n"
CARVE = """  const CyPool cyp = cyp_carve(q, wk);
  cudaMemsetAsync(cyp.cnt, 0, sizeof(int), st);
"""
JOBS = "  k_cyp_job<<<(cyp.cap + 63) / 64, 64, 0, st>>>(nsub, com);\n"
QUEUE = """    do {  // (adj_pool_convex) the batch's jobs, in cy_pre's order
      const bool mine = take && CY_COOP_PAIR(pair);  // (cy_pre's mask)
      int2* bslot = g_cyp.base + (size_t)wk * CYP_NBT + (c0 >> 5);
      if (!__ballot_sync(0xffffffffu, mine)) {
        if (lane == 0) *bslot = make_int2(-1, 0);
        break;
      }
      const unsigned grp = __match_any_sync(0xffffffffu, mine ? pair : -1 - lane);
      const int ld = __ffs(grp) - 1;
      const unsigned L = __ballot_sync(0xffffffffu, mine && ld == lane);
      const int nj = CY_NJ * __popc(L);
      int st = 0;
      if (lane == 0) {
        st = atomicAdd(g_cyp.cnt, nj);
        *bslot = make_int2(st + nj > g_cyp.cap ? -2 : st, nj);
      }
      st = __shfl_sync(0xffffffffu, st, 0);
      if (st + nj > g_cyp.cap) {  // no room: k_adjoint runs these; the slots left below the capacity hold no job
        for (int t = st + lane; t < min(st + nj, g_cyp.cap); t += 32) g_cyp.job[8 * (size_t)t] = -1;
        break;
      }
      for (int i0 = 0; i0 < nj; i0 += 32) {  // (uniform) the jobs in cy_pre's order
        const int t = i0 + lane, u = t < nj ? t / CY_NJ : 0, jj = t - CY_NJ * u;
        int cl = 0;  // the leader lane of pair u
#pragma unroll
        for (int b = 16; b; b >>= 1)
          if (__popc(L & ((1u << (cl + b)) - 1u)) <= u) cl += b;
        const unsigned gm = __shfl_sync(0xffffffffu, grp, cl);
        const int pr = __shfl_sync(0xffffffffu, pair, cl);
        int sl[4], nm = 0;
        unsigned mm = gm;
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const int src = mm ? __ffs(mm) - 1 : cl;
          sl[i] = __shfl_sync(0xffffffffu, slot, src);
          if (mm) { nm++; mm &= mm - 1u; }
        }
        if (t < nj) {
          int* J = g_cyp.job + 8 * (size_t)(st + t);
          J[0] = wk; J[1] = pr; J[2] = jj; J[3] = nm;
          for (int i = 0; i < 4; i++) J[4 + i] = sl[i];
        }
      }
    } while (0);
"""

CY_ANCHOR = ("    if (cyc_adj(CYT(t1), p1, q1, sz1, CYT(t2), p2, q2, sz2, slot, cot, gb, dist, pos, fr, crec) < 0) "
             "return -1;\n")
CYC_FN = ("// the forward's contact `slot` of a convex pair with a cylinder (dist, pos, fr: its bits) and, with cot, its "
          "VJP")


def apply(src, m):
    """adj_contacts with cy_pre and cy_post around the batch's calls."""
    from nablaengine.g1_engine import cylccd
    if int(cylccd.ccd_nt()) < 2:
        raise ValueError("$DK_ADJ_POOL's convex part needs DK_CCD_NT >= 2 (dual passes of several directions)")
    src = one(src, CY_ANCHOR, DEFER + CY_ANCHOR)
    src = one(src, REC, REC + REC_PRE)
    mt = re.search(r"\n( *)(const int br = (?:agp \? agp_br : )?adj_pair_geom(_aux)?\(pair, slot, [^\n]*&crec\);)", src)
    if mt is None or src.count(mt.group(2)) != 1:
        raise RuntimeError("adj_pool_convex: no single replay call in adj_contact_one")
    src = src[:mt.start() + 1] + ONE_PRE.replace("@I@", mt.group(1)) + src[mt.start() + 1:]
    src = one(src, CW, CW + PRE_CALL)
    src = one(src, G2B, G2B_NEW)
    src = one(src, SKIP, POST_CALL + SKIP)
    src = one(src, CYC_FN, HEAD.replace("@PAIR_T@", PAIR_T) + CYC_FN)
    return one(src, ADJ, CONTACT + ADJ)
