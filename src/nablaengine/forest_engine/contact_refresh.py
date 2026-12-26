"""Opt-in simplified collision: run the collision only every k-th substep ($DK_CONTACT_REFRESH=k; default 1: the
text unchanged, results bitwise the default build). Forest engine, split forward (k_pre / k_post) and fused k_substep."""
import os
import re

VAR = "DK_CONTACT_REFRESH"
CR_W = 15


def k():
    """$DK_CONTACT_REFRESH as an int >= 1 (default 1: the default build)."""
    v = (os.environ.get(VAR) or "1").strip()
    if not v.isdigit() or not 1 <= int(v) <= 64:
        raise ValueError(f"${VAR}={v!r}: an integer 1 .. 64 (1: collision every substep, the default)")
    return int(v)


def enabled():
    return k() > 1


def tape_fields():
    """tape._table's extra fields (after the contact table) of a refresh build; () otherwise."""
    if not enabled():
        return ()
    return (("cfz", "OFF_CFZ", lambda nq, nv, ntri, nc, nef: 1 + CR_W * nc),)


def check(m, terrain=None, noslip=False, contact_grad=False, defer=False):
    if not enabled():
        return
    bad = [n for n, v in (("terrain", terrain is not None), ("noslip", noslip), ("contact_grad", contact_grad),
                          ("deferred convex pairs (DK_DEFER_BOX)", defer), ("more than 64 dofs", m.nv > 64)) if v]
    if bad:
        raise ValueError(f"${VAR}={k()}: not with {', '.join(bad)} (not implemented)")


DEVICE = r"""
#define DK_CONTACT_REFRESH @K@  // (forest_engine.contact_refresh) collision every k-th substep
#define CR_W @W@
#define CR_FROZEN(s) ((s).csub % DK_CONTACT_REFRESH != 0)
// a frozen contact's distance and position from the geoms' poses: a_i = x_i + R_i l_i, d = n . (a2 - a1),
// pos = (a1 + a2) / 2 (explicit roundings: the adjoint's replay is bitwise the forward's)
__device__ __forceinline__ void cr_geom(const float* l, const float* n, const float* x1, const float* q1,
                                        const float* x2, const float* q2, float* d, float* pos, float* y1, float* y2) {
  qrot_rn(q1, l, y1);
  qrot_rn(q2, l + 3, y2);
  float a1[3], a2[3];
  for (int t = 0; t < 3; t++) { a1[t] = RADD(x1[t], y1[t]); a2[t] = RADD(x2[t], y2[t]); }
  const float e0 = RSUB(a2[0], a1[0]), e1 = RSUB(a2[1], a1[1]), e2 = RSUB(a2[2], a1[2]);
  *d = RFMA(n[2], e2, RFMA(n[1], e1, RMUL(n[0], e0)));
  for (int t = 0; t < 3; t++) pos[t] = RMUL(0.5f, RADD(a1[t], a2[t]));
}
// substep_pre on a frozen substep: the contacts' distances and positions (the table and the frames are kept)
template <class S>
__device__ void cr_frozen(S& s, int lane) {
  const int ncon = min(s.ncon, MAXCON);
  for (int c = lane; c < ncon; c += 32) {
    const int pr = s.con_pair[c], g1 = PG1(pr), g2 = PG2(pr);
    float d, pos[3], y1[3], y2[3];
    cr_geom(s.con_lp[c], s.con_frame[c], s.gx[g1], s.gq[g1], s.gx[g2], s.gq[g2], &d, pos, y1, y2);
    s.con_dist[c] = d;
    for (int t = 0; t < 3; t++) s.con_pos[c][t] = pos[t];
  }
  __syncwarp();
}
// substep_pre on a refresh substep, after the collision: the witness points in the geoms' local frames
template <class S>
__device__ void cr_record(S& s, int lane) {
  const int ncon = min(s.ncon, MAXCON);
  for (int c = lane; c < ncon; c += 32) {
    const int pr = s.con_pair[c], g1 = PG1(pr), g2 = PG2(pr);
    const float d = s.con_dist[c];
    float a1[3], a2[3];
    for (int t = 0; t < 3; t++) {
      const float h = 0.5f * d * s.con_frame[c][t];
      a1[t] = s.con_pos[c][t] - h - s.gx[g1][t];
      a2[t] = s.con_pos[c][t] + h - s.gx[g2][t];
    }
    qrot_inv(s.gq[g1], a1, s.con_lp[c]);
    qrot_inv(s.gq[g2], a2, s.con_lp[c] + 3);
  }
  __syncwarp();
}
// tape: a frozen substep's marker (1) and per contact l_1, l_2, the frame; a refresh substep's marker 0
template <class S>
__device__ void cr_tape(S& s, float* rec, int lane) {
  const bool fz = CR_FROZEN(s);
  if (lane == 0) __stcs(rec + OFF_CFZ, fz ? 1.f : 0.f);
  if (!fz) return;
  const int ncon = min(s.ncon, MAXCON);
  for (int c = lane; c < ncon; c += 32) {
    float* o = rec + OFF_CFZ + 1 + CR_W * c;
    for (int t = 0; t < 6; t++) __stcs(o + t, s.con_lp[c][t]);
    for (int t = 0; t < 9; t++) __stcs(o + 6 + t, s.con_frame[c][t]);
  }
}
"""

ADJ_DEVICE = r"""
// (contact_refresh) the adjoint of a frozen contact. Forward on a frozen substep: a_i = x_i + R_i l_i,
// d = n . (a2 - a1), pos = (a1 + a2) / 2 with l_1, l_2 and the frame fr (row 0: n) those of the last refresh. With the
// cotangent cot = (d bar, p bar, frame bar): x bar_2 = d bar n + p bar / 2, x bar_1 = -d bar n + p bar / 2,
// t bar_i = y_i x x bar_i (y_i = R_i l_i) onto the geoms' poses (gb), and into the contact's accumulator acc
// (s.cra[c]: l bar_1, l bar_2, frame bar) l bar_i += R_i' x bar_i, frame bar += cot's frame bar, n bar += d bar (a2 - a1),
// handed to the refresh substep's collision VJP (cr_pre / cr_post)
__device__ __forceinline__ int cr_replay(const float* fz, const float* x1, const float* q1, const float* x2,
                                         const float* q2, float* d, float* pos, float* fr, float* nu, const float* cot,
                                         float* gb, float* acc = nullptr) {
  float y1[3], y2[3];
  for (int t = 0; t < 9; t++) fr[t] = fz[6 + t];
  cr_geom(fz, fr, x1, q1, x2, q2, d, pos, y1, y2);
  *nu = 1.f;
  if (cot) {
    float xb1[3], xb2[3], e[3], l[3];
    for (int t = 0; t < 3; t++) {
      xb2[t] = cot[0] * fr[t] + 0.5f * cot[1 + t];
      xb1[t] = -cot[0] * fr[t] + 0.5f * cot[1 + t];
      e[t] = (x2[t] + y2[t]) - (x1[t] + y1[t]);
    }
    for (int t = 0; t < 3; t++) { gb[t] = xb1[t]; gb[6 + t] = xb2[t]; }
    cross(y1, xb1, gb + 3);
    cross(y2, xb2, gb + 9);
    if (acc) {
      qrot_inv(q1, xb1, l);
      for (int t = 0; t < 3; t++) acc[t] += l[t];
      qrot_inv(q2, xb2, l);
      for (int t = 0; t < 3; t++) acc[3 + t] += l[t];
      for (int t = 0; t < 9; t++) acc[6 + t] += cot[4 + t];
      for (int t = 0; t < 3; t++) acc[6 + t] += cot[0] * e[t];
    }
  }
  return 0;
}
// a refresh substep's contact c with cotangents from the frozen substeps after it (acc nonzero)
template <class A>
__device__ __forceinline__ bool cr_pending(const A& s, int c) {
  if (s.fz || c >= MAXCON) return false;
  bool any = false;
  for (int t = 0; t < CR_W; t++) any |= s.cra[c][t] != 0.f;
  return any;
}
// the refresh's l_1 = R_1' (pos - d n / 2 - x_1), l_2 = R_2' (pos + d n / 2 - x_2) and its frame: acc's cotangents onto
// the collision's (d, pos, frame) cotangent cot (before the primitive's VJP, cr_pre) and onto the geoms' poses
// (after it, cr_post: x bar_i -= w_i, t bar_i += w_i x v_i, w_i = R_i l bar_i, v_i = a_i - x_i); cr_post clears acc
__device__ __forceinline__ void cr_pre(const float* acc, float d, const float* fr, const float* q1, const float* q2,
                                       float* cot) {
  float w1[3], w2[3];
  qrot(q1, acc, w1);
  qrot(q2, acc + 3, w2);
  float dw[3];
  for (int t = 0; t < 3; t++) { dw[t] = w2[t] - w1[t]; cot[1 + t] += w1[t] + w2[t]; }
  cot[0] += 0.5f * dot3(fr, dw);
  for (int t = 0; t < 9; t++) cot[4 + t] += acc[6 + t];
  for (int t = 0; t < 3; t++) cot[4 + t] += 0.5f * d * dw[t];
}
__device__ __forceinline__ void cr_post(float* acc, float d, const float* pos, const float* fr, const float* x1,
                                        const float* q1, const float* x2, const float* q2, float* gb) {
  float w1[3], w2[3], v1[3], v2[3], t1[3], t2[3];
  qrot(q1, acc, w1);
  qrot(q2, acc + 3, w2);
  for (int t = 0; t < 3; t++) {
    v1[t] = pos[t] - 0.5f * d * fr[t] - x1[t];
    v2[t] = pos[t] + 0.5f * d * fr[t] - x2[t];
  }
  cross(w1, v1, t1);
  cross(w2, v2, t2);
  for (int t = 0; t < 3; t++) {
    gb[t] -= w1[t]; gb[6 + t] -= w2[t]; gb[3 + t] += t1[t]; gb[9 + t] += t2[t];
  }
  for (int t = 0; t < CR_W; t++) acc[t] = 0.f;
}
"""


def _rep(src, a, b, what, count=1):
    n = src.count(a)
    if n != count:
        raise RuntimeError(f"forest_engine.contact_refresh: anchor {what!r} found {n} times (expected {count})")
    return src.replace(a, b)


def apply(src, m=None):
    """adjoint.cuda_source's text with the refresh edits where k() > 1; 1: src."""
    if not enabled():
        return src
    dev = DEVICE.replace("@K@", str(k())).replace("@W@", str(CR_W))
    a = "// a fixture's placement from its 7 com words (translation, quaternion; an all-zero quaternion: identity)\n"
    src = _rep(src, a, dev + a, "fix_load comment")
    src = _rep(src, "struct Sim {\n  float Q[NB][4], X[NB][3];  // body poses\n",
               "struct Sim {\n  float con_lp[MAXCON][6];  // (contact_refresh) witness points, geom frames\n"
               "  int csub;  // (contact_refresh) the substep's index in the call\n"
               "  float Q[NB][4], X[NB][3];  // body poses\n", "struct Sim")
    src = _rep(src, "struct Hand {\n  float M[NTRI], qsm[NV], qacc0[NV];\n",
               "struct Hand {\n  float con_lp[MAXCON][6];  // (contact_refresh)\n"
               "  unsigned char fz_slot[MAXCON];  // (contact_refresh) the contacts' slots, for frozen substeps\n"
               "  float M[NTRI], qsm[NV], qacc0[NV];\n", "struct Hand")
    src = _rep(src, "struct SimP {  // substep_pre: smooth dynamics, qacc_smooth, collision, contact Jacobians (into Hand), "
                    "rows (into Hand)\n",
               "struct SimP {  // substep_pre: smooth dynamics, qacc_smooth, collision, contact Jacobians (into Hand), "
               "rows (into Hand)\n  float (*con_lp)[6];  // (contact_refresh) in Hand\n  int csub;\n", "struct SimP")
    src = _rep(src, "    if (PHASE != 2) {  // (PHASE 2: the caller loaded the collision's contacts)\n",
               "    if (PHASE != 2 && !CR_FROZEN(s)) {  // (PHASE 2: the caller loaded the collision's contacts; "
               "contact_refresh: a frozen substep keeps them)\n", "ncon reset")
    src = _rep(src, "  geom_poses(s, lane);\n  __syncwarp();\n  SUBPROF(26);\n",
               "  geom_poses(s, lane);\n  __syncwarp();\n  SUBPROF(26);\n"
               "  if (CR_FROZEN(s)) cr_frozen(s, lane); else {  // (contact_refresh)\n", "collision start")
    src = _rep(src, "#undef FN\n  }\n  __syncwarp();\n  if constexpr (PHASE == 1) return;",
               "#undef FN\n  }\n  __syncwarp();\n  cr_record(s, lane);\n  }  // (contact_refresh)\n"
               "  if constexpr (PHASE == 1) return;", "collision end")
    a = "      __stcs(rec + OFF_CON + i, __uint_as_float(e));\n    }\n"
    src = _rep(src, a, a + "  if (rec) cr_tape(s, rec, lane);  // (contact_refresh)\n", "tape contact table")
    src = _rep(src, "  unsigned con[MAXCON];  // the record's contact table: pair | slot << 16\n",
               "  unsigned con[MAXCON];  // the record's contact table: pair | slot << 16\n"
               "  const float* fz;  // (contact_refresh) a frozen record's l_1, l_2, frame per contact; null: refresh\n"
               "  float cra[MAXCON][CR_W];  // (contact_refresh) per contact: l bar_1, l bar_2, frame bar of the frozen "
               "substeps after the record\n", "Adj con")
    a = "  for (int i = lane; i < MAXCON; i += 32) s.con[i] = __float_as_uint(__ldcs(rec + OFF_CON + i));\n"
    src = _rep(src, a, a + "  if (lane == 0) s.fz = __ldcs(rec + OFF_CFZ) != 0.f ? rec + OFF_CFZ + 1 : nullptr;  "
                           "// (contact_refresh)\n", "Adj record load")
    a = "  adj_init(s, lane);\n  for (int i = lane; i < NQ; i += 32) s.qbar[i] = gq_out[(size_t)w * NQ + i];\n"
    src = _rep(src, a, a + "  for (int i = lane; i < MAXCON * CR_W; i += 32) (&s.cra[0][0])[i] = 0.f;  "
                           "// (contact_refresh)\n", "k_adjoint init")
    a = "__device__ __forceinline__ float adj_contact_one(Adj& s, int c, int pair, int slot, unsigned zone, float* cs,\n"
    src = _rep(src, a, ADJ_DEVICE + a, "adj_contact_one")
    src = _rep(src, "  const int br = adj_pair_geom(pair, slot, s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr",
               "  const int br = s.fz ? cr_replay(s.fz + CR_W * c, s.gx[g1], s.gq[g1], s.gx[g2], s.gq[g2], &d, p, fr, "
               "&nu, nullptr, nullptr) : adj_pair_geom(pair, slot, s.gx, s.gq, &d, p, fr, &nu, nullptr, nullptr",
               "replay")
    a = "  if (zone) {  // the primitive's VJP (it replays again) and the geoms' pose cotangents on their bodies\n"
    src = _rep(src, a, "  const bool crp = cr_pending(s, c);  // (contact_refresh)\n"
                       "  if (zone || crp) {  // the primitive's VJP (it replays again) and the geoms' pose cotangents "
                       "on their bodies\n", "VJP gate")
    pat = re.compile(r"    adj_pair_geom\(pair, slot, s\.gx, s\.gq, &d2, p2, fr2, &nu2, cot, gb[^;]*\);\n")
    hits = pat.findall(src)
    if len(hits) != 1:
        raise RuntimeError(f"forest_engine.contact_refresh: the VJP replay found {len(hits)} times")
    call = hits[0]
    src = src.replace(call,
                      "    if (s.fz) cr_replay(s.fz + CR_W * c, s.gx[g1], s.gq[g1], s.gx[g2], s.gq[g2], &d2, p2, fr2, &nu2, "
                      "cot, gb, s.cra[c]);  // (contact_refresh)\n    else {\n"
                      "    if (crp) cr_pre(s.cra[c], d, fr, s.gq[g1], s.gq[g2], cot);\n" + call +
                      "    if (crp) cr_post(s.cra[c], d, p, fr, s.gx[g1], s.gq[g1], s.gx[g2], s.gq[g2], gb);\n    }\n")
    a = "    if (use && (zone || dbg)) {"
    src = _rep(src, a, "    const bool crp_ = use && cr_pending(s, c);  // (contact_refresh)\n"
                       "    if (use && (zone || dbg || crp_)) {", "contact gate")
    src = _rep(src, "      if (zone) cb = c_gbody[PG1(pair)]", "      if (zone || crp_) cb = c_gbody[PG1(pair)]", "cb")
    src = _rep(src, "      bad = !(adj_contact_one(s, c, pair, slot, zone, cw, dbg) < 0.f);\n",
               "      bad = !(adj_contact_one(s, c, pair, slot, zone, cw, dbg) < 0.f) && !s.fz;  // (contact_refresh)\n",
               "replay mismatch test")
    return src


def host(text):
    """host.KERNEL with the substep index and, on frozen substeps of the split forward, the kept contact table."""
    if not enabled():
        return text
    text = _rep(text, "    if (lane == 0) s.oforce = k == nsub - 1 ? s.con_fo : nullptr;  // the contact forces of the "
                      "last substep\n",
                "    if (lane == 0) { s.oforce = k == nsub - 1 ? s.con_fo : nullptr; s.csub = k; }  // (contact_refresh: "
                "csub)\n", "k_substep loop")
    a = "    s.efc_kind = g.efc_kind; s.efc_a = g.efc_a; s.efc_b = g.efc_b; s.efc_D = g.efc_D; s.efc_aref = g.efc_aref;\n"
    text = _rep(text, a, a + "    s.con_lp = g.con_lp; s.csub = k;  // (contact_refresh)\n", "pre_world pointers")
    a = "  if (DK_PRE2W) __syncthreads(); else __syncwarp();\n#if CV_DEFER\n"
    text = _rep(text, a,
                "  if (DK_PRE2W) __syncthreads(); else __syncwarp();\n"
                "  if (threadIdx.x < 32 && k % DK_CONTACT_REFRESH != 0) {  // (contact_refresh) the kept table\n"
                "    const int n = min(g.ncon, MAXCON);\n"
                "    for (int c = lane; c < n; c += 32) {\n"
                "      s.con_pair[c] = g.con_pair[c]; s.con_slot[c] = g.fz_slot[c]; s.con_dim[c] = g.con_dim[c];\n"
                "      s.con_mu[c] = g.con_mu[c];\n"
                "    }\n"
                "    if (lane == 0) { s.ncon = g.ncon; s.min_nu_bits = g.min_nu_bits; }\n"
                "  }\n"
                "  if (DK_PRE2W) __syncthreads(); else __syncwarp();\n#if CV_DEFER\n", "pre_world load")
    a = "    g.con_nrow[c] = s.con_nrow[c]; g.con_nd[c] = s.con_nd[c]; g.con_mu[c] = s.con_mu[c];\n"
    text = _rep(text, a, a + "    g.fz_slot[c] = s.con_slot[c];  // (contact_refresh)\n", "pre_world store")
    return text
