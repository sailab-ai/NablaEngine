"""Who touches what in the contact table: per contact the two geoms and bodies, the robot's geom and one target code
for what the robot (or an object) touches, the same code for terrain elements, object slots and primitive-pool
primitives; and contact_matrix, the normal force summed per (robot geom group, target group), averaged over the
substeps of a contact_forces="substeps" table."""
import numpy as np

POOL_E0 = 0x10000


def pair_ids(m, foot_pairs=(), terrain=None, params=None):
    """(npair + terrain pairs, 6) int64 per contact pair id: geom 1, geom 2 (engine order), body 1, body 2, robot
    geom, static target (POOL_E0 + slot for a pool primitive; -1 otherwise, and for the terrain's virtual pairs, whose
    target is the table's element word)."""
    from nablaengine.g1_engine.contact_forces import pair_geoms
    pg = pair_geoms(m, foot_pairs, terrain)
    slot = {}
    if params and "object_pool" in getattr(params, "fields", ()):
        from nablaengine.forest_engine import object_pool
        slot = {g: k for k, g in enumerate(object_pool.pool_ids(m, params))}
    other = {int(m.geom_bodyid[g]) for g in slot}
    out = np.full((len(pg), 6), -1, np.int64)
    for p, (g1, g2) in enumerate(pg):
        b1 = int(m.geom_bodyid[g1]) if g1 >= 0 else -1
        b2 = int(m.geom_bodyid[g2]) if g2 >= 0 else -1
        robot = [g for g, b in ((g2, b2), (g1, b1)) if g >= 0 and b > 0 and b not in other]
        pool = [g for g in (g1, g2) if g in slot]
        out[p] = (g1, g2, b1, b2, robot[0] if robot else -1, POOL_E0 + slot[pool[0]] if pool else -1)
    return out


def annotate(out, ids, npair):
    """Add geom, body, robot_geom, other_geom and target to a decoded contact table (out: contact_table's dict with
    an integer pair, NumPy, JAX or torch; ids: pair_ids(); npair: the model's pair count)."""
    pair = out["pair"]
    xp, asarr = _xp(pair)
    tab = asarr(ids.astype(np.int32), pair)
    valid = pair >= 0
    row = tab[xp.where(valid, pair, 0)]
    neg = xp.full_like(pair, -1)
    g1, g2, b1, b2, rg, tg = (xp.where(valid, row[..., j], neg) for j in range(6))
    if "element" in out:
        el = out["element"]
        el = el.to(pair.dtype) if hasattr(el, "to") else el.astype(pair.dtype)
        tg = xp.where(valid & (pair >= npair), el, tg)
    og = xp.where(rg == g1, g2, g1)
    og = xp.where(valid & (rg >= 0), og, neg)
    out["geom"], out["body"] = xp.stack([g1, g2], -1), xp.stack([b1, b2], -1)
    out["robot_geom"], out["other_geom"], out["target"] = rg, og, tg
    return out


def contact_matrix(table, rows, cols, ngeom):
    """The normal force summed per (row, col): rows, a list of robot-geom id lists (a body part each), cols, a list of
    target-code lists (an element / slot / primitive group each). table: contact_table's dict (with robot_geom and
    target). Returns (B, len(rows), len(cols)); a "substeps" table's per-substep sums are averaged over the substeps
    (the control step's mean force). Differentiable through force_normal (contact_grad builds). A contact counts in
    every column whose list holds its target and in the row of its robot geom (a geom in two rows counts in both)."""
    fn, rg, tg, valid = table["force_normal"], table["robot_geom"], table["target"], table["valid"]
    xp, asarr = _xp(fn)
    R = np.zeros((ngeom + 1, len(rows)), np.float32)
    for r, gs in enumerate(rows):
        for g in gs:
            R[int(g) + 1, r] = 1.0
    codes = sorted({int(t) for ts in cols for t in ts})
    C = np.zeros((len(codes), len(cols)), np.float32)
    for c, ts in enumerate(cols):
        for t in ts:
            C[codes.index(int(t)), c] = 1.0
    oh_r = asarr(R, fn)[xp.where(valid, rg + 1, 0)]
    hit = tg[..., None] == asarr(np.asarray(codes, np.int32), tg)
    oh_c = xp.matmul(xp.where(hit, asarr(np.float32(1), fn), asarr(np.float32(0), fn)), asarr(C, fn))
    f = xp.where(valid, fn, asarr(np.float32(0), fn))
    m = xp.einsum("...c,...cr,...ck->...rk", f, oh_r, oh_c)
    return m.mean(1) if fn.ndim == 3 else m


def pad_forces(table, pads, ngeom, rot=None):
    """The contact force on each pad (a tactile surface: a list of geom ids), summed over its contacts: (B, npad, 3),
    world coordinates, or the pad's frame with rot (B, npad, 3, 3): world-from-pad rotations, e.g. the pad geoms'
    xmat; then [..., 0:3] are the force along the pad frame's axes (a sphere pad: choose the frame; the normal and
    the two shear components follow from it). A contact adds +force where a pad holds the pair's second geom
    (table["geom"][..., 1], the force words' geom), -force where it holds the first; a "substeps" table's sums are
    averaged over the substeps. Differentiable through the force words (contact_grad builds)."""
    fo, g, valid = table["force"], table["geom"], table["valid"]
    xp, asarr = _xp(fo)
    P = np.zeros((ngeom + 1, len(pads)), np.float32)
    for k, gs in enumerate(pads):
        for gg in gs:
            P[int(gg) + 1, k] = 1.0
    Pd = asarr(P, fo)
    w = Pd[xp.where(valid, g[..., 1] + 1, 0)] - Pd[xp.where(valid, g[..., 0] + 1, 0)]
    f = xp.where(valid[..., None], fo, asarr(np.float32(0), fo))
    out = xp.einsum("...cd,...ck->...kd", f, w)
    if fo.ndim == 4:
        out = out.mean(1)
    if rot is not None:
        out = xp.einsum("...kji,...kj->...ki", rot, out)
    return out


def _xp(x):
    mod = type(x).__module__
    if mod.startswith("torch"):
        import torch
        return torch, lambda a, like: torch.as_tensor(a, device=like.device)
    if mod.startswith("jax"):
        import jax.numpy as jnp
        return jnp, lambda a, like: jnp.asarray(a)
    return np, lambda a, like: np.asarray(a)
