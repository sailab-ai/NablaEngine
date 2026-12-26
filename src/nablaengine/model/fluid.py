"""MuJoCo's fluid models (opt.density, opt.viscosity, opt.wind): the inertia-box model and the ellipsoid model."""
import mujoco
import numpy as np

MINVAL = 1e-15


def active(m):
    """Whether model m has fluid forces (density, viscosity or wind non-zero, or linear drag coefficients LINEAR)."""
    return bool(m.opt.density != 0 or m.opt.viscosity != 0 or np.any(m.opt.wind) or has_linear(m))


def medium(m):
    """The fluid options of m as a dict (density, viscosity, wind)."""
    return dict(density=float(m.opt.density), viscosity=float(m.opt.viscosity), wind=[float(x) for x in m.opt.wind])


def boxes(m, mass=None, inertia=None):
    """(nbody, 3) float64 equivalent-box sides of the bodies of m (0 for the world and bodies without mass), as MuJoCo
    computes them (side_i = sqrt(max(MINVAL, I_j + I_k - I_i) 6 / mass)); mass / inertia: other (nbody,) / (nbody, 3)
    values than the model's."""
    mass = np.asarray(m.body_mass if mass is None else mass, np.float64)
    inertia = np.asarray(m.body_inertia if inertia is None else inertia, np.float64)
    out = np.zeros((len(mass), 3))
    ok = mass >= MINVAL
    ok[0] = False
    i0, i1, i2 = inertia[ok, 0], inertia[ok, 1], inertia[ok, 2]
    scl = 6.0 / mass[ok]
    out[ok, 0] = np.sqrt(np.maximum(MINVAL, i1 + i2 - i0) * scl)
    out[ok, 1] = np.sqrt(np.maximum(MINVAL, i0 + i2 - i1) * scl)
    out[ok, 2] = np.sqrt(np.maximum(MINVAL, i0 + i1 - i2) * scl)
    return out


def geom_extent(m, b):
    """The diameter of the sphere around body b's inertial origin that holds its geoms' bounding spheres (0 without
    geoms)."""
    n, a = int(m.body_geomnum[b]), int(m.body_geomadr[b])
    if n == 0:
        return 0.0
    d = np.linalg.norm(m.geom_pos[a:a + n] - m.body_ipos[b], axis=1) + m.geom_rbound[a:a + n]
    return float(2.0 * d.max())


def oversized(m, factor=2.0):
    """[(body name, box sides, geometry extent, whose)] of the bodies whose largest equivalent-box side exceeds factor
    times their geometry's extent (geom_extent; a body without geoms is compared with its nearest ancestor with geoms,
    whose = that body's name), largest ratio first: the bodies whose fluid drag their inertia, not their shape,
    sets."""
    bx = boxes(m)
    ell = ellipsoid_bodies(m)
    out = []
    for b in range(1, m.nbody):
        if not bx[b].any() or ell[b]:
            continue
        k = b
        while k > 0 and m.body_geomnum[k] == 0:
            k = int(m.body_parentid[k])
        ext = geom_extent(m, k) if k > 0 else 0.0
        if ext > 0 and bx[b].max() > factor * ext:
            out.append((m.body(b).name, bx[b], ext, m.body(k).name))
    out.sort(key=lambda r: -r[1].max() / r[2])
    return out


def describe_oversized(m, factor=2.0, n=6):
    """A short text of oversized(m, factor) (None when there are none)."""
    big = oversized(m, factor)
    if not big:
        return None
    items = [f"{name} {np.round(bx, 2).tolist()} m vs {ext:.2g} m" + ("" if whose == name else f" ({whose}'s geoms)")
             for name, bx, ext, whose in big[:n]]
    return f"{len(big)} bodies: " + "; ".join(items) + (" ..." if len(big) > n else "")


NUMERIC = "nablaengine_fluid_boxes"
BOX_W = 11
ELL_NUMERIC = "nablaengine_fluid_ellipsoids"
ELL_W = 23
LINEAR = "nablaengine_fluid_linear"
LINEAR_W = 6


def has_linear(m):
    """Whether model m sets linear drag coefficients (LINEAR)."""
    return any(m.numeric(i).name == LINEAR or m.numeric(i).name.startswith(LINEAR + "_") for i in range(m.nnumeric))


def linear_entries(m):
    """(default (LINEAR_W,) or None, {body id: (LINEAR_W,)}) of model m's LINEAR numerics (body frame)."""
    default, per = None, {}
    for i in range(m.nnumeric):
        name = m.numeric(i).name
        if name != LINEAR and not name.startswith(LINEAR + "_"):
            continue
        adr, n = int(m.numeric_adr[i]), int(m.numeric_size[i])
        v = np.array(m.numeric_data[adr:adr + n], np.float64)
        if n != LINEAR_W or not (np.isfinite(v).all() and (v >= 0).all()):
            raise ValueError(f"custom numeric {name}: {LINEAR_W} finite values >= 0 (body frame: force x y z, torque "
                             f"x y z), got {v.tolist()}")
        if name == LINEAR:
            default = v
            continue
        b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, name[len(LINEAR) + 1:])
        if b <= 0:
            raise ValueError(f"custom numeric {name}: no body {name[len(LINEAR) + 1:]!r}")
        per[b] = v
    return default, per


def linear_box(m, t):
    """((n, LINEAR_W) box-frame linear coefficients of the box table rows t, (n,) bool: the row has coefficients), or
    None without LINEAR numerics."""
    if not has_linear(m):
        return None
    default, per = linear_entries(m)
    bad = sorted(set(per) - {int(b) for b in t[:, 0]})
    if bad:
        raise ValueError(f"{LINEAR}: bodies without an inertia box (no mass, or the ellipsoid model): "
                         f"{[m.body(b).name for b in bad]}")
    out, has = np.zeros((len(t), LINEAR_W)), np.zeros(len(t), bool)
    for k, row in enumerate(t):
        c = per.get(int(row[0]), default)
        if c is None:
            continue
        Rq = np.zeros(9)
        mujoco.mju_quat2Mat(Rq, row[4:8] / np.linalg.norm(row[4:8]))
        Rq = Rq.reshape(3, 3)
        Rr = np.round(Rq)
        if np.abs(Rq - Rr).max() < 1e-6 and (np.abs(Rr).sum(0) == 1).all() and (np.abs(Rr).sum(1) == 1).all():
            Rq = Rr
        for j, cc in ((0, c[:3]), (3, c[3:])):
            if (cc == cc[0]).all():
                out[k, j:j + 3] = cc
                continue
            C = Rq.T @ np.diag(cc) @ Rq
            off = C - np.diag(np.diag(C))
            if np.abs(off).max() > 1e-6 * max(np.abs(cc).max(), 1e-30):
                raise ValueError(f"{LINEAR} of body {m.body(int(row[0])).name}: not diagonal in its inertia box's "
                                 f"frame (box axes not along the body axes; give equal coefficients or align the "
                                 f"inertial frame)")
            out[k, j:j + 3] = np.diag(C)
        has[k] = True
    return out, has


def ellipsoid_bodies(m):
    """(nbody,) bool: the bodies MuJoCo applies the ellipsoid model to (mass >= MINVAL and a geom with
    geom_fluid[:, 0] > 0); their inertia boxes are not applied."""
    out = np.zeros(m.nbody, bool)
    for g in np.flatnonzero(m.geom_fluid[:, 0] > 0):
        b = int(m.geom_bodyid[g])
        out[b] = b > 0 and m.body_mass[b] >= MINVAL
    return out


def semiaxes(m, g):
    """Geom g's semi-axes in MuJoCo's ellipsoid fluid model (sphere r: r r r; capsule r, l: r r l+r; cylinder r, l:
    r r l; other types: the size)."""
    s, t = np.asarray(m.geom_size[g], np.float64), int(m.geom_type[g])
    if t == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return np.array([s[0]] * 3)
    if t == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        return np.array([s[0], s[0], s[1] + s[0]])
    if t == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        return np.array([s[0], s[0], s[1]])
    return s.copy()


def _numeric(m, name, width):
    i = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, name)
    if i < 0:
        return None
    adr, n = int(m.numeric_adr[i]), int(m.numeric_size[i])
    if n % width:
        raise ValueError(f"custom numeric {name}: size {n}, not a multiple of {width}")
    t = np.array(m.numeric_data[adr:adr + n], np.float64).reshape(-1, width)
    b = t[:, 0]
    if not (np.isfinite(t).all() and (b == np.round(b)).all() and (b >= 1).all() and (b < m.nbody).all()):
        raise ValueError(f"custom numeric {name}: body ids in [1, nbody) and finite values")
    return t


def ellipsoid_table(m):
    """(n, ELL_W) float64 ellipsoid-geom table of model m: the custom numeric ELL_NUMERIC if present, else one row per
    geom with geom_fluid[:, 0] > 0 on a body of ellipsoid_bodies(m) (centre geom_pos, orientation geom_quat)."""
    t = _numeric(m, ELL_NUMERIC, ELL_W)
    if t is not None:
        return t
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, NUMERIC) >= 0:
        return np.zeros((0, ELL_W))
    ell = ellipsoid_bodies(m)
    rows = [[int(m.geom_bodyid[g]), *m.geom_pos[g], *m.geom_quat[g], *semiaxes(m, g), *m.geom_fluid[g]]
            for g in range(m.ngeom) if m.geom_fluid[g, 0] > 0 and ell[int(m.geom_bodyid[g])]]
    return np.array(rows, np.float64).reshape(-1, ELL_W)


def box_table(m):
    """(n, BOX_W) float64 box table of model m: the custom numeric NUMERIC if present (none if only ELL_NUMERIC is),
    else one row per body with mass that does not use the ellipsoid model, from the model's own inertials (centre
    body_ipos, orientation body_iquat)."""
    t = _numeric(m, NUMERIC, BOX_W)
    if t is not None:
        return t
    if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_NUMERIC, ELL_NUMERIC) >= 0:
        return np.zeros((0, BOX_W))
    bx = boxes(m)
    ell = ellipsoid_bodies(m)
    rows = [[b, *m.body_ipos[b], *m.body_iquat[b], *bx[b]] for b in range(1, m.nbody) if bx[b].any() and not ell[b]]
    return np.array(rows, np.float64).reshape(-1, BOX_W)


def _fused_frames(m0, m):
    d0, d = mujoco.MjData(m0), mujoco.MjData(m)
    d.qpos[:] = d0.qpos
    mujoco.mj_kinematics(m0, d0)
    mujoco.mj_kinematics(m, d)

    def owner(s):
        k = s
        while k > 0 and mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, m0.body(k).name) < 0:
            k = int(m0.body_parentid[k])
        return mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, m0.body(k).name) if k else 0

    def frame(b, pos, mat):
        R = d.xmat[b].reshape(3, 3)
        qs, qc, q = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_mat2Quat(qs, np.asarray(mat, np.float64).ravel())
        mujoco.mju_negQuat(qc, d.xquat[b])
        mujoco.mju_mulQuat(q, qc, qs)
        return R.T @ (pos - d.xpos[b]), q
    return d0, d, owner, frame


def fused_box_table(m0, m):
    """The box table (NUMERIC's layout) of source m0's bodies in the converted model m (bodies by name; a body m does
    not have belongs to its nearest ancestor that m has), at the source's qpos0 (the same qpos layout and poses:
    to_engine's conversion). The source's ellipsoid-model bodies have no box (fused_ellipsoid_table)."""
    d0, d, owner, frame = _fused_frames(m0, m)
    bx = boxes(m0)
    ell = ellipsoid_bodies(m0)
    rows = []
    for s in range(1, m0.nbody):
        if not bx[s].any() or ell[s]:
            continue
        b = owner(s)
        if b <= 0:
            continue
        p, q = frame(b, d0.xipos[s], d0.ximat[s])
        rows.append([b, *p, *q, *bx[s]])
    return np.array(rows, np.float64).reshape(-1, BOX_W)


def fused_ellipsoid_table(m0, m):
    """The ellipsoid table (ELL_NUMERIC's layout) of source m0's ellipsoid-model geoms in the converted model m (as
    fused_box_table)."""
    d0, d, owner, frame = _fused_frames(m0, m)
    ell = ellipsoid_bodies(m0)
    rows = []
    for g in range(m0.ngeom):
        s = int(m0.geom_bodyid[g])
        if m0.geom_fluid[g, 0] <= 0 or not ell[s]:
            continue
        b = owner(s)
        if b <= 0:
            continue
        p, q = frame(b, d0.geom_xpos[g], d0.geom_xmat[g])
        rows.append([b, *p, *q, *semiaxes(m0, g), *m0.geom_fluid[g]])
    return np.array(rows, np.float64).reshape(-1, ELL_W)


def box_wrench(box, l_lin, l_ang, density, viscosity, linear=None):
    """(force, torque) in the box frame of MuJoCo's inertia-box model for the box sides box and the box-frame linear
    (wind subtracted) and angular velocities l_lin, l_ang (mj_inertiaBoxFluidModel); linear: the box-frame LINEAR
    coefficients (LINEAR_W,) in place of the viscous term."""
    b0, b1, b2 = box
    f, t = np.zeros(3), np.zeros(3)
    if linear is not None:
        f -= linear[:3] * l_lin
        t -= linear[3:] * l_ang
    elif viscosity > 0:
        diam = (b0 + b1 + b2) / 3.0
        t -= l_ang * diam ** 3 * np.pi * viscosity
        f -= 3.0 * l_lin * diam * np.pi * viscosity
    if density > 0:
        f -= 0.5 * density * np.array([b1 * b2, b0 * b2, b0 * b1]) * np.abs(l_lin) * l_lin
        p4 = np.array([b0, b1, b2]) ** 4
        t -= density / 64.0 * np.array([b0 * (p4[1] + p4[2]), b1 * (p4[0] + p4[2]), b2 * (p4[0] + p4[1])]) \
            * np.abs(l_ang) * l_ang
    return f, t


def ellipsoid_max_moment(s, i):
    return 8.0 / 15.0 * np.pi * s[i] * max(s[(i + 1) % 3], s[(i + 2) % 3]) ** 4


def ellipsoid_wrench(s, fl, l_lin, l_ang, density, viscosity):
    """(force, torque) in the geom frame of MuJoCo's ellipsoid model for semi-axes s, the geom's geom_fluid row fl and
    the geom-frame linear (wind subtracted) and angular velocities (mj_ellipsoidFluidModel)."""
    MIN = MINVAL
    f, t = np.zeros(3), np.zeros(3)
    if density > 0:
        vlm, vam = density * fl[6:9] * l_lin, density * fl[9:12] * l_ang
        f += np.cross(vlm, l_ang)
        t += np.cross(vlm, l_lin) + np.cross(vam, l_ang)
    kutta, magnus, blunt, slender, angd = fl[4], fl[5], fl[1], fl[2], fl[3]
    dmax, dmin = s.max(), s.min()
    dmid = s.sum() - dmax - dmin
    sp = np.linalg.norm(l_lin)
    v = l_lin / sp if sp > MIN else np.zeros(3)
    ss = s / dmax if dmax > MIN else np.zeros(3)
    s12, s20, s01 = (ss[1] * ss[2]) ** 2, (ss[2] * ss[0]) ** 2, (ss[0] * ss[1]) ** 2
    pn = s12 * v[0] ** 2 + s20 * v[1] ** 2 + s01 * v[2] ** 2
    ipn = 1.0 / pn if pn > MIN else 0.0
    a, b, c = s12 * ipn, s20 * ipn, s01 * ipn
    pd = a * a * v[0] ** 2 + b * b * v[1] ** 2 + c * c * v[2] ** 2
    Ap = np.pi * dmax * dmax * np.sqrt(pn * pd)
    f += np.cross(l_ang, l_lin) * (magnus * density * 4.0 / 3.0 * np.pi * s.prod())
    if density > 0 and kutta != 0 and sp > MIN:
        circ = np.cross(np.array([a * v[0], b * v[1], c * v[2]]), l_lin) * (kutta * density * (1.0 / pd if pd > MIN
                                                                                               else 0.0) * Ap)
        f += np.cross(circ, l_lin)
    D = 2.0 / 3.0 * s.sum()
    imax = 8.0 / 15.0 * np.pi * dmid * dmax ** 4
    ii = np.array([ellipsoid_max_moment(s, i) for i in range(3)])
    mv = l_ang * (angd * ii + slender * (imax - ii))
    dl = viscosity * 3.0 * np.pi * D + density * sp * (Ap * blunt + slender * (np.pi * dmax * dmid - Ap))
    da = viscosity * np.pi * D ** 3 + density * np.linalg.norm(mv)
    t -= da * l_ang
    f -= dl * l_lin
    return f * fl[0], t * fl[0]


def qfrc_reference(m, d, table=None, etable=None):
    """(nv,) float64 generalized fluid force of the box table (box_table(m) by default) and the ellipsoid table
    (ellipsoid_table(m)) at the state of d (after mj_kinematics / mj_comPos), with MuJoCo's per-box / per-geom models:
    a float64 reference for the engine (on a source model without NUMERIC / ELL_NUMERIC it equals MuJoCo's
    qfrc_fluid)."""
    table = box_table(m) if table is None else table
    etable = ellipsoid_table(m) if etable is None else etable
    out = np.zeros(m.nv)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    wind = np.asarray(m.opt.wind, np.float64)
    rho, mu = float(m.opt.density), float(m.opt.viscosity)
    lin = linear_box(m, table) if len(table) else None
    lrow = {k: lin[0][k] for k in range(len(table)) if lin[1][k]} if lin is not None else {}
    for k, (row, ell) in enumerate([(r, False) for r in table] + [(r, True) for r in etable]):
        b = int(row[0])
        R = d.xmat[b].reshape(3, 3)
        c = d.xpos[b] + R @ row[1:4]
        Rq = np.zeros(9)
        mujoco.mju_quat2Mat(Rq, row[4:8])
        Rk = R @ Rq.reshape(3, 3)
        mujoco.mj_jac(m, d, jp, jr, c, b)
        v, w = jp @ d.qvel, jr @ d.qvel
        if ell:
            f, t = ellipsoid_wrench(row[8:11], row[11:23], Rk.T @ (v - wind), Rk.T @ w, rho, mu)
        else:
            f, t = box_wrench(row[8:11], Rk.T @ (v - wind), Rk.T @ w, rho, mu, lrow.get(k))
        out += jp.T @ (Rk @ f) + jr.T @ (Rk @ t)
    return out
