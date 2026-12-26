"""Per-world physics parameters: model values that each world (environment) sets in its step's input, for domain
randomization. Chosen at build time: PhysicsParams(fields) passed as init(..., params=) of jax_ffi / torch_ffi; a build
without them is unchanged."""
from dataclasses import dataclass

import numpy as np

WIDTHS = {"foot_solref": 2, "foot_solimp": 4, "dof_damping": "nv", "dof_armature": "nv", "dof_frictionloss": "nv",
          "frictionloss_solref": 2, "frictionloss_solimp": 4, "torso_mass": 1,
          "torso_inertia": 3, "foot_torsional": 1, "object_size": 3, "gravity": 3, "xfrc": "xfrc",
          "body_inertial": "inertial", "sole_thickness": 1, "foot_offset": 4, "actuator_kp": "nu", "actuator_kv": "nu",
          "bam_friction": "nv", "material_solref": 2, "material_solimp": 4, "material_friction": 3,
          "material_solref_scale": 1, "object_pool": "pool"}
MATERIAL = ("material_solref", "material_solimp", "material_friction", "material_solref_scale")
XFRC_WORDS = 9
INERTIAL_WORDS = 7
POOL_WORDS = 11
INVWEIGHT0 = ("model", "per_world", "per_world_mass")
FOOT_BODIES = ("left_ankle_roll_link", "right_ankle_roll_link")
FOOT_LINE = (-0.064, 0.142)


@dataclass(frozen=True)
class PhysicsParams:
    fields: tuple = ()
    size_geom: object = None
    object_size_max: tuple = None
    xfrc_bodies: tuple = ()
    inertial_bodies: tuple = ()
    sole_geoms: tuple = ()
    sole_normal: tuple = None
    invweight0: str = "model"
    foot_bodies: tuple = ()
    foot_line: tuple = None
    foot_axis: tuple = None
    nu: int = None
    diagexact: bool = False
    mimic: bool = False
    material_geoms: tuple = ()
    pool_geoms: tuple = ()
    pool_size_max: tuple = None
    pool_reach: tuple = None

    def __post_init__(self):
        f = tuple(self.fields)
        bad = [x for x in f if x not in WIDTHS]
        if bad or len(set(f)) != len(f):
            raise ValueError(f"PhysicsParams fields {f}: each of {tuple(WIDTHS)} at most once")
        object.__setattr__(self, "fields", tuple(x for x in WIDTHS if x in f))
        if "object_size" in f:
            if self.object_size_max is None:
                raise ValueError("PhysicsParams object_size: object_size_max=(x, y, z), the largest half-extents of "
                                 "any world, is required (the collision bounds are built for it)")
            mx = tuple(float(x) for x in np.broadcast_to(np.asarray(self.object_size_max, np.float64), (3,)))
            if not all(np.isfinite(x) and x > 0 for x in mx):
                raise ValueError(f"PhysicsParams object_size_max={self.object_size_max}: three positive numbers")
            object.__setattr__(self, "object_size_max", mx)
            if isinstance(self.size_geom, (np.integer, int)) and not isinstance(self.size_geom, bool):
                object.__setattr__(self, "size_geom", int(self.size_geom))
            elif self.size_geom is not None and not isinstance(self.size_geom, str):
                raise ValueError(f"PhysicsParams size_geom={self.size_geom!r}: a geom name or id")
        elif self.size_geom is not None or self.object_size_max is not None:
            raise ValueError("PhysicsParams size_geom / object_size_max belong to the object_size field")
        xb = (self.xfrc_bodies,) if isinstance(self.xfrc_bodies, (str, int, np.integer)) else tuple(self.xfrc_bodies)
        xb = tuple(int(x) if isinstance(x, (int, np.integer)) and not isinstance(x, bool) else x for x in xb)
        if "xfrc" in f:
            if not xb or not all(isinstance(x, (str, int)) and not isinstance(x, bool) for x in xb):
                raise ValueError(f"PhysicsParams xfrc: xfrc_bodies={self.xfrc_bodies!r} must name one or more bodies "
                                 "(names or model ids)")
            if len(set(xb)) != len(xb):
                raise ValueError(f"PhysicsParams xfrc_bodies={xb}: a body more than once")
        elif xb:
            raise ValueError("PhysicsParams xfrc_bodies belongs to the xfrc field")
        object.__setattr__(self, "xfrc_bodies", xb)
        ib = _ids(self.inertial_bodies)
        if "body_inertial" in f:
            if not ib or not all(isinstance(x, (str, int)) and not isinstance(x, bool) for x in ib):
                raise ValueError(f"PhysicsParams body_inertial: inertial_bodies={self.inertial_bodies!r} must name one "
                                 "or more bodies (names or model ids)")
            if len(set(ib)) != len(ib):
                raise ValueError(f"PhysicsParams inertial_bodies={ib}: a body more than once")
        elif ib:
            raise ValueError("PhysicsParams inertial_bodies belongs to the body_inertial field")
        object.__setattr__(self, "inertial_bodies", ib)
        sg = _ids(self.sole_geoms)
        if "sole_thickness" in f:
            if not all(isinstance(x, (str, int)) and not isinstance(x, bool) for x in sg) or len(set(sg)) != len(sg):
                raise ValueError(f"PhysicsParams sole_geoms={self.sole_geoms!r}: distinct geom names or ids")
            n = (0.0, 0.0, -1.0) if self.sole_normal is None else tuple(
                float(x) for x in np.broadcast_to(np.asarray(self.sole_normal, np.float64), (3,)))
            if not (np.all(np.isfinite(n)) and abs(np.linalg.norm(n) - 1.0) < 1e-6):
                raise ValueError(f"PhysicsParams sole_normal={self.sole_normal}: a unit vector")
            object.__setattr__(self, "sole_normal", n)
        elif sg or self.sole_normal is not None:
            raise ValueError("PhysicsParams sole_geoms / sole_normal belong to the sole_thickness field")
        object.__setattr__(self, "sole_geoms", sg)
        fb = _ids(self.foot_bodies)
        if "foot_offset" in f:
            fb = fb or FOOT_BODIES
            if len(fb) != 2 or len(set(fb)) != 2 or not all(isinstance(x, (str, int)) and not isinstance(x, bool)
                                                            for x in fb):
                raise ValueError(f"PhysicsParams foot_bodies={self.foot_bodies!r}: two distinct bodies (left, right), "
                                 "names or ids")
            ln = FOOT_LINE if self.foot_line is None else tuple(float(x) for x in np.asarray(self.foot_line).ravel())
            if len(ln) != 2 or not (np.all(np.isfinite(ln)) and ln[1] > ln[0]):
                raise ValueError(f"PhysicsParams foot_line={self.foot_line}: (heel, toe) with heel < toe")
            ax = (1.0, 0.0, 0.0) if self.foot_axis is None else tuple(
                float(x) for x in np.broadcast_to(np.asarray(self.foot_axis, np.float64), (3,)))
            if not (np.all(np.isfinite(ax)) and abs(np.linalg.norm(ax) - 1.0) < 1e-6):
                raise ValueError(f"PhysicsParams foot_axis={self.foot_axis}: a unit vector")
            object.__setattr__(self, "foot_line", tuple(float(x) for x in ln))
            object.__setattr__(self, "foot_axis", ax)
        elif fb or self.foot_line is not None or self.foot_axis is not None:
            raise ValueError("PhysicsParams foot_bodies / foot_line / foot_axis belong to the foot_offset field")
        object.__setattr__(self, "foot_bodies", fb)
        if "actuator_kp" in f or "actuator_kv" in f:
            if isinstance(self.nu, bool) or not isinstance(self.nu, (int, np.integer)) or self.nu < 1:
                raise ValueError(f"PhysicsParams actuator_kp / actuator_kv: nu={self.nu!r}, the model's actuator count "
                                 "(their width), is required: PhysicsParams(..., nu=model.nu)")
            object.__setattr__(self, "nu", int(self.nu))
        elif self.nu is not None:
            raise ValueError("PhysicsParams nu belongs to the actuator_kp / actuator_kv fields")
        mg = _ids(self.material_geoms)
        if set(MATERIAL) & set(f):
            if not mg or not all(isinstance(x, (str, int)) and not isinstance(x, bool) for x in mg) \
                    or len(set(mg)) != len(mg):
                raise ValueError(f"PhysicsParams material fields: material_geoms={self.material_geoms!r} must name one "
                                 "or more distinct geoms (names or model ids)")
        elif mg:
            raise ValueError("PhysicsParams material_geoms belongs to the material fields (material_solref, "
                             "material_solref_scale, material_solimp, material_friction)")
        object.__setattr__(self, "material_geoms", mg)
        pg = _ids(self.pool_geoms)
        if "object_pool" in f:
            if not pg or not all(isinstance(x, (str, int)) and not isinstance(x, bool) for x in pg) \
                    or len(set(pg)) != len(pg):
                raise ValueError(f"PhysicsParams object_pool: pool_geoms={self.pool_geoms!r} must name one or more "
                                 "distinct geoms (names or model ids)")
            if self.pool_size_max is None or self.pool_reach is None:
                raise ValueError("PhysicsParams object_pool: pool_size_max=(per slot (x, y, z)) and pool_reach=(per "
                                 "slot a distance), the largest size and the largest |pos| + bounding radius of any "
                                 "world, are required (the collision bounds are built for them)")
            k = len(pg)
            try:
                mx = np.broadcast_to(np.asarray(self.pool_size_max, np.float64), (k, 3))
                rc = np.broadcast_to(np.asarray(self.pool_reach, np.float64).ravel(), (k,))
            except ValueError:
                raise ValueError(f"PhysicsParams pool_size_max / pool_reach: shapes (k, 3) / (k,) for k = {k} slots")
            if not (np.all(np.isfinite(mx)) and np.all(mx >= 0) and np.all(mx[:, 0] > 0)):
                raise ValueError(f"PhysicsParams pool_size_max={self.pool_size_max}: finite, >= 0, the first entry > 0")
            if not (np.all(np.isfinite(rc)) and np.all(rc > 0)):
                raise ValueError(f"PhysicsParams pool_reach={self.pool_reach}: positive distances")
            object.__setattr__(self, "pool_size_max", tuple(tuple(float(x) for x in r) for r in mx))
            object.__setattr__(self, "pool_reach", tuple(float(x) for x in rc))
            self.pool_types()
        elif pg or self.pool_size_max is not None or self.pool_reach is not None:
            raise ValueError("PhysicsParams pool_geoms / pool_size_max / pool_reach belong to the object_pool field")
        object.__setattr__(self, "pool_geoms", pg)
        if self.invweight0 not in INVWEIGHT0:
            raise ValueError(f"PhysicsParams invweight0={self.invweight0!r}: one of {INVWEIGHT0}")
        if not isinstance(self.diagexact, (bool, np.bool_)):
            raise ValueError(f"PhysicsParams diagexact={self.diagexact!r}: True or False")
        if not isinstance(self.mimic, (bool, np.bool_)):
            raise ValueError(f"PhysicsParams mimic={self.mimic!r}: True or False")
        if self.diagexact and self.invweight0 != "model":
            raise ValueError(f"PhysicsParams diagexact with invweight0={self.invweight0!r}: the exact diagonal replaces "
                             "the invweight0 approximation (use invweight0='model')")
        if self.invweight0 != "model" and not f:
            raise ValueError(f"PhysicsParams invweight0={self.invweight0!r} needs a parameter build (one or more fields)")

    def __bool__(self):
        return bool(self.fields)

    def layout(self, nv):
        """{field: (offset, width)} within the per-world parameter block."""
        out, o = {}, 0
        for f in self.fields:
            w = (nv if WIDTHS[f] == "nv" else XFRC_WORDS * len(self.xfrc_bodies) if WIDTHS[f] == "xfrc"
                 else INERTIAL_WORDS * len(self.inertial_bodies) if WIDTHS[f] == "inertial"
                 else self.nu if WIDTHS[f] == "nu" else POOL_WORDS * len(self.pool_geoms) if WIDTHS[f] == "pool"
                 else WIDTHS[f])
            out[f] = (o, w)
            o += w
        return out

    def width(self, nv):
        return sum(w for _, w in self.layout(nv).values())

    def key(self):
        """The build's key: the field names, and with object_size its geom and maximum, with xfrc its bodies, with
        body_inertial its bodies, with sole_thickness its geoms and normal, with foot_offset its feet, line and axis,
        with actuator_kp / actuator_kv nu, with the material fields their geoms, with object_pool its geoms and bounds,
        and a per-world invweight0 (as the last entry)."""
        extra = {}
        if "object_size" in self.fields:
            extra.update(size_geom=self.size_geom, object_size_max=list(self.object_size_max))
        if "xfrc" in self.fields:
            extra.update(xfrc_bodies=list(self.xfrc_bodies))
        if "body_inertial" in self.fields:
            extra.update(inertial_bodies=list(self.inertial_bodies))
        if "sole_thickness" in self.fields:
            extra.update(sole_geoms=list(self.sole_geoms), sole_normal=list(self.sole_normal))
        if "foot_offset" in self.fields:
            extra.update(foot_bodies=list(self.foot_bodies), foot_line=list(self.foot_line),
                         foot_axis=list(self.foot_axis))
        if "actuator_kp" in self.fields or "actuator_kv" in self.fields:
            extra.update(nu=self.nu)
        if set(MATERIAL) & set(self.fields):
            extra.update(material_geoms=list(self.material_geoms))
        if "object_pool" in self.fields:
            extra.update(pool_geoms=list(self.pool_geoms), pool_size_max=[list(r) for r in self.pool_size_max],
                         pool_reach=list(self.pool_reach))
        if self.invweight0 != "model":
            extra.update(invweight0=self.invweight0)
        return list(self.fields) + ([extra] if extra else [])

    def pack(self, nv, **values):
        """The per-world parameter block (B, width(nv)) float32 from arrays by field name ((B, width) or a broadcastable
        shape); every field of the build is required."""
        lay = self.layout(nv)
        missing = [f for f in lay if f not in values]
        extra = [f for f in values if f not in lay]
        if missing or extra:
            raise ValueError(f"PhysicsParams.pack: missing {missing}, not in this build {extra}")
        B = max(np.shape(np.atleast_2d(v))[0] for v in values.values())
        out = np.zeros((B, self.width(nv)), np.float32)
        for f, (o, w) in lay.items():
            out[:, o:o + w] = np.broadcast_to(np.asarray(values[f], np.float32).reshape(-1, w), (B, w))
        if "dof_frictionloss" in lay:
            o, w = lay["dof_frictionloss"]
            if not np.all(out[:, o:o + w] >= 0):
                raise ValueError("PhysicsParams.pack: dof_frictionloss below 0")
        if "frictionloss_solref" in lay:
            o, w = lay["frictionloss_solref"]
            if not np.all(out[:, o:o + w] > 0):
                raise ValueError("PhysicsParams.pack: frictionloss_solref takes the standard form (both entries > 0)")
        for f in ("actuator_kp", "actuator_kv"):
            if f in lay:
                o, w = lay[f]
                if not np.all(out[:, o:o + w] >= 0):
                    raise ValueError(f"PhysicsParams.pack: {f} below 0 (or not a number)")
        if "object_size" in lay:
            o, w = lay["object_size"]
            sz = out[:, o:o + w]
            if not (np.all(sz > 0) and np.all(sz <= np.float32(self.object_size_max) * np.float32(1 + 1e-6))):
                raise ValueError(f"PhysicsParams.pack: object_size outside (0, object_size_max={self.object_size_max}]")
        if "object_pool" in lay:
            o, w = lay["object_pool"]
            out[:, o:o + w] = self.pool_check(out[:, o:o + w])
        if "bam_friction" in lay:
            o, w = lay["bam_friction"]
            if not np.all(out[:, o:o + w] >= 0):
                raise ValueError("PhysicsParams.pack: bam_friction below 0 (or not a number)")
        if "material_friction" in lay:
            o, w = lay["material_friction"]
            if not np.all(out[:, o:o + w] >= 0):
                raise ValueError("PhysicsParams.pack: material_friction below 0 (or not a number)")
        if "material_solref_scale" in lay:
            o, w = lay["material_solref_scale"]
            if not np.all((out[:, o:o + w] > 0) & np.isfinite(out[:, o:o + w])):
                raise ValueError("PhysicsParams.pack: material_solref_scale not above 0 (or not finite)")
        if "foot_offset" in lay:
            o, w = lay["foot_offset"]
            if not np.all(out[:, o:o + w] >= 0):
                raise ValueError("PhysicsParams.pack: foot_offset must be >= 0 (a support lowered under the foot; the "
                                 "forest engine's contacts have margin 0)")
        return out

    def pool_types(self):
        """object_pool: each slot's MuJoCo geom type as its pool_size_max gives it: three entries > 0 a box (6),
        (radius, half-length, 0) a capsule (3), (radius, 0, 0) a sphere (2) (the build checks the geoms' types)."""
        out = []
        for r in self.pool_size_max:
            n = sum(1 for x in r if x > 0)
            if n == 3 or (n == 2 and r[2] == 0) or (n == 1 and r[1] == r[2] == 0):
                out.append({3: 6, 2: 3, 1: 2}[n])
            else:
                raise ValueError(f"PhysicsParams pool_size_max row {r}: (x, y, z) all > 0 (a box), (radius, "
                                 "half-length, 0) (a capsule) or (radius, 0, 0) (a sphere)")
        return tuple(out)

    def pool_check(self, block, types=None):
        """object_pool's block (B, 11 k) checked, with unit quaternions (pack() calls it): every value finite, on 0 or
        1; for the slots that are on: the size's used entries > 0 (types: the slots' MuJoCo geom types, default
        pool_types()) and at most pool_size_max, |pos| + bounding radius at most pool_reach (relative slack 1e-6),
        the quaternion's norm in (0.5, 2). Returns the block (float32)."""
        k = len(self.pool_geoms)
        v = np.asarray(block, np.float64).reshape(-1, k, POOL_WORDS)
        if not np.all(np.isfinite(v)):
            raise ValueError("PhysicsParams.pack: object_pool has values that are not finite")
        on = v[:, :, 10]
        if not np.all((on == 0) | (on == 1)):
            raise ValueError("PhysicsParams.pack: object_pool's on flag (word 10 of a slot) must be 0 or 1")
        mx = np.asarray(self.pool_size_max, np.float64)
        sz, pos, q = v[:, :, 0:3], v[:, :, 3:6], v[:, :, 6:10]
        types = self.pool_types() if types is None else types
        used = np.asarray([[True, t in (3, 6), t == 6] for t in types])
        tol = 1 + 1e-6
        ok = np.where(used[None], (sz > 0) & (sz <= np.float32(mx)[None] * tol), True).all(2)
        sz32 = np.float32(sz).astype(np.float64)
        rb = np.stack([_pool_rbound(int(t), sz32[:, i]) for i, t in enumerate(types)], 1)
        ok &= np.linalg.norm(pos, axis=2) + rb <= np.asarray(self.pool_reach)[None] * tol
        qn = np.linalg.norm(q, axis=2)
        ok &= (qn > 0.5) & (qn < 2)
        bad = (on == 1) & ~ok
        if bad.any():
            w, i = map(int, np.argwhere(bad)[0])
            raise ValueError(f"PhysicsParams.pack: object_pool slot {i} of world {w} (on) outside its bounds "
                             f"(size {v[w, i, :3]} within (0, pool_size_max={self.pool_size_max[i]}], |pos| + "
                             f"bounding radius within pool_reach={self.pool_reach[i]}, a quaternion of norm ~1)")
        v[:, :, 6:10] = q / np.where(qn > 0, qn, 1.0)[..., None]
        return v.reshape(len(v), -1).astype(np.float32)

    def defaults(self, m, foot_pairs, com_body=None):
        """The model's own values per field (one world), e.g. as pack(**defaults) for an unchanged world (com_body: the
        torso fields' body, default the G1's, and object_size's default body; the foot fields take the first foot
        pair's; gravity: opt.gravity; xfrc: zero wrenches, each point at its body's COM, body_ipos; body_inertial: each
        body's body_mass, body_inertia and a zero COM offset, (k, 7); sole_thickness: 0; foot_offset: zeros;
        actuator_kp: gainprm[:, 0]; actuator_kv: -biasprm[:, 2]; bam_friction: ones; the material fields: the first
        material pair's (model order) pair_solref, pair_solimp[:4] and pair_friction[[0, 2, 3]]: a world at these
        values runs the model only where every material pair has them; material_solref_scale: 1, the model's every
        pair; object_pool: each pool geom's geom_size, geom_pos, geom_quat and on = 1, (k, 11))."""
        import mujoco
        from nablaengine.g1_engine import source
        fp = list(foot_pairs)
        if not fp and {"foot_solref", "foot_solimp", "foot_torsional"} & set(self.fields):
            raise ValueError("PhysicsParams.defaults: the foot fields need foot pairs")
        out = {}
        if "torso_mass" in self.fields or "torso_inertia" in self.fields:
            b = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, com_body or source.COM_BODY)
            if b < 1:
                raise ValueError(f"PhysicsParams.defaults: no body {com_body or source.COM_BODY!r}")
            if "torso_mass" in self.fields:
                out["torso_mass"] = np.asarray([m.body_mass[b]], np.float32)
            if "torso_inertia" in self.fields:
                out["torso_inertia"] = np.asarray(m.body_inertia[b], np.float32)
        if "foot_solref" in self.fields:
            out["foot_solref"] = np.asarray(m.pair_solref[fp[0]], np.float32)
        if "foot_solimp" in self.fields:
            out["foot_solimp"] = np.asarray(m.pair_solimp[fp[0], :4], np.float32)
        if "foot_torsional" in self.fields:
            out["foot_torsional"] = np.asarray([m.pair_friction[fp[0], 2]], np.float32)
        if "dof_damping" in self.fields:
            out["dof_damping"] = np.asarray(m.dof_damping, np.float32)
        if "dof_armature" in self.fields:
            out["dof_armature"] = np.asarray(m.dof_armature, np.float32)
        if "dof_frictionloss" in self.fields:
            out["dof_frictionloss"] = np.asarray(m.dof_frictionloss, np.float32)
        if "frictionloss_solref" in self.fields or "frictionloss_solimp" in self.fields:
            fl = np.flatnonzero(m.dof_frictionloss > 0)
            d0 = int(fl[0]) if len(fl) else 0
            if "frictionloss_solref" in self.fields:
                out["frictionloss_solref"] = np.asarray(m.dof_solref[d0], np.float32)
            if "frictionloss_solimp" in self.fields:
                out["frictionloss_solimp"] = np.asarray(m.dof_solimp[d0, :4], np.float32)
        if "gravity" in self.fields:
            out["gravity"] = np.asarray(m.opt.gravity, np.float32)
        if "xfrc" in self.fields:
            x = np.zeros((len(self.xfrc_bodies), XFRC_WORDS), np.float32)
            for i, b in enumerate(self.xfrc_bodies):
                bid = b if isinstance(b, int) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
                if not 1 <= bid < m.nbody:
                    raise ValueError(f"PhysicsParams.defaults: no (moving) body {b!r}")
                x[i, 6:] = m.body_ipos[bid]
            out["xfrc"] = x.reshape(-1)
        if "body_inertial" in self.fields:
            x = np.zeros((len(self.inertial_bodies), INERTIAL_WORDS), np.float32)
            for i, b in enumerate(self.inertial_bodies):
                bid = b if isinstance(b, int) else mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b)
                if not 1 <= bid < m.nbody:
                    raise ValueError(f"PhysicsParams.defaults: no (moving) body {b!r}")
                x[i, 0], x[i, 1:4] = m.body_mass[bid], m.body_inertia[bid]
            out["body_inertial"] = x
        if "sole_thickness" in self.fields:
            out["sole_thickness"] = np.zeros(1, np.float32)
        if "foot_offset" in self.fields:
            out["foot_offset"] = np.zeros(4, np.float32)
        if "actuator_kp" in self.fields:
            out["actuator_kp"] = np.asarray(m.actuator_gainprm[:, 0], np.float32)
        if "actuator_kv" in self.fields:
            out["actuator_kv"] = np.asarray(-m.actuator_biasprm[:, 2], np.float32)
        if "bam_friction" in self.fields:
            out["bam_friction"] = np.ones(m.nv, np.float32)
        if set(MATERIAL) & set(self.fields):
            from nablaengine._optional import FOREST, load
            ps = load("nablaengine.forest_engine", FOREST, "material").pairs(m, self)
            if not ps:
                raise ValueError(f"PhysicsParams.defaults: no contact pair has a geom of {self.material_geoms}")
            if "material_solref" in self.fields:
                out["material_solref"] = np.asarray(m.pair_solref[ps[0]], np.float32)
            if "material_solimp" in self.fields:
                out["material_solimp"] = np.asarray(m.pair_solimp[ps[0], :4], np.float32)
            if "material_friction" in self.fields:
                out["material_friction"] = np.asarray(m.pair_friction[ps[0], [0, 2, 3]], np.float32)
            if "material_solref_scale" in self.fields:
                out["material_solref_scale"] = np.ones(1, np.float32)
        if "object_size" in self.fields:
            from nablaengine._optional import FOREST, load
            object_size = load("nablaengine.forest_engine", FOREST, "object_size")
            out["object_size"] = np.asarray(m.geom_size[object_size.size_geom(m, self, com_body)], np.float32)
        if "object_pool" in self.fields:
            from nablaengine._optional import FOREST, load
            gs = load("nablaengine.forest_engine", FOREST, "object_pool").pool_ids(m, self)
            out["object_pool"] = np.concatenate([m.geom_size[gs], m.geom_pos[gs], m.geom_quat[gs],
                                                 np.ones((len(gs), 1))], 1).astype(np.float32)
        return out


def _pool_rbound(t, sz):
    sz = np.asarray(sz, np.float64)
    if t == 2:
        return sz[:, 0]
    if t == 3:
        return sz[:, 0] + sz[:, 1]
    return np.sqrt((sz ** 2).sum(1))


def _ids(x):
    t = (x,) if isinstance(x, (str, int, np.integer)) else tuple(x)
    return tuple(int(v) if isinstance(v, (int, np.integer)) and not isinstance(v, bool) else v for v in t)


def as_params(params):
    """PhysicsParams from None, a PhysicsParams or a sequence of field names."""
    if params is None:
        return PhysicsParams()
    if isinstance(params, PhysicsParams):
        return params
    if isinstance(params, str):
        return PhysicsParams((params,))
    return PhysicsParams(tuple(params))
