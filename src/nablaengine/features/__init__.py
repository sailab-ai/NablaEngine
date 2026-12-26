"""Declarative engine features: each feature (FeatureSpec) declares the words it adds to the engine's per-world and
per-substep layouts as blocks (Block); one allocator (allocate) composes the blocks of a build's active features into a
Layout, the single place where offsets and widths are computed."""
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

API = 1
DOMAINS = ("com", "gu", "act", "con", "info", "tape", "info_bits", "adj_bits", "tape_flags", "ns_flags")
PUBLIC = ("com", "gu", "act", "con", "info")
BIT_DOMAINS = ("info_bits", "adj_bits", "tape_flags", "ns_flags")
BIT_WIDTH = {"info_bits": 32, "adj_bits": 32, "tape_flags": 32, "ns_flags": 32}
END_ALIGN = {"tape": 32}
EXT_RANK = 1e9


class LayoutError(ValueError):
    """Blocks that cannot be allocated together (two exclusive owners of a domain or a slot, overlapping fixed
    bits)."""


@dataclass(frozen=True)
class Block:
    """A layout declaration. width: words (bits in a bit domain), an int or f(ctx). align: the start's alignment in
    words. define: the #define of its offset in the engine text (tape). rank: the frozen position of a built-in block
    (None: an extension block, after the built-ins). at: a fixed position (bit domains). when: f(ctx) -> bool, the
    block only where it holds (the feature active). pads_to_next: the block's writer also zeroes the gap behind it.
    exclusive: no other feature may have a block in this domain. sub: f(ctx) -> {name: (offset, width)}, the block's
    internal layout (the per-world parameters' fields). text: f(offset, width) -> the block's own #define lines in
    the engine's tape header (emitted before REC_WORDS), None: the table line."""
    domain: str
    name: str
    width: Any
    align: int = 1
    define: Optional[str] = None
    rank: Optional[float] = None
    at: Optional[int] = None
    when: Optional[Callable] = None
    pads_to_next: bool = False
    owner_writes: bool = True
    exclusive: bool = False
    sub: Optional[Callable] = None
    text: Optional[Callable] = None
    ctype: str = "float"


@dataclass(frozen=True)
class Requirement:
    """The feature needs dep (compat entry (key, "!dep"), refused)."""
    dep: str
    status: str = "refused-technical"
    reason: str = ""


@dataclass(frozen=True)
class Conflict:
    """The feature cannot be combined with other (compat entry (key, other), refused)."""
    other: str
    status: str = "refused-not-implemented"
    reason: str = ""
    message: str = ""


SLOTS = {
    "actuator.force_model": "affine",
    "dof_friction_rows": "model",
    "channel.act": None,
}


@dataclass(frozen=True)
class Own:
    """The feature owns slot (SLOTS) with its model."""
    slot: str
    model: str


@dataclass(frozen=True)
class Use:
    """The feature works with slot's owner model only (e.g. an accessor override on the affine force)."""
    slot: str
    model: str


def slot_conflicts(active):
    """Structural conflicts of the slots among FeatureSpecs active: [(key a, key b, slot, text)]."""
    out, owners = [], {}
    for s in active:
        for o in s.owns:
            if o.slot not in SLOTS:
                raise ValueError(f"feature {s.key}: unknown slot {o.slot!r}")
            owners.setdefault(o.slot, []).append((s.key, o.model))
    for slot, own in owners.items():
        for i, (ka, ma) in enumerate(own):
            for kb, mb in own[i + 1:]:
                out.append((ka, kb, slot, f"slot {slot}: owned by {ka} ({ma}) and {kb} ({mb})"))
    for s in active:
        for u in s.uses:
            if u.slot not in SLOTS:
                raise ValueError(f"feature {s.key}: unknown slot {u.slot!r}")
            for k, mo in owners.get(u.slot, ()):
                if mo != u.model and k != s.key:
                    out.append((k, s.key, u.slot, f"slot {u.slot}: owned by {k} ({mo}), {s.key} works with "
                                                  f"{u.model} only"))
    return out


@dataclass(frozen=True)
class FeatureSpec:
    """A feature: its compat key (nablaengine.compat.FEATURES, or "base.<name>" for the engine's own blocks), a
    description, when it is active (f(ctx) -> bool), its requirements and conflicts (checked against the compat
    table: python -m nablaengine.compat --check-specs), its layout blocks and the exclusive slots it owns (owns: Own)
    or needs a given owner of (uses: Use)."""
    key: str
    description: str
    active: Callable = lambda ctx: False
    blocks: tuple = ()
    requires: tuple = ()
    conflicts: tuple = ()
    api: int = API
    engines: tuple = ("forest",)
    backends: tuple = ("cuda",)
    interfaces: tuple = ("jax", "torch")
    builtin: bool = False
    owns: tuple = ()
    uses: tuple = ()


_REGISTRY = {}


def register(spec, replace=False):
    """Add a feature (ValueError on a key already registered unless replace, on an unknown domain or API)."""
    if not isinstance(spec, FeatureSpec):
        raise TypeError("features.register: a FeatureSpec")
    if spec.api != API:
        raise ValueError(f"feature {spec.key}: api {spec.api}, this release has {API}")
    for b in spec.blocks:
        if b.domain not in DOMAINS:
            raise ValueError(f"feature {spec.key}: block {b.name} in unknown domain {b.domain!r}")
        if not spec.builtin and b.rank is not None:
            raise ValueError(f"feature {spec.key}: only built-in blocks have a rank")
    if spec.key in _REGISTRY and not replace:
        raise ValueError(f"feature {spec.key}: already registered")
    _REGISTRY[spec.key] = spec
    return spec


def specs():
    """The registered features (the built-ins first, in their order)."""
    _builtins()
    return list(_REGISTRY.values())


def _builtins():
    from nablaengine.features import builtin


class BuildCtx:
    """What a build's layout depends on: the model, the engine, the build options and the switches read from the
    environment when the context is made (build_ctx)."""

    def __init__(self, m, forest, terrain=None, params=None, bam=None, motor=False, max_contacts=None, max_rows=None,
                 contact_forces=False, capacity_diag=False, options=None, terrain_geoms=None, foot_pairs=None):
        self.m, self.forest, self.terrain, self.params, self.bam = m, bool(forest), terrain, params, bam
        self.terrain_geoms, self.foot_pairs = terrain_geoms, foot_pairs
        self.motor, self.max_contacts, self.max_rows = bool(motor), max_contacts, max_rows
        self.contact_forces, self.capacity_diag = contact_forces, bool(capacity_diag)
        self.options = dict(options or {})
        self.nq, self.nv, self.nu = int(m.nq), int(m.nv), int(m.nu)
        self.ntri = self.nv * (self.nv + 1) // 2
        self.env = {}
        if self.forest:
            from nablaengine.forest_engine import contact_refresh, step
            self.mc = int(max_contacts or step.maxcon(m))
            self.nefc = int(step.nefc(self.mc, m, max_rows))
            self.env = dict(clamp_implicit=int(step.clamp_implicit()[0]), contact_refresh=int(contact_refresh.k()))
        else:
            from nablaengine.g1_engine import step as g1_step
            self.mc = int(max_contacts or g1_step.maxcon(m))
            self.nefc = int(g1_step.nefc(max_rows))

    @property
    def tkind(self):
        """The terrain record kind: False, "analytic" or "native"."""
        if "tkind" in self.options:
            return self.options["tkind"]
        if self.terrain is None:
            return False
        return "native" if self.terrain.mode == "native" else "analytic"

    def terrain_build(self):
        """(TerrainConfig, robot terrain geoms) of a terrain build (the geoms from the build's arguments or the foot
        pairs; ValueError where neither is known and the config names the feet)."""
        if self.terrain is None:
            return None
        if self.terrain_geoms is None:
            from nablaengine import terrain as T
            if self.foot_pairs is None and self.terrain.geoms == "feet":
                raise ValueError("features: a terrain build's robot geoms need the foot pairs (build_ctx(foot_pairs=))")
            self.terrain_geoms = T.robot_terrain_geoms(self.m, self.foot_pairs or [], self.terrain.geoms)
        return self.terrain, self.terrain_geoms

    @property
    def cspec(self):
        from nablaengine.g1_engine import contact_forces as _cf
        return self.contact_forces if isinstance(self.contact_forces, _cf.Spec) else None

    def has_param(self, *fields):
        return bool(self.params) and any(f in self.params.fields for f in fields)


def build_ctx(m, terrain=None, params=None, bam=None, motor=None, max_contacts=None, max_rows=None,
              contact_forces=False, capacity_diag=False, forest=None, foot_pairs=None, **options):
    """The BuildCtx of a build (library_sources' arguments; terrain: a TerrainConfig or (TerrainConfig, robot geoms);
    motor: truthy for a motor-limit build; contact_forces: a contact_forces Spec, True or False; foot_pairs: the
    build's foot pairs, for a terrain build's robot geoms where terrain is a TerrainConfig)."""
    from nablaengine import engines
    from nablaengine.params import as_params
    geoms = None
    if isinstance(terrain, tuple):
        terrain, geoms = terrain[0], terrain[1]
    if forest is None:
        forest = engines.is_forest(m)
    return BuildCtx(m, forest, terrain, as_params(params), bam, motor is not None and motor is not False,
                    max_contacts, max_rows, contact_forces, capacity_diag, options, geoms,
                    None if foot_pairs is None else list(foot_pairs))


@dataclass(frozen=True)
class Placed:
    """An allocated block: name, its feature's key, #define, offset, width, and the Block."""
    name: str
    key: str
    define: Optional[str]
    off: int
    width: int
    block: Block = field(repr=False, compare=False)


class Layout:
    """The allocated layout of a build: per domain the placed blocks, the total and the padding."""

    def __init__(self, ctx, placed, totals, active, conflicts):
        self.ctx, self.placed, self.totals, self.active, self.conflicts = ctx, placed, totals, active, conflicts

    def blocks(self, domain):
        return list(self.placed.get(domain, ()))

    def words(self, domain):
        return int(self.totals.get(domain, 0))

    def find(self, domain, name):
        for p in self.placed.get(domain, ()):
            if p.name == name:
                return p
        return None

    def pads(self, domain="tape"):
        """[(start, end, after: the block before the gap or None, written: its writer zeroes it)] of the domain's
        gaps, the one up to the total included."""
        out, o, prev = [], 0, None
        for p in self.placed.get(domain, ()):
            if p.off > o:
                out.append((o, p.off, prev.name if prev else None, bool(prev and prev.block.pads_to_next)))
            o, prev = p.off + p.width, p
        if self.words(domain) > o:
            out.append((o, self.words(domain), prev.name if prev else None, bool(prev and prev.block.pads_to_next)))
        return out

    def unwritten_pads(self, domain="tape"):
        """The gaps no block's writer zeroes: [(start, end)] (tape_zero_pads writes them)."""
        return [(a, b) for a, b, _, w in self.pads(domain) if not w]

    def as_dict(self, domain, expand=True):
        """{name: (offset, width)}; expand: a block's internal layout (sub) as "<block>.<field>" entries."""
        out = {}
        for p in self.placed.get(domain, ()):
            if expand and p.block.sub is not None:
                for f, (o, w) in p.block.sub(self.ctx).items():
                    out[f"{p.name}.{f}"] = (p.off + o, w)
            else:
                out[p.name] = (p.off, p.width)
        return out

    def com(self):
        """info["com_layout"]: {name: (offset, width)} of the com row (the parameters as "params.<field>")."""
        return self.as_dict("com")

    @property
    def com_words(self):
        return self.words("com")

    def param_offset(self):
        """The per-world parameters' offset in the com row (the words before them)."""
        p = self.find("com", "params")
        return p.off if p is not None else self.com_words

    def gu(self):
        """info["gu_layout"]: {name: (offset, width)} of the backward's g_ctrl row: ctrl, the parameters
        ("params.<field>"), the friction input, the object slots' motion and material words."""
        return self.as_dict("gu")

    @property
    def gu_words(self):
        return self.words("gu")

    def act(self):
        """{name: (offset, width)} of the actuator state row ({} without one)."""
        return self.as_dict("act")

    @property
    def act_words(self):
        return self.words("act")

    @property
    def act_kind(self):
        """The feature that owns the actuator state row (None: no row)."""
        keys = {p.key for p in self.placed.get("act", ())}
        return keys.pop() if len(keys) == 1 else None

    def con(self):
        return self.as_dict("con")

    @property
    def con_words(self):
        return self.words("con")

    @property
    def info_words(self):
        return self.words("info")

    def bits(self, domain):
        """{name: mask} of a bit domain."""
        return {p.name: ((1 << p.width) - 1) << p.off for p in self.placed.get(domain, ())}

    def tape(self):
        """[(name, #define, offset, width)] of the tape record's blocks (forest_engine.tape's table)."""
        return [(p.name, p.define, p.off, p.width) for p in self.placed.get("tape", ())]

    @property
    def rec_words(self):
        return self.words("tape")

    def describe(self):
        """A JSON-able summary (the layout check's report)."""
        out = {}
        for d in DOMAINS:
            if d in self.placed or d in self.totals:
                out[d] = dict(words=self.words(d), blocks=[[p.key, p.name, p.off, p.width] for p in self.placed[d]])
                if d == "tape":
                    out[d]["pads"] = [list(x) for x in self.pads(d)]
        if self.conflicts:
            out["conflicts"] = list(self.conflicts)
        return out


def _width(w, ctx):
    return int(w(ctx) if callable(w) else w)


def allocate(ctx, strict=True, domains=None):
    """The Layout of the features active in ctx. strict: LayoutError on a structural conflict (two exclusive owners of
    a domain, overlapping fixed bits); else they are recorded in Layout.conflicts. domains: only these domains
    (default all)."""
    active = [s for s in specs() if s.active(ctx)]
    per = {}
    for s in active:
        for i, b in enumerate(s.blocks):
            if (domains is not None and b.domain not in domains) or (b.when is not None and not b.when(ctx)):
                continue
            per.setdefault(b.domain, []).append((s, i, b))
    placed, totals, conflicts = {}, {}, []
    for d, items in per.items():
        excl = {s.key for s, _, b in items if b.exclusive}
        owners = {s.key for s, _, _ in items}
        if excl and len(owners) > 1:
            conflicts.append(f"domain {d}: exclusive blocks of {sorted(excl)} with {sorted(owners - excl) or sorted(owners)}")
        items.sort(key=lambda x: (x[2].rank, x[1]) if x[2].rank is not None else (EXT_RANK, x[0].key, x[2].name))
        out, o = [], 0
        if d in BIT_DOMAINS:
            used = 0
            for s, _, b in items:
                w = _width(b.width, ctx)
                at = b.at
                if at is None:
                    at = next((k for k in range(BIT_WIDTH[d] - w + 1) if not (used >> k) & ((1 << w) - 1)), None)
                    if at is None:
                        conflicts.append(f"domain {d}: no {w} free bits for {s.key}.{b.name}")
                        continue
                mask = ((1 << w) - 1) << at
                if used & mask:
                    conflicts.append(f"domain {d}: {s.key}.{b.name} overlaps bits {hex(used & mask)}")
                used |= mask
                out.append(Placed(b.name, s.key, b.define, at, w, b))
            out.sort(key=lambda p: p.off)
            placed[d], totals[d] = out, BIT_WIDTH[d]
            continue
        for s, _, b in items:
            w = _width(b.width, ctx)
            o = -(-o // b.align) * b.align
            out.append(Placed(b.name, s.key, b.define, o, w, b))
            o += w
        end = END_ALIGN.get(d, 1)
        placed[d], totals[d] = out, -(-o // end) * end
    conflicts += [t for _, _, _, t in slot_conflicts(active)]
    if conflicts and strict:
        raise LayoutError("; ".join(conflicts))
    return Layout(ctx, placed, totals, [s.key for s in active], conflicts)


def layout(m, strict=True, domains=None, **kw):
    """allocate(build_ctx(m, **kw)) (domains: only these)."""
    return allocate(build_ctx(m, **kw), strict, domains)


def pack_com(info, values, batch=None):
    """A com input (B, info["com_words"]) float32 from {name: array} by info["com_layout"]'s names (the parameters as
    "params.<field>"); names left out are zero."""
    import numpy as np
    lay = info["com_layout"]
    rows = [np.asarray(v, np.float32) for v in values.values()]
    B = batch if batch is not None else max((r.shape[0] for r in rows if r.ndim == 2), default=1)
    out = np.zeros((B, int(info["com_words"])), np.float32)
    for k, v in values.items():
        o, w = lay[k]
        out[:, o:o + w] = np.broadcast_to(np.asarray(v, np.float32), (B, w))
    return out


def unpack_grad(info, g_ctrl):
    """{name: array} of a backward's g_ctrl rows (B, gu words) by info["gu_layout"]."""
    return {k: g_ctrl[:, o:o + w] for k, (o, w) in info["gu_layout"].items()}


__all__ = ["API", "Block", "BuildCtx", "Conflict", "FeatureSpec", "Layout", "LayoutError", "Requirement",
           "allocate", "build_ctx", "layout", "pack_com", "register", "specs", "unpack_grad"]
