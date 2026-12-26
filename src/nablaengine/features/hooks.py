"""Hook points in the engine's CUDA text: named sites where features put code fragments, instead of each feature
anchoring on (and replacing) the text another feature left there."""
import re

HOOK, END, FRAG, SLOT = "//@@hook ", "//@@end ", "//@@frag ", "//@@slot "
SLOTS = ("Sim.members", "SimP.members", "Adj.members", "Hand.members", "SimNT.members", "SimNT.hand", "Hand.defer")
EXT_RANK = 10000
RANKS = {
    "world.load": {
        "world_params.torso": 10,
        "body_params.inertial": 15,
        "world_params.pw": 20,
        "world_params.dampw": 30,
        "actuator_gains.ptr": 40,
        "floss.ptr": 50,
        "material.load": 60,
        "world_params.musw": 70,
        "world_params.gpw": 80,
        "body_params.iw": 84,
        "body_params.sole": 86,
        "terrain.objects": 100,
    },
    "split.to_hand.dof": {
        "world_params.dampw": 10,
        "actuator_gains.akvw": 20,
        "floss.flossw": 30,
    },
    "split.to_hand": {
        "material.mu": 10,
        "world_params.musw": 20,
    },
    "split.from_hand.ptr": {
        "world_params.dampw": 10,
        "actuator_gains.akvw": 20,
        "floss.flossw": 30,
        "material.mu": 40,
        "world_params.musw": 50,
    },
    "split.from_hand": {
        "bam.state": 10,
    },
    "ccd.to_hand": {
        "object_pool.opl": 10,
        "object_size.osz": 20,
    },
    "adj.init": {
        "terrain.omg": 10,
        "terrain.ovbar": 20,
        "bam.state": 30,
        "muscle.act": 40,
    },
    "adj.record.load": {
        "bam.rows": 10,
    },
    "adj.output": {
        "bam.state": 10,
        "muscle.act": 20,
    },
}
MEMBER_RANKS = {
    "material.mu": 10,
    "world_params.musw": 20,
    "world_params.pw": 30,
    "actuator_gains.ptr": 40,
    "floss.ptr": 50,
    "bam.state": 60,
    "object_pool.opl": 70,
    "object_size.osz": 80,
}
for _s in SLOTS:
    RANKS[_s] = MEMBER_RANKS


def _head(name):
    return SLOT if name in SLOTS else HOOK


def site(name, indent=""):
    """The marker lines of a site of hook name (base text)."""
    return f"{indent}{_head(name)}{name}\n{indent}{END}{name}\n"


def rank(hook, key):
    """The frozen rank of built-in fragment key at hook."""
    return RANKS[hook][key]


def count(src, name):
    """The number of sites of hook name in src."""
    return len(re.findall(r"^[ \t]*" + re.escape(_head(name) + name) + r"\n", src, flags=re.M))


def put_members(src, slots, text, key, label=""):
    """src with member lines text in each slot of slots (one site each), at MEMBER_RANKS[key]."""
    for s in slots:
        src = put(src, s, text, MEMBER_RANKS[key], 1, label or key)
    return src


def put(src, name, text, rank, n=None, label=""):
    """src with fragment text (whole lines) at every site of hook name, ordered by rank; n: the expected number of
    sites (None: at least one). RuntimeError where the sites are not found as expected."""
    if text and not text.endswith("\n"):
        raise ValueError(f"hooks.put({name!r}): a fragment is whole lines")
    head = re.compile(r"^[ \t]*" + re.escape(_head(name) + name) + r"\n", flags=re.M)
    tail = re.compile(r"^[ \t]*" + re.escape(END + name) + r"\n", flags=re.M)
    tag = re.compile(r"^[ \t]*" + re.escape(FRAG + name + " ") + r"(-?\d+)\n", flags=re.M)
    sites = list(head.finditer(src))
    if (n is not None and len(sites) != n) or not sites:
        raise RuntimeError(f"hooks.put{' (' + label + ')' if label else ''}: hook {name!r} found {len(sites)} times, "
                           f"expected {n if n is not None else 'at least 1'}")
    out, last = [], 0
    for h in sites:
        t = tail.search(src, h.end())
        if t is None or (head.search(src, h.end(), t.start()) is not None):
            raise RuntimeError(f"hooks.put: hook {name!r} has no end marker after a site")
        pos = t.start()
        for g in tag.finditer(src, h.end(), t.start()):
            if int(g.group(1)) > rank:
                pos = g.start()
                break
        out.append(src[last:pos])
        out.append(f"{FRAG}{name} {int(rank)}\n{text}")
        last = pos
    out.append(src[last:])
    return "".join(out)


ISITE, IFRAG = "/*@@site:", "/*@@frag:"


def isite(name):
    """The marker of an inline site of hook name (base text, inside a line)."""
    return f"{ISITE}{name}*/"


def put_inline(src, name, text, rank, n=None, label="", wrap=False):
    """src with text (part of a line, no newline) at every inline site of hook name, ordered by rank as put()'s
    fragments; n: the expected number of sites (None: at least one). wrap: text may break the line (a site with one
    fragment only: features.channels)."""
    if ("\n" in text and not wrap) or not text:
        raise ValueError(f"hooks.put_inline({name!r}): an inline fragment is non-empty and has no newline")
    mark = isite(name)
    tag = re.compile(re.escape(f"{IFRAG}{name}:") + r"(-?\d+)\*/")
    sites = [mt.start() for mt in re.finditer(re.escape(mark), src)]
    if (n is not None and len(sites) != n) or not sites:
        raise RuntimeError(f"hooks.put_inline{' (' + label + ')' if label else ''}: hook {name!r} found {len(sites)} "
                           f"times, expected {n if n is not None else 'at least 1'}")
    out, last = [], 0
    for t in sites:
        pos = t
        for g in tag.finditer(src, src.rfind("\n", 0, t) + 1, t):
            if int(g.group(1)) > rank:
                pos = g.start()
                break
        out.append(src[last:pos])
        out.append(f"{IFRAG}{name}:{int(rank)}*/{text}")
        last = pos
    out.append(src[last:])
    return "".join(out)


VARIANT_SITES = {
    "adj.record.load.w2": ("adj.record.load",
                           "#if DK_ADJ_WARPS == 2  // (bam_hooks.two_warps: the one-warp branch has them)\n"
                           "  __syncwarp();\n", "#endif\n"),
}


def site_text(src, name):
    """The fragments (whole lines, without their tags) at the one site of hook name in src."""
    head = re.compile(r"^[ \t]*" + re.escape(_head(name) + name) + r"\n", flags=re.M)
    tail = re.compile(r"^[ \t]*" + re.escape(END + name) + r"\n", flags=re.M)
    sites = list(head.finditer(src))
    if len(sites) != 1:
        raise RuntimeError(f"hooks.site_text: hook {name!r} found {len(sites)} times, expected 1")
    t = tail.search(src, sites[0].end())
    body = src[sites[0].end():t.start()]
    return re.sub(r"^[ \t]*" + re.escape(FRAG + name + " ") + r"-?\d+\n", "", body, flags=re.M)


def fill_variant(src, name):
    """src with variant site name (VARIANT_SITES) holding its primary site's fragments inside the variant's guard;
    src unchanged where the primary site has none."""
    primary, open_, close = VARIANT_SITES[name]
    body = site_text(src, primary)
    return put(src, name, open_ + body + close, 0, 1, "variant") if body else src


OWN, OWNER = "//@@own ", "//@@owner "
OWN_SITES = {
    "actuator.force_model": ("actuator.force_model", "actuator.force_model.adj"),
}


def own_site(name, body, indent=""):
    """Base text: body (whole lines, the default owner's code) as exclusive site name."""
    return f"{indent}{OWN}{name}\n{body}{indent}{END}{name}\n"


def owner(src, name):
    """The model owning exclusive site name in src (None: the default)."""
    m = re.search(r"^[ \t]*" + re.escape(OWNER + name + " ") + r"(\S+)\n", src, flags=re.M)
    return m.group(1) if m else None


def own(src, name, model, fn, label=""):
    """src with exclusive site name's code replaced by fn(default code) (whole lines), owned by model; RuntimeError
    where the site is not found once or another model owns it."""
    head = re.compile(r"^[ \t]*" + re.escape(OWN + name) + r"\n", flags=re.M)
    tail = re.compile(r"^[ \t]*" + re.escape(END + name) + r"\n", flags=re.M)
    sites = list(head.finditer(src))
    if len(sites) != 1:
        raise RuntimeError(f"hooks.own{' (' + label + ')' if label else ''}: exclusive site {name!r} found "
                           f"{len(sites)} times, expected 1")
    have = owner(src, name)
    if have is not None:
        raise RuntimeError(f"hooks.own: exclusive site {name!r} owned by {have}, not also by {model}")
    t = tail.search(src, sites[0].end())
    if t is None:
        raise RuntimeError(f"hooks.own: exclusive site {name!r} has no end marker")
    new = fn(src[sites[0].end():t.start()])
    if new and not new.endswith("\n"):
        raise ValueError(f"hooks.own({name!r}): the owner's code is whole lines")
    return src[:sites[0].end()] + f"{OWNER}{name} {model}\n" + new + src[t.start():]


_MARK_LINE = re.compile(r"^[ \t]*//@@[^\n]*\n", flags=re.M)
_MARK_INLINE = re.compile(r"/\*@@[^*\n]*\*/")


def strip(src):
    """src with its accessors rendered (features.accessors.render), without its marker lines and inline markers."""
    from nablaengine.features import accessors
    return _MARK_INLINE.sub("", _MARK_LINE.sub("", accessors.render(src)))


SITES = {"world.load": (1, 4), "adj.record.load": (1, 0), "adj.record.load.w2": (1, 0), "ccd.to_hand": (0, 1), "adj.init": (1, 0), "adj.output": (1, 0), "split.to_hand": (0, 1), "split.from_hand": (0, 1), **{s: (1, 0) for s in SLOTS}}
INLINE_SITES = {"split.to_hand.dof": (0, 1), "split.from_hand.ptr": (0, 1)}
CHANNEL_SITES = {"act": (0, 13)}


def check_sites(src, host):
    """RuntimeError unless src (a unit's text before strip: the engine text, with the host kernels where host) has
    every hook's sites: a variant pass that loses or duplicates a marker line is caught here."""
    for name, (ne, nh) in SITES.items():
        k, want = count(src, name), ne + (nh if host else 0)
        n_end = len(re.findall(r"^[ \t]*" + re.escape(END + name) + r"\n", src, flags=re.M))
        if k != want or n_end != want:
            raise RuntimeError(f"features.hooks: hook {name!r} has {k} sites ({n_end} ends) in the unit, expected "
                               f"{want}")
    for slot, names in OWN_SITES.items():
        for name in names:
            k = len(re.findall(r"^[ \t]*" + re.escape(OWN + name) + r"\n", src, flags=re.M))
            if k != 1:
                raise RuntimeError(f"features.hooks: exclusive site {name!r} (slot {slot}) has {k} sites in the unit, "
                                   "expected 1")
    for name, (ne, nh) in CHANNEL_SITES.items():
        k = len([m for m in re.finditer(re.escape(ISITE + name + ".") + r"\w+(?:\.\w+)*\*/", src)])
        want = ne + (nh if host else 0)
        if k != want:
            raise RuntimeError(f"features.hooks: channel {name!r} has {k} sites in the unit, expected {want}")
    for name, (ne, nh) in INLINE_SITES.items():
        k, want = src.count(isite(name)), ne + (nh if host else 0)
        if k != want:
            raise RuntimeError(f"features.hooks: inline hook {name!r} has {k} sites in the unit, expected {want}")


def has_markers(src):
    return _MARK_LINE.search(src) is not None or _MARK_INLINE.search(src) is not None
