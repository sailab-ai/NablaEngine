"""Channels: per-world arrays a feature passes through the engine's kernels and device functions (their parameters
and arguments), instead of each feature editing the signatures and calls."""
import re
from dataclasses import dataclass

from nablaengine.features import hooks


@dataclass(frozen=True)
class Channel:
    """A channel: name, and per role ("in", "out") its parameter declaration and its argument name."""
    name: str
    decl: dict
    arg: dict


ACT = Channel("act", decl={"in": "const float* bam", "out": "float* obam"}, arg={"in": "bam", "out": "obam"})
ROLES = {"in": ("in",), "out": ("out",), "io": ("in", "out")}
_SITE = re.compile(re.escape(hooks.ISITE) + r"(\w+)\.(decl|call)\.(in|out|io)(?:\.(lead|wrap))?\*/")
_RANK = 10


def sites(src, name):
    """[(site name, kind, roles, style)] of channel name's sites in src (each distinct site name once)."""
    out = {}
    for m in _SITE.finditer(src):
        if m.group(1) == name:
            site = m.group(0)[len(hooks.ISITE):-2]
            out[site] = (site, m.group(2), ROLES[m.group(3)], m.group(4))
    return list(out.values())


def _text(ch, kind, roles, style):
    words = [(ch.decl if kind == "decl" else ch.arg)[r] for r in roles]
    body = ", ".join(words)
    if style == "lead":
        return body + ", "
    if style == "wrap":
        return ",\n             " + body
    return ", " + body


def render(src, ch, owner):
    """src with channel ch's parameters and arguments at all of its sites, for owner (the channel's one owner):
    RuntimeError where the channel has no site or another owner has rendered it."""
    found = sites(src, ch.name)
    if not found:
        raise RuntimeError(f"features.channels: channel {ch.name!r} has no site in the text")
    tag = f"{hooks.IFRAG}{ch.name}."
    if tag in src:
        raise RuntimeError(f"features.channels: channel {ch.name!r} already has an owner, not also {owner}")
    for site, kind, roles, style in found:
        src = hooks.put_inline(src, site, _text(ch, kind, roles, style), _RANK, None, owner, wrap=style == "wrap")
    return src
