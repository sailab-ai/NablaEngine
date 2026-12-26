"""Accessors: named expressions in the engine's CUDA text, rendered last."""
import re

DEFAULTS = {
    "dof_damping": "c_damp[{0}]",
    "dof_armature": "c_armature[{0}]",
    "act_kp": "c_kp[{0}]",
    "act_kq": "c_kq[{0}]",
    "act_kv": "c_kv[{0}]",
    "row_floss": "c_floss[s.efc_a[{0}]]",
    "gravity": "c_grav[{0}]",
}
DECL = "//@@acc "
_PH = re.compile(r"@@acc:(\w+)\((.*?)\)@@")
_DECL = re.compile(r"^[ \t]*//@@acc (\w+) ([^\n]*)\n", flags=re.M)


def acc(name, *args):
    """The placeholder of accessor name with arguments args (strings)."""
    if name not in DEFAULTS:
        raise KeyError(f"features.accessors: unknown accessor {name!r}")
    return f"@@acc:{name}({', '.join(args)})@@"


def count(src, name, *args):
    """The number of placeholders of accessor name in src (with exactly the arguments args, if given)."""
    if args:
        return src.count(acc(name, *args))
    return sum(1 for m in _PH.finditer(src) if m.group(1) == name)


def overrides(src):
    """{name: template} of the overrides declared in src; RuntimeError on two different templates for one name."""
    out = {}
    for m in _DECL.finditer(src):
        name, tpl = m.group(1), m.group(2)
        if name not in DEFAULTS:
            raise RuntimeError(f"features.accessors: override of unknown accessor {name!r}")
        if out.get(name, tpl) != tpl:
            raise RuntimeError(f"features.accessors: accessor {name!r} overridden twice ({out[name]!r}, {tpl!r})")
        out[name] = tpl
    return out


def override(src, name, template):
    """src with the override of accessor name declared (a marker line at its start); the same declaration twice is
    kept once, a different one raises."""
    if name not in DEFAULTS:
        raise KeyError(f"features.accessors: unknown accessor {name!r}")
    have = overrides(src).get(name)
    if have == template:
        return src
    if have is not None:
        raise RuntimeError(f"features.accessors: accessor {name!r} overridden twice ({have!r}, {template!r})")
    return f"{DECL}{name} {template}\n" + src


def _split(args):
    out, depth, cur = [], 0, []
    for ch in args:
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
            continue
        depth += ch in "([{"
        depth -= ch in ")]}"
        cur.append(ch)
    out.append("".join(cur).strip())
    return out


def render(src):
    """src with every placeholder replaced by its override (overrides(src)) or its default; the declaration lines
    stay (strip removes them)."""
    tpl = {**DEFAULTS, **overrides(src)}

    def sub(m):
        name = m.group(1)
        if name not in tpl:
            raise RuntimeError(f"features.accessors: unknown accessor {name!r} in the text")
        return tpl[name].format(*_split(m.group(2)))
    return _PH.sub(sub, src)


def finish(src):
    """src rendered, without the override declarations: a text compiled as it is (no features.hooks.strip)."""
    return _DECL.sub("", render(src))
