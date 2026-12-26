"""Experimental reverse-pass ablations of the forest engine (research: which parts of the backward matter). Each is a
text edit of the final library units (jax_ffi.library_sources, last), on only where its environment switch is set to
1; otherwise the units are unchanged (byte-identical, so the FFI cache key too). They change results bitwise and are
for research only (docs/configuration.md):"""
import os
import re

SWITCHES = ("DK_ABLATE_FREEZE_GEOM", "DK_ABLATE_PLAIN_ROUND", "DK_ABLATE_STALE_LH", "DK_ABLATE_REFACT_ALWAYS")
_FB = "s.fb[rb][k] += f[k]; s.tb[rb][k] += t[k];"
_ROUND = ("#define RMUL(a, b) __fmul_rn((a), (b))\n#define RADD(a, b) __fadd_rn((a), (b))\n"
          "#define RSUB(a, b) __fsub_rn((a), (b))\n")
_ROUND_NEW = ("#define RMUL(a, b) ((a) * (b))  // (DK_ABLATE_PLAIN_ROUND)\n#define RADD(a, b) ((a) + (b))\n"
              "#define RSUB(a, b) ((a) - (b))\n")
_FMA = re.compile(r"#define RFMA\(a, b, c\) __fmaf_rn\(\(a\), \(b\), \(c\)\)[^\n]*\n"
                  r"#define RFMS\(a, b, c\) __fmaf_rn\(-\(a\), \(b\), \(c\)\)[^\n]*\n")
_FMA_NEW = "#define RFMA(a, b, c) ((a) * (b) + (c))\n#define RFMS(a, b, c) ((c) - (a) * (b))\n"
_REFACT = re.compile(r"\n        refact = zchanged[^;\n]*;[^\n]*\n")


def active():
    return [k for k in SWITCHES if os.environ.get(k) == "1"]


def _freeze(src):
    head = "void adj_contacts(Adj& s, int lane, float* dbg_in) {"
    i = src.find(head)
    if i < 0:
        return src, 0
    j = src.index("\n}\n", i)
    body = src[i:j]
    n = body.count(_FB)
    body = body.replace(_FB, "(void)f; (void)t; /* DK_ABLATE_FREEZE_GEOM: no pose cotangents from the contacts */")
    return src[:i] + body + src[j:], n


def apply(units):
    """units ({name: text}) with the active ablations (in place, also returned); RuntimeError where an edit finds
    nothing to edit in the whole library."""
    on = active()
    if not on:
        return units
    if "DK_ABLATE_STALE_LH" in on and "DK_ABLATE_REFACT_ALWAYS" in on:
        raise ValueError("forest_engine.ablate: DK_ABLATE_STALE_LH and DK_ABLATE_REFACT_ALWAYS exclude each other")
    hits = dict.fromkeys(on, 0)
    for name, src in list(units.items()):
        if not name.endswith(".cu"):
            continue
        if "DK_ABLATE_FREEZE_GEOM" in on:
            src, n = _freeze(src)
            hits["DK_ABLATE_FREEZE_GEOM"] += n
        if "DK_ABLATE_PLAIN_ROUND" in on and _ROUND in src:
            src, n = _FMA.subn(_FMA_NEW, src.replace(_ROUND, _ROUND_NEW))
            hits["DK_ABLATE_PLAIN_ROUND"] += 1 + n
        if "DK_ABLATE_STALE_LH" in on:
            src, n = _REFACT.subn("\n        refact = false;  // (DK_ABLATE_STALE_LH)\n", src)
            hits["DK_ABLATE_STALE_LH"] += n
        if "DK_ABLATE_REFACT_ALWAYS" in on:
            src, n = _REFACT.subn("\n        refact = true;  // (DK_ABLATE_REFACT_ALWAYS)\n", src)
            hits["DK_ABLATE_REFACT_ALWAYS"] += n
        units[name] = src
    for k, n in hits.items():
        if not n:
            raise RuntimeError(f"forest_engine.ablate: {k} found nothing to edit")
    return units
