"""End the forest Newton solve after K consecutive steps that changed no row's zone ($DK_NEWTON_ZONE_STOP=K; default
1 since 2026-12-06; 0: the text unchanged, the previous default). K = 1 stops right after the first such step; K >= 2 keeps a
per-world count of consecutive zone-preserving steps (reset by a step that changes a zone) and stops when it reaches K."""
import os

VAR = "DK_NEWTON_ZONE_STOP"
CONV = "    conv = UNIFORM(improvement < tol || scale * gn < tol);\n"
LOOP = "  bool conv = false, zchanged = rec && iterations <= 0, refact = zchanged, zsame = false;\n"


def k():
    """$DK_NEWTON_ZONE_STOP as K (default 1; 0: off)."""
    v = (os.environ.get(VAR) or "1").strip()
    if not v.isdigit():
        raise ValueError(f"${VAR}={v!r}: a non-negative integer")
    return int(v)


def on():
    return k() > 0


def _rep(src, a, b):
    if src.count(a) != 1:
        raise RuntimeError(f"forest_engine.zone_stop: anchor found {src.count(a)} times: {a[:60]!r}")
    return src.replace(a, b)


def apply(src, m=None):
    """adjoint.cuda_source's text with the zone stop where on(); else src."""
    K = k()
    if K == 0:
        return src
    if K == 1:
        return _rep(src, CONV, CONV + "    conv = conv || zsame;  // (DK_NEWTON_ZONE_STOP) no row changed its zone: the "
                    "step reached the minimizer\n")
    src = _rep(src, LOOP, LOOP + "  int zrun = 0;  // (DK_NEWTON_ZONE_STOP) consecutive steps that changed no zone\n")
    return _rep(src, CONV, CONV + "    zrun = zsame ? zrun + 1 : 0;  // (DK_NEWTON_ZONE_STOP)\n"
                f"    conv = conv || zrun >= {K};\n")
