"""The world-pointer threading service: a per-world pointer (the object's size osz, the object pool's slots opl) that
functions read without the state `s` is threaded through the CUDA text's call graph."""
import re

POINTERS = {
    "osz": (("GSZ(", "GIX("), "const float* osz, ", "\n  const float* osz = s.pw + PW_OSIZE;  // (object_size)",
            "object_size"),
    "opl": (("GSZ(", "GIX(", "GPOS(", "GQUAT(", "PON(", "GRB("), "const float* opl, ",
            "\n  const float* opl = s.pw + PW_OPOOL;  // (object_pool)", "object_pool"),
}
MARK = "//@@thread "
_MARK = re.compile(r"^//@@thread (\w+)\n", flags=re.M)

_FN = re.compile(r"(?:__device__|__global__)[^;{}()#]*?\b([A-Za-z_]\w*)\s*\(")


def _close(src, i, o, c):
    d = 0
    for j in range(i, len(src)):
        if src[j] == o:
            d += 1
        elif src[j] == c:
            d -= 1
            if d == 0:
                return j + 1
    raise RuntimeError("features.threading: unbalanced text")


def _mask(src):
    out, stack = [], []
    for line in src.split("\n"):
        t = line.strip()
        if t.startswith("#"):
            d = t[1:].split()[0] if len(t) > 1 and t[1:].split() else ""
            if d in ("if", "ifdef", "ifndef"):
                stack.append(False)
            elif d in ("elif", "else") and stack:
                stack[-1] = True
            elif d == "endif" and stack:
                stack.pop()
            out.append(" " * len(line))
        elif any(stack):
            out.append(" " * len(line))
        else:
            i = line.find("//")
            out.append(line if i < 0 else line[:i] + " " * (len(line) - i))
    return "\n".join(out)


def functions(src):
    """[(name, start, params (a, b), body (a, b) or None for a prototype)] of the __device__ / __global__ functions
    (positions in src; found in _mask(src): the #if branches only)."""
    src = _mask(src)
    out, pos = [], 0
    while True:
        mt = _FN.search(src, pos)
        if not mt:
            return out
        p0 = mt.end() - 1
        p1 = _close(src, p0, "(", ")")
        k = p1
        while k < len(src) and src[k] not in "{;=":
            k += 1
        if k >= len(src) or src[k] == "=":
            pos = p1
            continue
        if src[k] == ";":
            out.append((mt.group(1), mt.start(), (p0 + 1, p1 - 1), None))
            pos = k + 1
            continue
        b1 = _close(src, k, "{", "}")
        out.append((mt.group(1), mt.start(), (p0 + 1, p1 - 1), (k + 1, b1 - 1)))
        pos = b1


def _calls(body, names):
    return any(re.search(r"\b" + re.escape(n) + r"\s*\(", body) for n in names)


def _has_state(params):
    return re.search(r"&\s*s\s*(,|$)", params.strip()) is not None


def _aliases(src, names):
    out = set()
    for a, f in re.findall(r"^#define (\w+) (\w+)\b", src, flags=re.M):
        if f in names:
            out.add(a)
    return out


def thread(src, tokens, arg, name, local, label):
    """src with a pointer threaded through the functions that need it (fixed point over the call graph): a function
    whose body has one of tokens, or calls a function that takes the pointer, defines it locally (local: the text
    inserted at its body's start) when it has the state `s` (_has_state), else takes it as its first parameter (arg,
    e.g. "const float* osz, "), and every call of a taking function passes it on (name + ", "). A kernel (__global__)
    that would need it raises (label: the caller's name in the message)."""
    fns = functions(src)
    takes, local_ = set(), set()
    while True:
        names = takes | _aliases(src, takes)
        changed = False
        for fn, start, (pa, pb), body in fns:
            if body is None or fn in takes or fn in local_:
                continue
            b = src[body[0]:body[1]]
            if any(t in b for t in tokens) or _calls(b, names):
                if "__global__" in src[start:pa]:
                    raise RuntimeError(f"{label}: kernel {fn} needs {name}")
                if _has_state(src[pa:pb]):
                    local_.add(fn)
                else:
                    takes.add(fn)
                    changed = True
        if not changed:
            break
    names = takes | _aliases(src, takes)
    edits = []
    for fn, start, (pa, pb), body in fns:
        if fn in takes:
            edits.append((pa, 0, arg))
        if body is not None and fn in local_:
            edits.append((body[0], 0, local))
    if names:
        call = re.compile(r"\b(" + "|".join(sorted(map(re.escape, names), key=len, reverse=True)) + r")(\s*\()")
        heads = {pa for fn, _, (pa, _b), _ in fns if fn in takes}
        for mt in call.finditer(src):
            if mt.end() in heads:
                continue
            edits.append((mt.end(), 0, name + ", "))
    for pos, n, ins in sorted(edits, key=lambda e: e[0], reverse=True):
        src = src[:pos] + ins + src[pos + n:]
    return src


def need(src, name):
    """src with pointer name (POINTERS) declared (once)."""
    if name not in POINTERS:
        raise KeyError(f"features.threading: unknown pointer {name!r}")
    return src if (MARK + name + "\n") in src else MARK + name + "\n" + src


def declared(src):
    return [n for n in POINTERS if (MARK + n + "\n") in src]


def run(src):
    """src with the declared pointers threaded (POINTERS' order) and the declarations removed."""
    names = declared(src)
    src = _MARK.sub("", src)
    for n in names:
        tokens, arg, local, label = POINTERS[n]
        src = thread(src, tokens, arg, n, local, label)
    return src
