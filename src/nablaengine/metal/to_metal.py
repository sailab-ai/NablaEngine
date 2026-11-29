"""Translate the engine's generated CUDA source (forward + adjoint device code) into Metal Shading
Language. The physics text is not rewritten; the translation is mechanical:"""
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
THREAD_REFS = {"CapCap", "EllLs", "CSink", "DSink", "CGeom", "GJKResult", "Polytope", "Simplex", "SupportPoint", "MultiBuf", "f3",
               "HfCand", "HfCon", "HfEmitAll", "HfEmitOne", "RF", "D1", "DN", "real", "CcdWit", "CyBuf", "CyRec", "Sink"}
TYPED_PTR_FUNCS = {}
THREAD_PTR_TYPES = {"real", "RF", "D1", "DN"}
ANY_SPACE_PTR_TYPES = set()
TWO_SPACE_TEMPLATES = {"S", "E"}
DEVICE_REFS = {"Hand"}


def fn_text(src, name):
    """The text of a function or kernel: from its declaration (`__global__ ... name(` / `__device__ ... name(`) to its
    closing brace."""
    m = re.search(rf"(?:__global__|__device__)[^;{{}}]*?\b{name}\(", src)
    j = src.index("{", m.end())
    depth, k = 1, j + 1
    while depth:
        depth += {"{": 1, "}": -1}.get(src[k], 0)
        k += 1
    i = src.rindex("\n", 0, m.start()) + 1
    if src[i:m.start()].lstrip().startswith("template"):
        pass
    elif src[src.rindex("\n", 0, i - 1) + 1:i].lstrip().startswith("template"):
        i = src.rindex("\n", 0, i - 1) + 1
    return src[i:k]


def cut(src, split=False):
    """(device text, {kernel name: source}, loader lines). split: also the split forward (SimP / SimN / Hand, the
    per-world halves, k_pre and k_post); its post_world (SimN or Hand::big on raw shared memory) is left out, k_post
    calls post_world_on on the kernel's threadgroup SimN (see SPLIT_DEFINES)."""
    a = src.index("// The split forward (host.py: k_pre, k_post, dk_forward_split)")
    b = src.index("#ifndef DK_ADJ_NORMAL")
    c = src.index("// the adjoint of one control step (nsub substeps) per world")
    dev = src[:a] + (src[a:b] if split else "") + src[b:c]
    names = ["k_substep", "k_adjoint"] + (["k_pre", "k_post"] if split else [])
    ccd = split and "__global__ void SPLIT_PRE_BOUNDS k_pre_a(" in src and re.search(r"^#define HAS_DEFER [1-9]", src, flags=re.M)
    if ccd:
        names += ["k_pre_a", "k_ccd"]
    kin = "void __launch_bounds__(32 * KIN_WPB) k_kin(" in src
    if kin:
        names += ["k_kin", "k_kin_vjp"]
        for n in ("k_kin", "k_kin_vjp"):
            dev = dev.replace(fn_text(src, n), "")
        dev = re.sub(r"static inline unsigned kin_grid\(int nw\)[^\n]*\n", "", dev)
    if "__global__ void k_terrain_rays(" in src:
        names.append("k_terrain_rays")
        dev = dev.replace(fn_text(src, "k_terrain_rays"), "")
    kernels = {n: fn_text(src, n) for n in names}
    if split:
        r0 = src.index("#ifndef DK_SPLIT_ORDER")
        r1 = src.index("// work memory of dk_forward_split")
        region = src[r0:r1]
        for n in ("k_pre", "k_post", "post_world") + (("k_pre_a", "k_ccd") if ccd else ()):
            region = region.replace(fn_text(src, n), "")
        dev += region

    l0 = src.index("std::vector<float> cf = readf(path,")
    l0 = src.index("\n", src.index("const float* p = cf.data();", l0)) + 1
    l1 = src.index("#define IN(name, n)")
    return dev, kernels, src[l0:l1]


def adj_union_to_device(dev, tags=("UA",)):
    """DK_METAL_ADJ_DEVICE=1 (UA; UB cannot move: the device code selects between its zr and the threadgroup z in one
    expression): struct Adj's unions (UA: the tree sweeps' cotangents, the record's factor
    L, a few vectors, about 4 KB of the G1's 10 KB; UB: the forward quantities of A3-A4 / the contacts' geom poses and
    P, 1.5 KB) moved to a per-world record AdjDev in a device buffer (their layouts and overlaps unchanged); Adj keeps
    pointer members of the same names, set by the kernel, so the device code is unchanged and the results are bitwise
    the same. A smaller threadgroup state lets more worlds share a GPU core."""
    i = dev.index("struct Adj {")
    blocks, names, ptrs = [], [], []
    for tag in tags:
        a = dev.index(f"  union {{  // {tag}\n", i)
        depth, k = 0, a
        while True:
            c = dev[k]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        e = dev.index("\n", k) + 1
        block = dev[a:e]
        for line in block.split("\n"):
            code = line.split("//")[0].strip()
            m = re.match(r"float\s+(.*);$", code)
            if not m:
                continue
            for d in split_top(m.group(1)):
                mm = re.match(r"(\w+)\s*\[[^\]]+\](.*)$", d)
                name, rest = mm.group(1), mm.group(2).strip()
                ptrs.append(f"  device float (*{name}){rest};" if rest else f"  device float* {name};")
                names.append(name)
        blocks.append(block)
        dev = dev[:a] + f"  // ({tag} in the device record AdjDev: to_metal.py DK_METAL_ADJ_DEVICE)\n" + dev[e:]
    rec = "struct AdjDev {  // (to_metal.py DK_METAL_ADJ_DEVICE: unions of Adj, one record per world in a device buffer)\n" + "".join(blocks) + "};\n"
    j = dev.index("\n};\n", i)
    dev = dev[:i] + rec + dev[i:j] + "\n  // the moved unions' members (DK_METAL_ADJ_DEVICE), pointing into this world's AdjDev\n" + "\n".join(ptrs) + dev[j:]
    return dev, names


def device_members(dev):
    """The split states' pointer members (SimNT, SimP: into Hand and the kernel buffers) as device pointers."""
    out = dev
    for head in ("struct SimNT {", "struct SimP {"):
        i = out.index(head)
        j = out.index("\n};", i)
        body = out[i:j].split("\n")
        for t, line in enumerate(body[1:], 1):
            code = line.split("//")[0]
            m = re.match(r"(\s*)((?:const\s+)?(?:float|int2|int|unsigned char|signed char|unsigned long long|unsigned short|unsigned)\b)\s*(.*?);(.*)$", line)
            if "*" in code and m:
                ind, typ, decls, rest = m.groups()
                ds = split_top(decls)
                ptr = [d for d in ds if d.startswith(("*", "(*"))]
                plain = [d for d in ds if not d.startswith(("*", "(*"))]
                body[t] = f"{ind}device {typ} {', '.join(ptr)};" + (f" {typ} {', '.join(plain)};" if plain else "") + rest
        out = out[:i] + "\n".join(body) + out[j:]
    out, n = re.subn(r"\n\s*SimNfull big;[^\n]*", "", out)
    if n != 1:
        raise ValueError("Hand::big")
    return out


FOREST = [False]


def preprocess(text, extra=()):
    text = text.replace("#include <cuda_runtime.h>", "")
    import os
    defs = list(extra) + [f"-D{d}" for d in os.environ.get("DK_DEFINES", "").split()]
    if (os.environ.get("DK_METAL_NEWTON_REUSE", "1") != "0" and not any(d.startswith("-DNEWTON_REUSE") for d in defs)
            and not FOREST[0]):
        defs.append("-DNEWTON_REUSE=1")
    r = subprocess.run(["clang", "-E", "-P", "-x", "c++", "-std=c++17", "-w", *defs, "-"], input=text, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr[-3000:])
    return "\n".join(line for line in r.stdout.splitlines() if not line.lstrip().startswith("#pragma")) + "\n"


def decode_constants(loader, consts):
    """{symbol: (ctype, values)} by running the host loader's lines on consts.bin."""
    out, p = {}, 0
    for line in loader.splitlines():
        line = line.strip()
        if not line:
            continue
        m = re.fullmatch(r"cudaMemcpyToSymbol\((\w+), p, (\d+)\); p \+= (\d+);", line)
        if m:
            n = int(m.group(3)); assert int(m.group(2)) == 4 * n
            out[m.group(1)] = ("float", consts[p:p + n].astype(np.float32)); p += n
            continue
        m = re.fullmatch(r"\{ static int (\w+)\[(\d+)\]; for \(int i = 0; i < \d+; i\+\+\) \1\[i\] = \(int\)p\[i\]; "
                         r"cudaMemcpyToSymbol\((\w+), \1, (\d+)\); p \+= (\d+); \}", line)
        if m:
            n = int(m.group(2))
            out[m.group(3)] = ("int", consts[p:p + n].astype(np.int64)); p += int(m.group(5))
            continue
        m = re.fullmatch(r"\{ static unsigned int (\w+)\[(\d+)\]; for \(int i = 0; i < \d+; i\+\+\) \1\[i\] = \(unsigned int\)p\[2 \* i\] "
                         r"\| \(\(unsigned int\)p\[2 \* i \+ 1\] << 16\); cudaMemcpyToSymbol\((\w+), \1, (\d+)\); p \+= (\d+); \}", line)
        if m:
            n = int(m.group(2))
            v = consts[p:p + 2 * n].astype(np.int64)
            out[m.group(3)] = ("uint", v[0::2] | (v[1::2] << 16)); p += int(m.group(5))
            continue
        raise ValueError(f"loader line not understood: {line[:160]}")
    assert p == len(consts), (p, len(consts))
    return out


def flit(x):
    x = float(x)
    if x != x or x in (float("inf"), float("-inf")):
        raise ValueError("non-finite model constant")
    s = "%.9g" % x
    return (s if any(c in s for c in ".en") else s + ".0") + "f"


def constants_text(dev, consts):
    """Remove the `__device__ T a[..], b[..];` declarations and return (text, definitions of the constant arrays)."""
    decl_type, pieces, pos = {}, [], 0
    for m in re.finditer(r"__device__\s+([^;(){}]+);", dev):
        body = m.group(1)
        t = re.match(r"((?:unsigned |signed )?(?:long long|int|float|char|short))\s+(.*)", body, re.S)
        if not t:
            raise ValueError(f"global not understood: {body[:80]}")
        for name in re.findall(r"(\w+)\s*\[", t.group(2)):
            decl_type[name] = t.group(1)
        pieces.append(dev[pos:m.start()]); pos = m.end()
    pieces.append(dev[pos:])
    defs = []
    for name, (ct, vals) in consts.items():
        if name not in decl_type:
            raise ValueError(f"constant {name} has no declaration")
        dt = decl_type[name]
        if dt == "unsigned long long":  # (nb64: more than 32 bodies) the loader copies 32-bit words: low, high per entry
            assert len(vals) % 2 == 0, name
            vals = [int(lo) | int(hi) << 32 for lo, hi in zip(vals[0::2], vals[1::2])]
        if dt == "float":
            body = ", ".join(flit(v) for v in vals)
        else:
            sfx = "ul" if dt == "unsigned long long" else "u" if dt.startswith("unsigned") else ""
            body = ", ".join(str(int(v)) + sfx for v in vals)
        mt = {"float": "float", "int": "int", "unsigned int": "uint", "unsigned long long": "ulong"}[dt]
        defs.append(f"constant {mt} {name}[{max(len(vals), 1)}] = {{{body if len(vals) else '0'}}};")
    missing = [n for n in decl_type if n not in consts and not n.startswith(("g_prof", "g_aprof"))]
    if missing:
        raise ValueError(f"declared but not loaded: {missing}")
    return "".join(pieces), "\n".join(defs) + "\n"


def split_params(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "," and depth == 0:
            out.append(cur); cur = ""
            continue
        depth += {"(": 1, "[": 1, "<": 1, ")": -1, "]": -1, ">": -1}.get(ch, 0)
        cur += ch
    if cur.strip():
        out.append(cur)
    return [p.strip() for p in out]


def t_by_value(params, t):
    """Whether a function parameter of type t (const t, t) by value deduces template parameter t."""
    return any(re.fullmatch(rf"(const\s+)?{t}\s+\w+(\s*=.*)?", p.strip()) for p in params)


def rewrite_functions(dev):
    """Address spaces on every device function's parameters."""
    out, pos, n_fn, n_ptr = [], 0, 0, 0
    for m in re.finditer(r"(template\s*<([^<>]*)>\s*)?__device__\b([^;{}()]*?)\b(\w+)\s*\(", dev):
        if m.start() < pos:
            continue
        i, depth = m.end(), 1
        while depth:
            depth += {"(": 1, ")": -1}.get(dev[i], 0)
            i += 1
        j = i
        while dev[j] in " \t\n":
            j += 1
        if dev[j] not in "{;":
            continue
        params, new, tparams = split_params(dev[m.end():i - 1]), [], []
        old_tnames = set(re.findall(r"class\s+(\w+)", m.group(2) or ""))
        for p in params:
            default = ""
            if "=" in p:
                p, default = p.split("=", 1)
                p, default = p.strip(), " = " + default.strip()
            tm = re.fullmatch(r"(const\s+)?(\w+)\s*\*\s*(\w+)", p)
            if tm and tm.group(2) in THREAD_REFS and tm.group(2) not in THREAD_PTR_TYPES:
                new.append(f"{tm.group(1) or ''}thread {tm.group(2)}* {tm.group(3)}{default}")
                TYPED_PTR_FUNCS.setdefault(m.group(4), set()).add(len(new) - 1)
                continue
            if tm and tm.group(2) in THREAD_PTR_TYPES:
                sp = "DK_SPACE" if tm.group(2) in ANY_SPACE_PTR_TYPES else "thread"
                new.append(f"{'DK_CONST ' if tm.group(1) else ''}{sp} {tm.group(2)}* {tm.group(3)}{default}")
                continue
            if tm and old_tnames and tm.group(2) in old_tnames and not t_by_value(params, tm.group(2)):
                new.append(f"{tm.group(1) or ''}DK_SPACE {tm.group(2)}* {tm.group(3)}{default}")
                continue
            pa = re.fullmatch(r"(const\s+)?(\w+)\s*\(\s*\*\s*(\w+)\s*\)\s*\[(\w+)\]", p)
            tint = set(re.findall(r"int\s+(\w+)", m.group(2) or ""))
            if pa and pa.group(4) in tint:
                new.append(f"{pa.group(1) or ''}DK_SPACE {pa.group(2)} (*{pa.group(3)})[{pa.group(4)}]{default}")
                continue
            if "*" in p:
                arr = re.search(r"\(\s*\*\s*(?:const\s+)?(\w+)\s*\)", p)
                nm = re.search(r"\*\s*(?:const\s+)?(\w+)\s*$", p)
                name = arr.group(1) if arr else nm.group(1) if nm else f"dk_unnamed{len(new)}"
                t = f"PT{len(tparams)}_"
                tparams.append(t)
                if default:
                    tp = re.fullmatch(r"(const\s+)?(\w+)\s*\*\s*(\w+)", p)
                    if not tp or default.strip() != "= nullptr":
                        raise ValueError(f"{m.group(4)}: default argument on a pointer parameter: {p}{default}")
                    tparams.pop()
                    new.append(f"{tp.group(1) or ''}thread {tp.group(2)}* {tp.group(3)}{default}")
                    continue
                new.append(f"{t} {name}")
                n_ptr += 1
            elif "&" in p:
                ra = re.fullmatch(r"(const\s+)?((?:unsigned\s+)?\w+)\s*\(\s*&\s*(\w+)\s*\)\s*(\[.*\])", p)
                if ra:
                    new.append(f"{ra.group(1) or ''}thread {ra.group(2)} (&{ra.group(3)}){ra.group(4)}{default}")
                    continue
                r = re.fullmatch(r"(const\s+)?(\w+)\s*&\s*(\w+)?", p)
                if not r:
                    raise ValueError(f"{m.group(4)}: reference parameter not understood: {p}")
                space = "thread" if r.group(2) in THREAD_REFS else "device" if r.group(2) in DEVICE_REFS else "threadgroup"
                if r.group(2) in TWO_SPACE_TEMPLATES and r.group(2) in old_tnames:
                    space = "DK_SPACE"
                new.append(f"{r.group(1) or ''}{space} {r.group(2)}& {r.group(3) or f'dk_unnamed{len(new)}'}{default}")
            else:
                new.append(p + default)
        old_t = m.group(2)
        tl = ([x.strip() for x in old_t.split(",")] if old_t is not None else []) + [f"class {t}" for t in tparams]
        head = (f"template <{', '.join(tl)}> " if tl else "") + "__device__" + m.group(3) + m.group(4)
        sig = f"{head}({', '.join(new)})"
        if ("DK_SPACE" in sig or "DK_CONST" in sig) and dev[j] == "{":
            k, depth = j + 1, 1
            while depth:
                depth += {"{": 1, "}": -1}.get(dev[k], 0)
                k += 1
            body = dev[i:k]
            out.append(dev[pos:m.start()])
            spaces = ("threadgroup", "thread", "device") if "DK_SPACE" in sig else ("",)
            consts = ("const ", "") if "DK_CONST" in sig else ("",)
            out.append("\n".join(sig.replace("DK_SPACE", sp).replace("DK_CONST ", c) + body for sp in spaces for c in consts))
            pos = k
        else:
            out.append(dev[pos:m.start()]); out.append(sig.replace("DK_SPACE", "thread").replace("DK_CONST ", "const "))
            pos = i - 0
        n_fn += 1
    out.append(dev[pos:])
    return "".join(out), n_fn, n_ptr


DECL = re.compile(r"(?:(?<=[;{}\n]))([ \t]*)(const\s+)?(unsigned\s+char|unsigned\s+short|unsigned\s+int|signed\s+char|unsigned|float4|float|int|T|f3|DN|RF|D1|real)\b(?=\s*\*|\s+\w)")


def split_top(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch == "," and depth == 0:
            out.append(cur); cur = ""
            continue
        depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(ch, 0)
        cur += ch
    out.append(cur)
    return [x.strip() for x in out]


def local_pointers(text):
    """Local declarations with pointer declarators: `T *a = x, *b = y;` -> `auto a = x; auto b = y;` (the address space
    follows the initializer); a pointer without an initializer is taken to point at model constants."""
    out, pos, n = [], 0, 0
    for m in DECL.finditer(text):
        if m.start() < pos:
            continue
        i, depth = m.end(), 0
        while i < len(text) and not (text[i] == ";" and depth == 0):
            depth += {"(": 1, "[": 1, "{": 1, ")": -1, "]": -1, "}": -1}.get(text[i], 0)
            if depth < 0:
                break
            i += 1
        if i >= len(text) or depth < 0:
            continue
        decls = split_top(text[m.end():i])
        if not any(d.startswith("*") for d in decls):
            continue
        const, typ, stmts = m.group(2) or "", m.group(3), []
        for d in decls:
            if d.startswith("*"):
                d = re.sub(r"^\*\s*(?:const\s+)?", "", d)
                stmts.append(f"auto {d};" if "=" in d else f"const constant {typ}* {d};")
                n += 1
            else:
                stmts.append(f"{const}{typ} {d};")
        out.append(text[pos:m.start()]); out.append(m.group(1) + " ".join(stmts))
        pos = i + 1
    out.append(text[pos:])
    return "".join(out), n


def gotos_to_breaks(dev):
    """Forward gotos to a label later in the same function (the convex collision's `goto write1`): MSL has no goto.
    The statements from the one holding the first goto to the label are wrapped in do { ... } while (0), each goto a
    break; refused where a loop or switch between them would take the break."""
    out = dev
    for lab in sorted(set(re.findall(r"^\s*(\w+):\s*$", dev, flags=re.M))):
        while f"goto {lab};" in out:
            li = out.index(f"\n{lab}:")
            g0 = out.rindex("{\n", 0, out.index(f"goto {lab};"))
            fstart = out.rindex("\n__device__", 0, out.index(f"goto {lab};"))
            gpos = out.index(f"goto {lab};", fstart)
            if gpos > li:
                raise ValueError(f"goto {lab}: backward")
            st = out.rindex("\n  ", fstart, gpos)
            while out[st + 3] == " ":
                st = out.rindex("\n  ", fstart, st)
            region = out[st:li]
            last = region.rindex(f"goto {lab};")
            if re.search(r"\b(for|while|switch)\s*\(|\bdo\s*\{", region[:last]):
                raise ValueError(f"goto {lab}: a loop or switch between the gotos and the label")
            region = region.replace(f"goto {lab};", "break; /* (goto " + lab + ") */")
            out = out[:st] + "\n  do {  // (" + lab + ": MSL has no goto)" + region + "\n  } while (0);" + out[li + len(f"\n{lab}:"):]
            del g0
    return out


def two_warp_paths(text):
    """The forest engine's two-warp modes (DK_PRE2W: substep_pre on two warps; DK_ADJ_WARPS 2) are compiled out on
    Metal (one SIMD group per world: main() refuses a source with either on), but their dead branches still name
    threadIdx, __syncthreads and PTX named barriers: the warp index is 0, the barriers a threadgroup barrier."""
    text = re.sub(r"\(int\)\(threadIdx\.x >> 5\)", "0", text)
    text = re.sub(r"\bthreadIdx\.x < 32\b", "true", text)
    text = re.sub(r"\bthreadIdx\.x >= 32\b", "false", text)
    text = re.sub(r'asm volatile\("bar\.(?:arrive|sync) \d+, \d+;" ::: "memory"\);', "threadgroup_barrier(mem_flags::mem_threadgroup);", text)
    return text


def lambdas_to_macros(text):
    """`auto f = [&](T a, U b) { body };` inside a function (the forest engine's adj_contact_one, the box collision's
    VJP) as a macro of the same name for the rest of that function: MSL has no lambdas. Parameters become locals
    initialized from the arguments (auto: the caller's address space), so the body is unchanged."""
    edits = []
    undef = {}
    for mt in re.finditer(r"\n([ \t]*)auto (\w+) = \[&\]\(([^)]*)\) \{", text):
        i, depth = mt.end(), 1
        while depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        if text[i] != ";":
            raise ValueError(f"lambda {mt.group(2)}: not a statement")
        body = text[mt.end():i - 1]
        names = [re.findall(r"\w+", prm)[-1] for prm in split_params(mt.group(3))]
        tmp = "".join(f" auto {n}_dkt = ({n}_dk);" for n in names)
        init = "".join(f" auto {n} = {n}_dkt;" for n in names)
        lines = body.strip("\n").split("\n")
        macro = (f"\n#define {mt.group(2)}(" + ", ".join(f"{n}_dk" for n in names) + f") do {{{tmp} {{{init} \\\n"
                 + " \\\n".join(lines) + " \\\n} } while (0)")
        edits.append((mt.start(), i + 1, macro))
        end = text.index("\n}", i) + 2
        undef.setdefault(end, []).append(mt.group(2))
    for end, names in undef.items():
        edits.append((end, end, "".join(f"\n#undef {n}" for n in names)))
    for a, b, rep in sorted(edits, key=lambda e: (e[0], e[1]), reverse=True):
        text = text[:a] + rep + text[b:]
    return text


def spelling(text):
    text = re.sub(r"\bhalf\b", "dk_half", text)
    text = re.sub(r"\bunsigned long long\b", "ulong", text)
    text = re.sub(r"\blong long\b", "long", text)
    text = re.sub(r"(\d)ull\b", r"\1ul", text)
    text = re.sub(r"reinterpret_cast<(?:const )?float4\*>\(", "dk_f4(", text)
    text = re.sub(r"reinterpret_cast<(?:const )?uint4\*>\(", "dk_u4(", text)
    text = re.sub(r"const_cast<(\w+)\*>\(g\.", r"const_cast<device \1*>(g.", text)
    text = re.sub(r"reinterpret_cast<(const )?int\*>\(work \+ nw\)", r"reinterpret_cast<\1device int*>(work + nw)", text)
    text = re.sub(r'asm\("rcp\.approx\.ftz\.f32 %0, %1;" : "=f"\((\w+)\) : "f"\((\w+)\)\);', r"\1 = 1.0f / \2;", text)
    text = re.sub(r'asm\("rsqrt\.approx\.ftz\.f32 %0, %1;" : "=f"\((\w+)\) : "f"\((\w+)\)\);', r"\1 = 1.0f / sqrt(\2);", text)
    text = re.sub(r"__device__\s+const\s+unsigned\s+(\w+\[\d+\]\s*=)", r"constant uint \1", text)
    text = re.sub(r"__forceinline__ float\* (cf_tab)\(", r"__forceinline__ auto \1(", text)
    text = re.sub(r"__device__\s+const\s+(float|int)\s+(\w+\[[^\]]+\]\s*=)", r"constant \1 \2", text)
    text = re.sub(r"template <class T> struct dk_is_ptr[^\n]*\n", "", text)
    text = re.sub(r"^[^\n]*\bdouble\b[^\n]*\n", "", text, flags=re.M)
    text = re.sub(r"(?<!thread )\b(const\s+)?(D1|RF|DN)&", r"\1thread \2&", text)
    text = re.sub(r"(__forceinline__|__device__) float& (\w+)\(", r"\1 thread float& \2(", text)
    text = re.sub(r"\b(unsigned char|float|int) \(\*(\w+)\)\[(\d+)\] = ", r"auto \2 = ", text)
    text = re.sub(r"(?<![\w&])(const )?(CcdWit|CGeom|CyRec|CyBuf)& (\w+) =", r"\1thread \2& \3 =", text)
    text = re.sub(r"([,(]\s*)nullptr(?=\s*[,)])", r"\1(thread float*)nullptr", text)
    for fn, where in TYPED_PTR_FUNCS.items():
        out, pos = [], 0
        for mt in re.finditer(rf"(?<![\w.])(?:\w+::)?{fn}\(", text):
            if mt.start() < pos:
                continue
            k, depth = mt.end(), 1
            while depth:
                depth += {"(": 1, ")": -1}.get(text[k], 0)
                k += 1
            args = split_top(text[mt.end():k - 1]) if text[mt.end():k - 1].strip() else []
            if re.match(r"\s*\)\s*\{", text[k - 1:k + 3]) or any(re.match(r"(const\s+)?\w+[\s*&]+\w+$", x) for x in args):
                out.append(text[pos:k]); pos = k
                continue
            args = ["nullptr" if n in where and x.strip() == "(thread float*)nullptr" else x for n, x in enumerate(args)]
            out.append(text[pos:mt.end()] + ", ".join(args) + ")")
            pos = k
        text = "".join(out) + text[pos:]
    return local_pointers(text)


K_SUBSTEP = """kernel void k_substep(const device float* qpos [[buffer(0)]], const device float* qvel [[buffer(1)]],
                      const device float* warm [[buffer(2)]], const device float* ctrl [[buffer(3)]],
                      const device float* fric [[buffer(4)]], const device float* com [[buffer(5)]],
                      device float* oqpos [[buffer(6)]], device float* oqvel [[buffer(7)]], device float* owarm [[buffer(8)]],
                      device int* info [[buffer(9)]], device float* ocon [[buffer(10)]], device float* tape_buf [[buffer(11)]],
                      const device float* bam [[buffer(12)]], device float* obam [[buffer(13)]],
                      constant KParams& kp [[buffer(14)]],
                      uint3 dk_tg [[threadgroup_position_in_grid]], uint dk_tl [[thread_index_in_threadgroup]]) {
  threadgroup Sim dk_state[WPT_SUBSTEP];
  threadgroup Sim& s = dk_state[dk_tl / 32];
  const int nw = kp.nw, iterations = kp.iterations, nsub = kp.nsub;
  device float* tape = kp.has_tape ? tape_buf : nullptr;
  struct { uint x; } threadIdx = {dk_tl}, blockIdx = {dk_tg.x * WPT_SUBSTEP + dk_tl / 32};
"""
K_KIN = """kernel void k_kin(const device float* qpos [[buffer(0)]], const device float* qvel [[buffer(1)]],
                  const device float* com [[buffer(2)]], device float* qn [[buffer(3)]], device float* xpos [[buffer(4)]],
                  device float* xquat [[buffer(5)]], device float* cvel [[buffer(6)]], device float* sc [[buffer(7)]],
                  constant KParams& kp [[buffer(8)]],
                  uint3 dk_tg [[threadgroup_position_in_grid]], uint dk_tl [[thread_index_in_threadgroup]]) {
  threadgroup KinF sm[1];
  const int nw = kp.nw;
  struct { uint x; } threadIdx = {dk_tl}, blockIdx = {dk_tg.x};
"""
K_KIN_VJP = """kernel void k_kin_vjp(const device float* qpos [[buffer(0)]], const device float* qvel [[buffer(1)]],
                      const device float* com [[buffer(2)]], const device float* gqn [[buffer(3)]],
                      const device float* gxpos [[buffer(4)]], const device float* gxquat [[buffer(5)]],
                      const device float* gcvel [[buffer(6)]], const device float* gsc [[buffer(7)]],
                      const device float* gq_in [[buffer(8)]], const device float* gv_in [[buffer(9)]],
                      device float* gq [[buffer(10)]], device float* gv [[buffer(11)]], constant KParams& kp [[buffer(12)]],
                      uint3 dk_tg [[threadgroup_position_in_grid]], uint dk_tl [[thread_index_in_threadgroup]]) {
  threadgroup KinB sm[1];
  const int nw = kp.nw;
  struct { uint x; } threadIdx = {dk_tl}, blockIdx = {dk_tg.x};
"""
K_ADJOINT = """kernel void k_adjoint(const device float* tape [[buffer(0)]], const device float* fric [[buffer(1)]],
                      const device float* com [[buffer(2)]], const device float* gq_out [[buffer(3)]],
                      const device float* gv_out [[buffer(4)]], device float* gq_in [[buffer(5)]],
                      device float* gv_in [[buffer(6)]], device float* gctrl [[buffer(7)]], device int* info [[buffer(8)]],
                      const device float* bam [[buffer(9)]], const device float* gbam_buf [[buffer(10)]],
                      device float* gbam_in [[buffer(11)]], constant KParams& kp [[buffer(12)]],
                      uint3 dk_tg [[threadgroup_position_in_grid]], uint dk_tl [[thread_index_in_threadgroup]]) {
  threadgroup Adj dk_state[WPT_ADJOINT];
  threadgroup Adj& s = dk_state[dk_tl / 32];
  const int nw = kp.nw, nsub = kp.nsub;
  const device float* gbam_out = kp.has_gbam ? gbam_buf : nullptr;
  device float* dbg = nullptr;
  const device float* ctrl = nullptr;
  struct { uint x; } threadIdx = {dk_tl}, blockIdx = {dk_tg.x * WPT_ADJOINT + dk_tl / 32};
"""


K_PRE = """kernel void k_pre(const device float* qpos [[buffer(0)]], const device float* qvel [[buffer(1)]],
                  const device float* ctrl [[buffer(2)]], const device float* fric [[buffer(3)]],
                  const device float* com [[buffer(4)]], device Hand* work [[buffer(5)]], device float* ocon [[buffer(6)]],
                  device float* tape_buf [[buffer(7)]], const device float* bam [[buffer(8)]],
                  constant KParams& kp [[buffer(9)]],
                  uint3 dk_tg [[threadgroup_position_in_grid]], uint dk_tl [[thread_index_in_threadgroup]]) {
  threadgroup SimP dk_state[WPT_PRE];
  const int nw = kp.nw, k = kp.k, nsub = kp.nsub;
  device float* tape = kp.has_tape ? tape_buf : nullptr;
  struct { uint x; } threadIdx = {dk_tl}, blockIdx = {dk_tg.x * WPT_PRE + dk_tl / 32};
"""
K_POST = """kernel void k_post(const device float* qpos [[buffer(0)]], const device float* qvel [[buffer(1)]],
                   const device float* warm [[buffer(2)]], device Hand* work [[buffer(3)]], device float* oqpos [[buffer(4)]],
                   device float* oqvel [[buffer(5)]], device float* owarm [[buffer(6)]], device int* info [[buffer(7)]],
                   device float* tape_buf [[buffer(8)]], device float* obam [[buffer(9)]],
                   constant KParams& kp [[buffer(10)]], device float* ocon [[buffer(11)]],
                   uint3 dk_tg [[threadgroup_position_in_grid]], uint dk_tl [[thread_index_in_threadgroup]]) {
  threadgroup SimN dk_state[WPT_POST];
  const int nw = kp.nw, iterations = kp.iterations, k = kp.k, nsub = kp.nsub;
  device float* tape = kp.has_tape ? tape_buf : nullptr;
  struct { uint x; } threadIdx = {dk_tl}, blockIdx = {dk_tg.x * WPT_POST + dk_tl / 32};
"""
K_RAYS = """struct KRays { int n; float maxd; };
kernel void k_terrain_rays(const device float* pnt [[buffer(0)]], const device float* vec [[buffer(1)]],
                           device float* dist [[buffer(2)]], device float* nrm [[buffer(3)]], constant KRays& kr [[buffer(4)]],
                           uint dk_gid [[thread_position_in_grid]]) {
  const int n = kr.n; const float maxd = kr.maxd;
  struct { uint x; } threadIdx = {dk_gid}, blockIdx = {0u}, blockDim = {1u};
"""
K_PRE_A = """kernel void k_pre_a(const device float* qpos [[buffer(0)]], const device float* qvel [[buffer(1)]],
                    const device float* ctrl [[buffer(2)]], const device float* fric [[buffer(3)]],
                    const device float* com [[buffer(4)]], device Hand* work [[buffer(5)]], device int2* cvq [[buffer(6)]],
                    device int* cvn [[buffer(7)]], device float* tape_buf [[buffer(8)]], constant KParams& kp [[buffer(9)]],
                    uint3 dk_tg [[threadgroup_position_in_grid]], uint dk_tl [[thread_index_in_threadgroup]]) {
  threadgroup SimP dk_state[WPT_PRE];
  const int nw = kp.nw, k = kp.k, nsub = kp.nsub;
  device float* tape = kp.has_tape ? tape_buf : nullptr;
  struct { uint x; } threadIdx = {dk_tl}, blockIdx = {dk_tg.x * WPT_PRE + dk_tl / 32};
"""
K_CCD = """struct KCcd { int cap; };
kernel void k_ccd(const device int2* cvq [[buffer(0)]], const device int* cvn [[buffer(1)]], device Hand* work [[buffer(2)]],
                  const device float* fric [[buffer(3)]], constant KCcd& kc [[buffer(4)]], uint dk_gid [[thread_position_in_grid]]) {
  const int cap = kc.cap;
  struct { uint x; } threadIdx = {dk_gid}, blockIdx = {0u}, blockDim = {1u};
"""
K_SIZES = """kernel void k_sizes(device uint* o [[buffer(0)]]) {  // the split forward's record and states (the host sizes Hand)
  o[0] = sizeof(Hand); o[1] = sizeof(SimP); o[2] = sizeof(SimN); o[3] = sizeof(Sim);
  ORDER_INFO  // DK_SPLIT_ORDER, SPLIT_MAXSUB, SPLIT_NBUCKET: the ordering memory after the Hand records
}
"""
SPLIT_DEFINES = ["-DSPLIT_NCON=MAXCON", "-DSPLIT_NEFC=NEFC"]


def split_order():
    """DK_METAL_SPLIT_ORDER: the engine's DK_SPLIT_ORDER (k_post takes the worlds with the most constraint rows first,
    counted by k_pre into buckets after the Hand records); default 1, as the engine's (G1, M4 Pro: 2-4 % faster);
    0 off. Scheduling only: results are unchanged."""
    import os
    return os.environ.get("DK_METAL_SPLIT_ORDER", "1") == "1"


K_WPT = """kernel void k_wpt(device uint* o [[buffer(0)]]) {  // the worlds per threadgroup of k_substep, k_adjoint, k_pre, k_post
  o[0] = WPT_SUBSTEP; o[1] = WPT_ADJOINT; o[2] = WPT_PRE; o[3] = WPT_POST;
}
"""


def wpt_config(split):
    import os
    w = dict(substep=1, adjoint=1, pre=1, post=1)
    spec = os.environ.get("DK_METAL_WPT", "").strip()
    if spec.isdigit():
        w = {k: int(spec) for k in w}
    elif spec:
        for item in spec.split(","):
            k, v = item.split("=")
            if k.strip() not in w:
                raise ValueError(f"DK_METAL_WPT: unknown kernel {k}")
            w[k.strip()] = int(v)
    if any(v < 1 or v > 32 for v in w.values()):
        raise ValueError(f"DK_METAL_WPT: {w}")
    return w


def split_kernel(body_src, head, state, call_old, call_new):
    body = body_src[body_src.index("{") + 1:]
    body = re.sub(r"\s*extern __shared__[^;]*;", "", body)
    body, n = re.subn(call_old, call_new, body)
    if n != 1:
        raise ValueError(f"split kernel call {call_old}")
    return head + body + "\n"


CHOL_MEM = """
// Metal (to_metal.py): Cholesky factor + solve in the block's shared memory with one barrier per column and no lane
// shuffles (on Apple GPUs a SIMD-group shuffle costs much more than a threadgroup barrier).
// The contract of the engine's CHOL_SOLVE: L L' = A (packed lower triangles, L may alias A), then b := A^-1 b.
// Lane i owns row i (and i + 32). In step k every row i > k gets its entry of column k; row k + 1 is then complete
// and takes its pivot in the same step, so the next step can start after a single barrier.
__device__ __noinline__ void chol_solve_mem(const float* A, float* L, float* b, int lane) {
  for (int e = lane; e < NTRI; e += 32) L[e] = A[e];
  __syncwarp();
  if (lane == 0) L[0] = sqrtf(fmaxf(L[0], 1e-30f));
  __syncwarp();
  for (int k = 0; k < NV - 1; k++) {
    for (int i = lane; i < NV; i += 32) {
      if (i <= k) continue;
      float a = L[TRI(i, k)];
      for (int j = 0; j < k; j++) a -= L[TRI(i, j)] * L[TRI(k, j)];
      a /= L[TRI(k, k)];
      L[TRI(i, k)] = a;
      if (i == k + 1) {
        float d = L[TRI(i, i)] - a * a;
        for (int j = 0; j < k; j++) d -= L[TRI(i, j)] * L[TRI(i, j)];
        L[TRI(i, i)] = sqrtf(fmaxf(d, 1e-30f));
      }
    }
    __syncwarp();
  }
  if (lane == 0) b[0] /= L[0];
  __syncwarp();
  for (int k = 0; k < NV - 1; k++) {  // L y = b: column k leaves every row below it; row k + 1 is then final
    for (int i = lane; i < NV; i += 32) {
      if (i <= k) continue;
      const float v = b[i] - L[TRI(i, k)] * b[k];
      b[i] = i == k + 1 ? v / L[TRI(i, i)] : v;
    }
    __syncwarp();
  }
  for (int i = lane; i < NV; i += 32) if (i == NV - 1) b[i] /= L[TRI(i, i)];
  __syncwarp();
  for (int k = NV - 1; k >= 1; k--) {  // L' x = y, from the last row up
    for (int i = lane; i < NV; i += 32) {
      if (i >= k) continue;
      const float v = b[i] - L[TRI(k, i)] * b[k];
      b[i] = i == k - 1 ? v / L[TRI(i, i)] : v;
    }
    __syncwarp();
  }
}
#undef CHOL_SOLVE
#define CHOL_SOLVE(A, L, b, lane, cb) chol_solve_mem(A, L, b, lane)
"""


def metal_solver(dev):
    """The shared-memory Cholesky in place of the engine's shuffle-based one (DK_METAL_CHOL=0 in the environment keeps it)."""
    anchor = "__device__ __forceinline__ void chol_solve_warp(const float* L, float* b, int lane) {"
    if dev.count(anchor) != 1:
        raise ValueError("chol_solve_warp anchor")
    return dev.replace(anchor, CHOL_MEM + anchor)



def kernel(src_fn, head, state):
    """A Metal kernel from the CUDA kernel's (preprocessed) body."""
    body = src_fn[src_fn.index("{") + 1:]
    body, n = re.subn(rf"\s*{state}& s = \*reinterpret_cast<{state}\*>\(dk_smem\);", "", body)
    if n != 1:
        raise ValueError(f"kernel state line of {state}")
    body = re.sub(r"\s*extern __shared__[^;]*;", "", body)
    return head + body + "\n"


def kin_kernel(src_fn, head, state):
    """k_kin / k_kin_vjp (gen_source.py --kinematics; KIN_WPB 1): the static shared state becomes the template's."""
    body = src_fn[src_fn.index("{") + 1:]
    body, n = re.subn(rf"\s*__shared__ {state} sm\[(?:KIN_WPB|1)\];", "", body)
    if n != 1:
        raise ValueError(f"kernel state line of {state}")
    body, n = re.subn(rf"\b{state}& s = sm\[", f"threadgroup {state}& s = sm[", body)
    if n != 1:
        raise ValueError(f"kernel state reference of {state}")
    return head + body + "\n"


def main():
    src, consts = open(sys.argv[1]).read(), np.fromfile(sys.argv[2], np.float32)
    import os
    FOREST[0] = " k_pre_a(" in src
    if FOREST[0] and (re.search(r"#define DK_PRE2W [1-9]", src) or re.search(r"#define DK_ADJ_WARPS [2-9]", src)):
        raise ValueError("the forest engine's two-warp modes (DK_PRE2W, DK_ADJ_WARPS 2): one SIMD group per world on Metal")
    cv_defer = bool(re.search(r"#define HAS_DEFER [1-9]", src))
    split = "__global__ void SPLIT_PRE_BOUNDS k_pre(" in src
    if FOREST[0] and cv_defer and os.environ.get("DK_METAL_CCD", "1") == "0":
        split = False
    dev, kern, loader = cut(src, split)
    if "__device__ TerrainPtrs g_ter;" in dev:
        i0 = dev.index("struct TerrainPtrs {")
        i1 = dev.index("};", i0)
        dev = dev[:i0] + re.sub(r"\bconst (float|int)\*", r"constant \1*", dev[i0:i1]) + dev[i1:]
        dev = dev.replace("__device__ TerrainPtrs g_ter;", "constant TerrainPtrs g_ter = DK_TERRAIN_INIT;")
        if re.search(r"^#define TERRAIN_NOBJ [1-9]", src, flags=re.M):
            raise ValueError("a terrain build with object slots (TerrainConfig.objects): not on Metal yet")
        dev = dev.replace("__shared__ const float* dk_obj;", "#define dk_obj ((constant float*)nullptr)  // (no object slots)")
        dev = dev.replace("__device__ __forceinline__ const float* ter_box(int e)", "__device__ __forceinline__ auto ter_box(int e)")
    if "struct HfEmitAll" in dev:
        dev = re.sub(r"(?<![\w&*])HfCand\* (\w+);", r"thread HfCand* \1;", dev)
        dev = re.sub(r"(const )?HfCand& (\w+) =", r"\1thread HfCand& \2 =", dev)
        dev = dev.replace("__device__ __forceinline__ void operator()(int type, float dist, const float* n, float t, int sub)",
                          "template <class PN> __device__ __forceinline__ void operator()(int type, float dist, PN n, float t, int sub)")
    if re.search(r"\bgoto \w+;", dev):
        dev = gotos_to_breaks(dev)
    dev = dev.replace("chol_tree_factor(A, L, A != L, lane);", "chol_tree_factor(A, L, dk_ptr_ne(A, L), lane);")
    if re.search(r"^#define NPARAM [1-9]", src, flags=re.M):
        dev = dev.replace("const float *sref, *simp;", "dk_rof sref, simp;")
        dev = re.sub(r"const float \*sref = ([^;]*?), \*simp = ([^;]*?);", r"dk_rof sref, simp; sref = \1; simp = \2;", dev)
        dev = re.sub(r"(\n\s*)const float\* dampw;", r"\1dk_rof dampw;", dev)
    if split:
        dev = device_members(dev)
    adj_spec = os.environ.get("DK_METAL_ADJ_DEVICE", "auto")
    nv_src = int((re.search(r"^#define NV (\d+)", src, flags=re.M) or [0, 0])[1])
    adj_dev = adj_spec == "1" or (adj_spec == "auto" and nv_src > 32)
    ua_names = []
    if adj_dev:
        if adj_spec not in ("1", "auto"):
            raise ValueError("DK_METAL_ADJ_DEVICE: 1 (the union UA), 0 or auto")
        dev, ua_names = adj_union_to_device(dev, ("UA",))
    if os.environ.get("DK_METAL_CHOL", "0") == "1":
        dev = metal_solver(dev)
    if os.environ.get("DK_METAL_CHOL") == "noop":
        dev = dev.replace("__device__ __forceinline__ void chol_solve_warp(",
                          "#undef CHOL_SOLVE\n#define CHOL_SOLVE(A, L, b, lane, cb) __syncwarp()\n__device__ __forceinline__ void chol_solve_warp(", 1)
    dev = re.sub(r"(\n\s*)float \(\*oforce\)\[3\];(\s*// null, or con_fo)", r"\1threadgroup float (*oforce)[3];\2", dev)
    dev = re.sub(r"(\n\s*)float\* ocf;", r"\1device float* ocf;", dev)
    dev = re.sub(r"reinterpret_cast<(const\s+)?(unsigned|int|float)\s*\*>\(", lambda mm: f"dk_as<{mm.group(1) or ''}{mm.group(2)}>(", dev)
    names = list(kern)
    joined = dev + "".join(f"\nint dk_marker_{i};\n" + kern[n] for i, n in enumerate(names))
    pre = preprocess(joined, (SPLIT_DEFINES + [f"-DDK_SPLIT_ORDER={int(split_order())}"]) if split else [])
    parts = re.split(r"int dk_marker_\d+;", pre)
    dev_p, kp_ = parts[0], dict(zip(names, parts[1:]))
    decl = re.compile(r"^\s*(?:(?:struct|union)\s*\{\s*)?(?:alignas\(\d+\)\s*)?(?:const\s+)?(?:unsigned short|unsigned char|unsigned|int|float|short|char)\s+\w")
    dev_p = "\n".join(re.sub(r"\[0\]", "[1]", ln) if decl.match(ln) and "=" not in ln and ln.rstrip().endswith(";") else ln
                      for ln in dev_p.split("\n"))
    kp_ = {k: "\n".join(re.sub(r"\[0\]", "[1]", ln) if decl.match(ln) and "=" not in ln and ln.rstrip().endswith(";") else ln
                        for ln in v.split("\n")) for k, v in kp_.items()}
    dev_p, cdefs = constants_text(dev_p, decode_constants(loader, consts))
    dev_p, n_fn, n_ptr = rewrite_functions(dev_p)
    k_adj = K_ADJOINT
    if adj_dev:
        k_adj = k_adj.replace("                      device float* gbam_in [[buffer(11)]], constant KParams& kp [[buffer(12)]],\n",
                              "                      device float* gbam_in [[buffer(11)]], constant KParams& kp [[buffer(12)]],\n"
                              "                      device AdjDev* adj_ua [[buffer(13)]],\n")
        k_adj += ("  if (blockIdx.x < (uint)nw && (dk_tl & 31) == 0) {\n    device AdjDev& u = adj_ua[blockIdx.x];\n"
                  + "".join(f"    s.{n} = u.{n};\n" for n in ua_names) + "  }\n  __syncwarp();\n")
    text = (cdefs + dev_p + kernel(kp_["k_substep"], K_SUBSTEP, "Sim") + kernel(kp_["k_adjoint"], k_adj, "Adj"))
    if split:
        text += split_kernel(kp_["k_pre"], K_PRE, "SimP", r"\*reinterpret_cast<SimP\*>\(dk_smem\)", "dk_state[dk_tl / 32]")
        kpost = split_kernel(kp_["k_post"], K_POST, "SimN", r"\bpost_world\(dk_smem,", "post_world_on(dk_state[dk_tl / 32],")
        if FOREST[0]:
            kpost, n = re.subn(r"(post_world_on\(dk_state\[dk_tl / 32\], work\[w\],[^;]*?\bocon)(\s*,\s*obam)?\);",
                               r"\1, work[w].con_force\2);", kpost)
            if n != 1:
                raise ValueError("k_post: the forest engine's post_world_on call")
        text += kpost
        g = lambda name, d: int((re.search(rf"#define {name} (\d+)", src) or [None, d])[1])
        if "k_pre_a" in kp_:
            body = kp_["k_pre_a"]
            body = body[body.index("{") + 1:]
            body = re.sub(r"\s*extern __shared__[^;]*;", "", body)
            body, n = re.subn(r"SimP& s = \*reinterpret_cast<SimP\*>\(dk_smem\);", "threadgroup SimP& s = dk_state[dk_tl / 32];", body)
            body, n2 = re.subn(r"(?<![\w&])Hand& g = work\[w\];", "device Hand& g = work[w];", body)
            if n != 1 or n2 != 1:
                raise ValueError("k_pre_a: its state and record")
            text += K_PRE_A + body + "\n"
            body = kp_["k_ccd"]
            body = body[body.index("{") + 1:]
            body, n2 = re.subn(r"(?<![\w&])Hand& g = work\[w\];", "device Hand& g = work[w];", body)
            if n2 != 1:
                raise ValueError("k_ccd: the record")
            text += K_CCD + body + "\n"
        text += K_SIZES.replace("ORDER_INFO", f"o[4] = {int(split_order())}; o[5] = {g('SPLIT_MAXSUB', 32)}; o[6] = {g('SPLIT_NBUCKET', 64)}; "
                                              f"o[7] = {g('CVQ_PER_WORLD', 0) if 'k_pre_a' in kp_ else 0};  // (the deferred pairs' queue per world)")
    if "k_terrain_rays" in kp_:
        body = kp_["k_terrain_rays"]
        text += K_RAYS + body[body.index("{") + 1:]
    if "k_kin" in kp_:
        text += kin_kernel(kp_["k_kin"], K_KIN, "KinF") + kin_kernel(kp_["k_kin_vjp"], K_KIN_VJP, "KinB")
    text += K_WPT.replace("WPT_POST;\n", "WPT_POST;\n  o[4] = " + ("sizeof(AdjDev)" if adj_dev else "0") + ";  // the adjoint's device record (0: none)\n")
    if FOREST[0]:
        text = two_warp_paths(text)
    text = lambdas_to_macros(text)
    text, n_auto = spelling(text)
    wpt = wpt_config(split)
    defs = "".join(f"#define WPT_{k.upper()} {v}\n" for k, v in wpt.items())
    if max(wpt.values()) > 1:
        defs += "#define DK_SIMD_BARRIER 1\n"
    if "DK_TERRAIN_INIT" in text:
        defs += "#ifndef DK_TERRAIN_INIT\n#define DK_TERRAIN_INIT {}  // (no terrain: set_terrain's data file defines it)\n#endif\n"
    out = defs + '#include "prelude.metal"\n' + text
    Path(sys.argv[3]).write_text(out)
    print(f"{sys.argv[3]}: {len(out)} chars, {out.count(chr(10))} lines; {n_fn} functions, {n_ptr} pointer parameters templated, "
          f"{n_auto} local pointers -> auto, {cdefs.count('constant ')} constant arrays")


if __name__ == "__main__":
    main()
