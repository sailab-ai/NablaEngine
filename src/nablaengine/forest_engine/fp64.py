"""DK_FP64=1: the whole engine in double precision, for checking the float32 engine against MuJoCo C (float64).

The engine's CUDA is generated as float32 text. transform() rewrites a generated unit to double before nvcc: the float
types and literals, the float intrinsics and math functions, the two approximate PTX instructions (rsqrt.approx,
rcp.approx: exact double rsqrt and division instead), and the float bit casts. A bit cast either round-trips an
integer through a float slot of the tape or contact table (now a double slot: 64-bit casts) or orders non-negative
floats as integers for atomicMin (min_nu_bits, an int: kept on the float32 value, a diagnostic only). The FFI unit's
buffers become F64, so the JAX side passes float64 arrays (jax_ffi.real_dtype(); needs jax_enable_x64).

A validation tool, not a product: the build is slower and needs about twice the shared memory per world."""
import contextlib
import os
import re

PRELUDE = r"""
// forest_engine.fp64 (DK_FP64=1): this unit was rewritten from float32 to double
#define DK_FP64_UNIT 1
#ifndef DK_SPLIT_ORDER  // no world reordering in k_post: with it the double split forward (sm_90, nvcc 12) left the
#define DK_SPLIT_ORDER 0  // slide joints of some worlds unmoved in a step's first substep, depending on how
#endif                    // dk_order_world was compiled; cause not found (DK_FP64_DEFINES=DK_SPLIT_ORDER=1 restores)
#define CV_EXHAUSTIVE 0  // mesh support by MuJoCo C's hill climb (forest_engine.convex): ties on a face go its way
#ifndef CV_EPA_C
#define CV_EPA_C 1  // GJK's end (gjkIntersect) and EPA as MuJoCo C 3.17 (ccd.cv_epa_c; DK_FP64_DEFINES=CV_EPA_C=0: Warp's)
#endif
static __device__ __forceinline__ unsigned long long dk64_d2u(double x) { return (unsigned long long)__double_as_longlong(x); }
static __device__ __forceinline__ double dk64_u2d(unsigned long long u) { return __longlong_as_double((long long)u); }
static __device__ __forceinline__ long long dk64_d2i(double x) { return __double_as_longlong(x); }
static __device__ __forceinline__ double dk64_i2d(long long u) { return __longlong_as_double(u); }
static __device__ __forceinline__ int dk32_d2i(double x) { return __float_as_int((float)x); }
static __device__ __forceinline__ double dk32_i2d(int u) { return (double)__int_as_float(u); }
#define DK64_INF __longlong_as_double(0x7ff0000000000000LL)
"""

FUNCS = {
    "__fmul_rn": "__dmul_rn", "__fadd_rn": "__dadd_rn", "__fsub_rn": "__dsub_rn", "__fdiv_rn": "__ddiv_rn",
    "__fmaf_rn": "__fma_rn", "__fsqrt_rn": "__dsqrt_rn", "__frcp_rn": "__drcp_rn", "__fdividef": "__ddiv_rn",
    "sqrtf": "sqrt", "rsqrtf": "rsqrt", "sincosf": "sincos", "sinf": "sin", "cosf": "cos", "tanf": "tan",
    "expf": "exp", "logf": "log", "powf": "pow", "fabsf": "fabs", "fminf": "fmin", "fmaxf": "fmax",
    "copysignf": "copysign", "fmaf": "fma", "floorf": "floor", "ceilf": "ceil", "atan2f": "atan2", "acosf": "acos",
    "asinf": "asin", "atanf": "atan", "truncf": "trunc", "roundf": "round", "hypotf": "hypot", "cbrtf": "cbrt",
    "__expf": "exp", "__logf": "log", "__sinf": "sin", "__cosf": "cos", "__powf": "pow", "__saturatef": "__saturate_dk64",
    "make_float2": "make_double2", "make_float3": "make_double3", "make_float4": "make_double4",
    "float2": "double2", "float3": "double3", "float4": "double4", "float": "double",
    "F32": "F64",
    "__float_as_uint": "dk64_d2u", "__uint_as_float": "dk64_u2d", "__float_as_int": "dk64_d2i",
    "__int_as_float": "dk64_i2d",
}

# float literals: 1.5f, 1.f, .5f, 3e-7f, 2f (not hex 0x1f: the look-behind refuses a preceding word character)
_LIT = re.compile(r"(?<![\w.])((?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)[fF]\b")
_ASM = [
    (re.compile(r'asm\("rsqrt\.approx\.ftz\.f32 %0, %1;" : "=f"\((\w+)\) : "f"\((\w+)\)\);'), r"\1 = rsqrt(\2);"),
    (re.compile(r'asm\("rcp\.approx\.ftz\.f32 %0, %1;" : "=f"\((\w+)\) : "f"\((\w+)\)\);'), r"\1 = 1.0 / (\2);"),
]
# min_nu_bits stays an int ordered by float32 bits (atomicMin); +inf literals become the double +inf
_SPECIAL = [
    ("atomicMin(&s.min_nu_bits, __float_as_int(nu))", "atomicMin(&s.min_nu_bits, dk32_d2i(nu))"),
    ("__int_as_float(s.min_nu_bits)", "dk32_i2d(s.min_nu_bits)"),
    ("__int_as_float(0x7f800000)", "DK64_INF"),
]
_WORD = re.compile(r"\b(" + "|".join(sorted(map(re.escape, FUNCS), key=len, reverse=True)) + r")\b")


_SIG = re.compile(r"^(__device__ __forceinline__ [\w:<>]+ \w+)\(([^)]*)\)\s*\{")


def _sig(line):
    """A one-line device function's name and parameter types, or None."""
    mm = _SIG.match(line)
    if not mm:
        return None
    types = tuple(" ".join(p.split()[:-1]) for p in mm.group(2).split(",") if p.strip())
    return mm.group(1), types


def _rewrite(text):
    """Literals and names to double, line by line. A one-line device function whose double signature repeats one of
    the previous 40 lines while its float signature did not (a float / double pair of the same helper, t_fabs(float)
    and t_fabs(double), or a mixed overload t_fmin(double, float)) is dropped: the double one already exists."""
    out, recent = [], []
    for line in text.split("\n"):
        new = _WORD.sub(lambda mm: FUNCS[mm.group(1)], _LIT.sub(r"\1", line))
        so, sn = _sig(line), _sig(new)
        if sn is not None:
            if any(sn == rn and so != ro for rn, ro, _ in recent):
                continue
            recent.append((sn, so, len(out)))
        recent = [r for r in recent if len(out) - r[2] < 40]
        out.append(new)
    return "\n".join(out)


def enabled():
    return os.environ.get("DK_FP64", "0").strip() not in ("", "0")  # off by default; DK_FP64=1: float64


@contextlib.contextmanager
def wide_numpy():
    """numpy.float32 as float64 while the library's sources and constants are generated (jax_ffi.build_plan): the
    model constants (adjoint.engine_constants packs them with .astype(np.float32)) and the model literals written
    through np.float32 (repr(float(np.float32(x))) + "f", which transform() turns into a double literal) keep the
    model's double values instead of a float32-rounded copy of the model. Integer fields are packed as values, not
    bit patterns, so they are unchanged."""
    import numpy
    f32 = numpy.float32
    numpy.float32 = numpy.float64
    try:
        yield
    finally:
        numpy.float32 = f32


def transform(text, name=""):
    """A generated CUDA unit rewritten to double (see the module docstring). Raises if an inline PTX f32 instruction or
    a float-only construct is left that the rewrite does not know."""
    for a, b in _SPECIAL:
        text = text.replace(a, b)
    for pat, rep in _ASM:
        text = pat.sub(rep, text)
    left = re.findall(r'asm[^;]*\.f32[^;]*;', text)
    if left:
        raise RuntimeError(f"forest_engine.fp64: {name}: inline PTX on f32 left: {left[:3]}")
    # the mixed float / double overloads under DK_CCD_DOUBLE_MATH all repeat the double ones: keep only the #define
    text = re.sub(r"(#ifndef DK_CCD_DOUBLE_MATH\n#define DK_CCD_DOUBLE_MATH[^\n]*\n)(?:__device__[^\n]*\n)+(#endif)",
                  r"\1\2", text)
    text = _rewrite(text)
    # the constant upload copies the model's float arrays with byte counts written out (4 per word): 8 per word now
    def _bytes(mm):
        n, w = int(mm.group(2)), int(mm.group(3))
        if n != 4 * w:
            raise RuntimeError(f"forest_engine.fp64: {name}: upload of {mm.group(1)}: {n} bytes for {w} words")
        return f"cudaMemcpyToSymbolAsync({mm.group(1)}, p, {8 * w}, 0, cudaMemcpyHostToDevice, st); p += {w};"
    text = re.sub(r"cudaMemcpyToSymbolAsync\((\w+), p, (\d+), 0, cudaMemcpyHostToDevice, st\); p \+= (\d+);", _bytes, text)
    # k_kin / k_kin_vjp keep their worlds in static shared memory (48 KB): half as many worlds per block
    text = text.replace("#define KIN_WPB 4", "#define KIN_WPB 2")
    for bad in ("CUDART_INF_F", "FLT_MAX", "FLT_EPSILON", "FLT_MIN", '"=f"', "__saturate_dk64"):
        if bad in text:
            raise RuntimeError(f"forest_engine.fp64: {name}: {bad} has no double rewrite yet")
    # the prelude after the unit's leading #include / #pragma block (nvcc's runtime headers are implicit anyway)
    lines = text.split("\n")
    i = 0
    while i < len(lines) and (lines[i].startswith("#include") or lines[i].startswith("#pragma") or not lines[i].strip()
                              or lines[i].startswith("//")):
        i += 1
    # DK_FP64_DEFINES="A=1 B": debug #defines ahead of the unit (e.g. DK_SPLIT_ORDER=0, DK_SPLIT_ALL_BIG)
    extra = "".join(f"#define {d.partition('=')[0]} {d.partition('=')[2]}\n"
                    for d in os.environ.get("DK_FP64_DEFINES", "").split())
    out = "\n".join(lines[:i] + [extra + PRELUDE] + lines[i:])  # (extra first: it can preset PRELUDE's #ifndef defaults)
    return out
