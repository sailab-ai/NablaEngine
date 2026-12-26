"""The point O of a tree whose root body carries no mass (forest engine)."""
import mujoco

FREE = int(mujoco.mjtJoint.mjJNT_FREE)
LIGHT = 1e-6


def origins(m):
    """{tree root body: the body whose origin is the tree's point O} for the trees where they differ."""
    children = [[] for _ in range(m.nbody)]
    for b in range(1, m.nbody):
        children[int(m.body_parentid[b])].append(b)
    out = {}
    for rt in children[0]:
        o = rt
        while (int(m.body_jntnum[o]) == 1 and int(m.jnt_type[m.body_jntadr[o]]) != FREE
               and float(m.body_mass[o]) <= LIGHT * float(m.body_subtreemass[rt]) and len(children[o]) == 1):
            o = children[o][0]
        if o != rt:
            out[rt] = o
    return out


SITES = (
    ("{s.X[rt][0], s.X[rt][1], s.X[rt][2]}", "{s.X[TREE_O(rt)][0], s.X[TREE_O(rt)][1], s.X[TREE_O(rt)][2]}"),
    ("dO[h][t] = s.X[dr][t];", "dO[h][t] = s.X[TREE_O(dr)][t];"),
)
DYN_SITES = (
    ("O[k] = s.X[rt][k];", "O[k] = s.X[TREE_O(rt)][k];"),
    ("const float* O = s.X[rt];", "const float* O = s.X[TREE_O(rt)];"),
)


def _macro(org):
    expr = "(r)"
    for rt, o in sorted(org.items(), reverse=True):
        expr = f"((r) == {rt} ? {o} : {expr})"
    return f"#define TREE_O(r) {expr}  // (forest_engine.tree_origin) the body whose origin is tree r's point O\n"


def _apply(src, m, sites):
    org = origins(m)
    if not org:
        return src
    n = 0
    for a, b in sites:
        n += src.count(a)
        src = src.replace(a, b)
    assert n > 0, "forest_engine.tree_origin: no point-O site in the text"
    head = "#include <cuda_runtime.h>\n"
    i = src.find(head)
    i = i + len(head) if i >= 0 else 0
    return src[:i] + _macro(org) + src[i:]


def apply(src, m):
    """The engine text (forward and adjoint) with TREE_O at its point-O sites."""
    return _apply(src, m, SITES)


def apply_dyn(src, m):
    """The query library's text (forest_engine.dyn_device) likewise."""
    return _apply(src, m, DYN_SITES)
