"""MLX interface of the engine on Apple GPUs (experimental; macOS arm64, the Metal backend; `pip install
"nablaengine[mlx]"`): torch_ffi's init / step / forward on mx.array, without PyTorch."""
import numpy as np

from nablaengine import _backend

if _backend.name() != "metal":
    raise ImportError("nablaengine.mlx_ffi needs the Metal backend (Apple silicon, macOS arm64)")

from nablaengine.metal import ffi

ITERATIONS, SUBSTEPS, CLAMP_KV, NORMAL = ffi.ITERATIONS, ffi.SUBSTEPS, ffi.CLAMP_KV, ffi.NORMAL


def init(**options):
    """torch_ffi.init (Metal) with these options; returns its info."""
    return ffi.init(**options)


def _host(x):
    return np.ascontiguousarray(np.asarray(x), np.float32)


def _check():
    if not ffi._STATE:
        init()
    info = ffi._STATE["info"]
    if info.get("act_words") or info.get("terrain"):
        raise NotImplementedError("nablaengine.mlx_ffi: BAM and terrain builds are not covered")


def _run(xs, iterations, substeps, tape):
    q, v, w, u, f, c = (_host(x) for x in xs)
    B = q.shape[0]
    with ffi._STATE["lock"]:
        e, t = ffi._tape_slot(B, int(substeps)) if tape else (ffi._engine(B, int(substeps)), 0)
        eng = e[0]
        try:
            s = eng.state(t)
            s["qpos"][:], s["qvel"][:], s["warm"][:], s["bam"][:] = q, v, w, 0.0
            eng.ctrl[t] = u
            eng.fric[:] = f
            eng.com[:] = c.reshape(B, -1)[:, :eng.com_words]
            eng.forward(t, t + 1, iterations=int(iterations), tape=tape)
            ffi._count_forward(eng.flags[:B])
            o = eng.state(t + 1)
            return o["qpos"], o["qvel"], o["warm"], eng.info[:B], (e, t) if tape else None
        except Exception:
            if tape:
                e[2].discard(t)
            raise


def forward(qpos, qvel, warm, ctrl, friction, com, *, iterations=ITERATIONS, substeps=SUBSTEPS, clamp_kv=CLAMP_KV,
            normal=NORMAL):
    """One control step (substeps of the model's timestep), no gradients: (qpos', qvel', warm', info (B, 4) int32)."""
    import mlx.core as mx
    _check()
    ffi._use_variant(clamp_kv, normal)
    xs = [qpos, qvel, warm, ctrl, friction, com]
    mx.eval([x for x in xs if isinstance(x, mx.array)])
    q1, v1, w1, info, _ = _run(xs, iterations, substeps, False)
    return mx.array(q1), mx.array(v1), mx.array(w1), mx.array(info)


_STEPS = {}


def _step_fn(iterations, substeps, variant):
    import mlx.core as mx
    key = (int(iterations), int(substeps), variant)
    if key in _STEPS:
        return _STEPS[key]

    @mx.custom_function
    def f(qpos, qvel, warm, ctrl, friction, com):
        q1, v1, w1, _, (e, t) = _run([qpos, qvel, warm, ctrl, friction, com], iterations, substeps, True)
        try:  # the tape leaves its slot as a fourth output: the backward reads it there and runs no second forward
            return mx.array(q1), mx.array(v1), mx.array(w1), mx.array(e[0].tape[t, :qpos.shape[0]])
        finally:
            e[2].discard(t)

    @f.vjp
    def f_vjp(primals, cotangents, outputs):
        ffi._use_variant(*variant)
        mx.eval([primals[4], primals[5], outputs[3]] + [c for c in cotangents[:2] if isinstance(c, mx.array)])
        B = primals[0].shape[0]
        with ffi._STATE["lock"]:
            e, t = ffi._tape_slot(B, int(substeps))
            eng = e[0]
            try:
                eng.tape[t, :B] = _host(outputs[3])
                eng.state(t)["bam"][:] = 0.0
                c = eng.cot(t + 1)
                c["gq"][:], c["gv"][:], c["gb"][:] = _host(cotangents[0]), _host(cotangents[1]), 0.0
                eng.fric[:] = _host(primals[4])
                eng.com[:] = _host(primals[5]).reshape(B, -1)[:, :eng.com_words]
                eng.adjoint(t, t + 1, loss=False)
                ffi._count_backward(B)
                c0 = eng.cot(t)
                gq, gv, gu = mx.array(c0["gq"]), mx.array(c0["gv"]), mx.array(eng.gctrl[t][:, :eng.nu])
            finally:
                e[2].discard(t)
        return gq, gv, mx.zeros_like(primals[2]), gu, mx.zeros_like(primals[4]), mx.zeros_like(primals[5])

    _STEPS[key] = f
    return f


def step(qpos, qvel, warm, ctrl, friction, com, *, iterations=ITERATIONS, substeps=SUBSTEPS, clamp_kv=CLAMP_KV,
         normal=NORMAL):
    """One control step: (qpos', qvel', warm'), differentiable in qpos, qvel and ctrl (mx.grad, mx.vjp). Every call
    records the step's tape for its backward (an array of tape_bytes per step, kept by MLX until the gradient is
    taken or the outputs are dropped); forward() steps without one."""
    import mlx.core as mx
    _check()
    ffi._use_variant(clamp_kv, normal)
    xs = [qpos, qvel, warm, ctrl, friction, com]
    mx.eval([x for x in xs if isinstance(x, mx.array)])
    return _step_fn(iterations, substeps, ffi._STATE["variant"])(*xs)[:3]
