"""CPU-only check of the non-convergence warning's decision logic (nablaengine.convergence): summarize, the
threshold and its environment variable, the switch, the once-per-key registry, the warning's category and text, and
probe_states on a small MuJoCo model. No GPU, JAX or torch needed; exits non-zero on failure."""
import os
import sys
import warnings

import numpy as np

from nablaengine import convergence as C

FAILS = []


def check(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond:
        FAILS.append(what)


def main():
    for k in ("DK_WARN_NONCONV", "DK_WARN_NONCONV_THRESHOLD"):
        os.environ.pop(k, None)
    NC = C.FLAG_NONCONV
    flags = np.zeros((2, 4, 3), np.uint32)
    flags[0, 1, 2] = NC | 1 << 8
    flags[1, 1, 0] = NC
    flags[1, 3, 1] = 1 << 8
    niter = np.array([[2, 5, 3, 1], [5, 5, 2, 2]])
    s = C.summarize(flags, niter, 5)
    check(s["states"] == 8, "summarize: world-steps")
    check(abs(s["nonconv"] - 2 / 8) < 1e-12, f"summarize: nonconv share 2/8 ({s['nonconv']})")
    check(abs(s["at_cap"] - 3 / 8) < 1e-12, f"summarize: at_cap share 3/8 ({s['at_cap']})")
    check(abs(s["worlds_nonconv"] - 1 / 4) < 1e-12, f"summarize: worlds_nonconv 1/4 ({s['worlds_nonconv']})")
    s1 = C.summarize(flags[0], niter[0], 5)
    check(s1["states"] == 4 and s1["nonconv"] == 0.25, "summarize: a single step (B, substeps)")
    try:
        C.summarize(flags, niter[0], 5)
        check(False, "summarize: mismatched shapes raise")
    except ValueError:
        check(True, "summarize: mismatched shapes raise")
    check(C.summarize(np.zeros((0, 0, 4)), np.zeros((0, 0)), 5)["nonconv"] == 0.0, "summarize: empty batch")

    check(C.threshold() == C.THRESHOLD == 0.05, "threshold: default 0.05")
    check(not C.exceeds(dict(states=100, nonconv=0.05)), "exceeds: equal to the threshold is silent")
    check(C.exceeds(dict(states=100, nonconv=0.0501)), "exceeds: above the threshold")
    check(not C.exceeds(dict(states=0, nonconv=1.0)), "exceeds: no states is silent")
    os.environ["DK_WARN_NONCONV_THRESHOLD"] = "0.2"
    check(C.threshold() == 0.2 and not C.exceeds(dict(states=10, nonconv=0.1)), "threshold: DK_WARN_NONCONV_THRESHOLD")
    os.environ["DK_WARN_NONCONV_THRESHOLD"] = "2"
    try:
        C.threshold()
        check(False, "threshold: out of [0, 1] raises")
    except ValueError:
        check(True, "threshold: out of [0, 1] raises")
    os.environ.pop("DK_WARN_NONCONV_THRESHOLD")
    prev = C.set_nonconv_warning(threshold=0.5)
    check(prev == (True, 0.05) and C.threshold() == 0.5, "set_nonconv_warning: threshold and previous setting")
    C._SETTINGS["threshold"] = None

    check(C.enabled(), "enabled by default")
    os.environ["DK_WARN_NONCONV"] = "0"
    check(not C.enabled(), "DK_WARN_NONCONV=0 disables")
    os.environ["DK_WARN_NONCONV"] = "1"
    check(C.enabled(), "DK_WARN_NONCONV=1 enables")
    os.environ.pop("DK_WARN_NONCONV")
    C.set_nonconv_warning(enabled=False)
    check(not C.enabled(), "set_nonconv_warning(enabled=False)")
    C._SETTINGS["enabled"] = None

    key = ("unit", "model", 5, 4)
    check(C.first_time(key) and not C.first_time(key) and C.first_time(key[:3] + (2,)), "first_time: once per key")

    bad = C.summarize(flags, niter, 5)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        hit = C.report(bad, 5, 3, 1e-8, "unit")
        C.report(dict(states=8, nonconv=0.0, at_cap=0.0, worlds_nonconv=0.0), 5, 3, 1e-8, "unit")
        C.report(bad, 5, 3, 1e-8, "unit", warn=False)
    check(hit and len(w) == 1, f"report: one warning for the bad batch only ({len(w)})")
    if w:
        msg = str(w[0].message)
        check(issubclass(w[0].category, C.NonConvergenceWarning) and issubclass(w[0].category, RuntimeWarning),
              "report: NonConvergenceWarning, a RuntimeWarning")
        check("25.0%" in msg and "iterations=5" in msg and "1e-08" in msg and "e.g. 10" in msg
              and "DK_WARN_NONCONV=0" in msg, "report: text (share, iterations, tolerance, suggestion, switch)")
        check("G1" not in msg, "report: no G1 line for other models")
    hint = "paper/benchmark configuration of the G1 uses 10 iterations"
    check(hint in C.message(bad, 5, 4, 1e-8, g1_class=True), "message: the G1 line for a G1-class model below 10")
    check(hint not in C.message(bad, 10, 4, 1e-8, g1_class=True), "message: no G1 line at 10 iterations")
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        warnings.filterwarnings("ignore", category=C.NonConvergenceWarning)
        C.report(bad, 5, 3, 1e-8, "unit")
    check(not w, "the category filters it")

    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r1 = C.resolve_iterations(None, 5, "unit", key=("unit-it",))
        r2 = C.resolve_iterations(None, 5, "unit", key=("unit-it",))
        r3 = C.resolve_iterations(None, 10, "unit", key=("unit-it10",))
        r4 = C.resolve_iterations(None, None, "unit", key=("unit-none",))
    check(r1 == r2 == r3 == r4 == (10, "default"), "resolve_iterations: default 10 whatever the model says")
    sw = [x for x in w if issubclass(x.category, C.SolverSettingWarning)]
    check(len(sw) == 1 and "model opt.iterations = 5 is not used; the engine runs 10 iterations (pass iterations=5 or "
          "iterations='model'" in str(sw[0].message), f"resolve_iterations: one SolverSettingWarning ({len(sw)})")
    check(C.resolve_iterations("model", 5) == (5, "model") and C.resolve_iterations(7, 5) == (7, "argument")
          and C.resolve_iterations(np.int32(3), 5) == (3, "argument"), "resolve_iterations: 'model' and numbers")
    for bad in ("fast", -1, 2.5):
        try:
            C.resolve_iterations(bad, 5)
            check(False, f"resolve_iterations({bad!r}) raises")
        except ValueError:
            check(True, f"resolve_iterations({bad!r}) raises")
    try:
        C.resolve_iterations("model", None)
        check(False, "resolve_iterations('model') without the model raises")
    except ValueError:
        check(True, "resolve_iterations('model') without the model raises")
    from nablaengine import provenance
    ri = provenance.run_info(10, "default", 5, 1e-8, 4)
    check(ri == dict(iterations=10, iterations_source="default", model_iterations=5, tolerance=1e-8, substeps=4),
          "provenance.run_info")

    import mujoco
    m = mujoco.MjModel.from_xml_string("""<mujoco><worldbody><geom type="plane" size="1 1 .1"/>
      <body pos="0 0 .1"><freejoint/><geom type="box" size=".05 .05 .05"/></body>
      <body pos=".5 0 .3"><joint name="h" axis="0 1 0" range="-1 1" limited="true"/><geom type="capsule" size=".02"
       fromto="0 0 0 .2 0 0"/></body></worldbody>
      <actuator><position joint="h" kp="50" ctrlrange="-1 1"/></actuator></mujoco>""")
    q, v, u = C.probe_states(m, 16, seed=1)
    check(q.shape == (16, m.nq) and v.shape == (16, m.nv) and u.shape == (16, m.nu) and q.dtype == np.float32,
          "probe_states: shapes and dtype")
    check(np.array_equal(q[0], m.qpos0.astype(np.float32)) and not v[0].any(), "probe_states: world 0 unperturbed")
    check(np.allclose(np.linalg.norm(q[:, 3:7], axis=1), 1, atol=1e-6), "probe_states: unit quaternions")
    check(np.all(np.abs(q[:, :3] - m.qpos0[:3]) <= 0.005 + 1e-6), "probe_states: free-joint position +-5 mm")
    check(np.all(np.abs(q[:, 7]) <= 1.0) and np.all(np.abs(u) <= 1.0), "probe_states: limited ranges kept")
    check(np.allclose(u[0], q[0, 7]) and np.all(np.abs(u[:, 0] - q[0, 7]) <= 0.04 + 1e-6),
          "probe_states: servo ctrl holds the pose (+-2 % of the range)")
    check(np.array_equal(C.probe_states(m, 16, seed=1)[0], q), "probe_states: deterministic per seed")
    com = C.probe_com(dict(com_words=10), m, nworld=4)
    check(com.shape == (4, 10) and not com.any(), "probe_com: zeros (no parameters)")
    check(C.probe_com(dict(com_words=3, terrain="t"), m) is None and C.probe_com(dict(act_words=4), m) is None,
          "probe_com: terrain and servo-state builds skipped")
    print("FAILED: " + "; ".join(FAILS) if FAILS else "all passed")
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
