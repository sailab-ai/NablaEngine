"""The Newton solver's convergence check: a warning when too many worlds end a substep with the iterations used up
before the stopping test held (the tape's FLAG_NONCONV), so that under-iterated solves of a new scene are noticed."""
import os
import threading
import warnings

import numpy as np

FLAG_NONCONV = 1 << 9
THRESHOLD = 0.05
PROBE_WORLDS, PROBE_STEPS = 64, 25
G1_ITERATIONS = 10


class NonConvergenceWarning(RuntimeWarning):
    """Many worlds ended a Newton solve without meeting the tolerance (raise the iterations)."""


class SolverSettingWarning(UserWarning):
    """A solver setting of the model file is not the one the engine runs (e.g. opt.iterations)."""


DEFAULT_ITERATIONS = 10
MODEL = "model"


def resolve_iterations(iterations, model_iterations=None, where="nablaengine", key=None, stacklevel=3):
    """(the Newton iterations to run, their source "default" / "model" / "argument"). iterations None: DEFAULT_ITERATIONS,
    with a SolverSettingWarning once per key (default (where, model_iterations)) when the model's opt.iterations
    (model_iterations; None: unknown, no warning) differs; "model": model_iterations (ValueError when unknown); a
    number: itself (an integer >= 0)."""
    if iterations is None:
        if model_iterations is not None and int(model_iterations) != DEFAULT_ITERATIONS and first_time(
                ("iterations",) + ((where, int(model_iterations)) if key is None else tuple(key))):
            warnings.warn(f"{where}: model opt.iterations = {int(model_iterations)} is not used; the engine runs "
                          f"{DEFAULT_ITERATIONS} iterations (pass iterations={int(model_iterations)} or "
                          f"iterations='model' to use the model's value)", SolverSettingWarning, stacklevel=stacklevel)
        return DEFAULT_ITERATIONS, "default"
    if isinstance(iterations, str):
        if iterations != MODEL:
            raise ValueError(f"{where}: iterations must be an integer, None or 'model', got {iterations!r}")
        if model_iterations is None:
            raise ValueError(f"{where}: iterations='model' needs the model (its opt.iterations is not known here)")
        return int(model_iterations), "model"
    it = int(iterations)
    if it != iterations or it < 0:
        raise ValueError(f"{where}: iterations must be an integer >= 0, got {iterations!r}")
    return it, "argument"


_LOCK = threading.Lock()
_SEEN = set()
_SETTINGS = {"enabled": None, "threshold": None}


def enabled():
    """Whether the probe and the warning are on: set_nonconv_warning, else $DK_WARN_NONCONV (default on)."""
    if _SETTINGS["enabled"] is not None:
        return _SETTINGS["enabled"]
    return os.environ.get("DK_WARN_NONCONV", "1").strip() not in ("0", "false", "False", "off")


def threshold():
    """The share of non-converged world-steps above which the warning fires (default THRESHOLD)."""
    if _SETTINGS["threshold"] is not None:
        return _SETTINGS["threshold"]
    v = os.environ.get("DK_WARN_NONCONV_THRESHOLD", "")
    try:
        t = float(v) if v.strip() else THRESHOLD
    except ValueError:
        raise ValueError(f"DK_WARN_NONCONV_THRESHOLD must be a number in [0, 1], got {v!r}") from None
    if not 0.0 <= t <= 1.0:
        raise ValueError(f"DK_WARN_NONCONV_THRESHOLD must be in [0, 1], got {t}")
    return t


def set_nonconv_warning(enabled=None, threshold=None):
    """Switch the non-convergence probe and warning on or off and / or set its threshold (a share in [0, 1]); None
    keeps a setting. Returns the previous (enabled, threshold). Affects step functions made afterwards."""
    prev = (globals()["enabled"](), globals()["threshold"]())
    if threshold is not None:
        t = float(threshold)
        if not 0.0 <= t <= 1.0:
            raise ValueError(f"set_nonconv_warning: threshold must be in [0, 1], got {threshold}")
        _SETTINGS["threshold"] = t
    if enabled is not None:
        _SETTINGS["enabled"] = bool(enabled)
    return prev


def first_time(key):
    """True the first time key is seen in this process (then recorded)."""
    with _LOCK:
        if key in _SEEN:
            return False
        _SEEN.add(key)
        return True


def summarize(flags, niter, iterations):
    """The convergence of a batch of control steps. flags: the tape's FLAG_* words, (B, substeps) or (T, B, substeps)
    integers; niter: forward's info[:, 0] (the last substep's iterations), (B,) or (T, B). Returns dict(states: the
    world-steps, nonconv: the share of world-steps with a non-converged substep, at_cap: the share whose last substep
    used all iterations, worlds_nonconv: the share of worlds non-converged in at least one step)."""
    f = np.asarray(flags).astype(np.int64)
    n = np.asarray(niter)
    if f.ndim == 2:
        f, n = f[None], n.reshape(1, -1)
    if f.ndim != 3 or n.shape != f.shape[:2]:
        raise ValueError(f"summarize: flags (T, B, substeps) and niter (T, B), got {f.shape} and {n.shape}")
    bad = ((f & FLAG_NONCONV) != 0).any(axis=2)
    states = int(bad.size)
    return dict(states=states, nonconv=float(bad.mean()) if states else 0.0,
                at_cap=float((n >= int(iterations)).mean()) if states else 0.0,
                worlds_nonconv=float(bad.any(axis=0).mean()) if states else 0.0)


def exceeds(summary, limit=None):
    """Whether the summary's share of non-converged world-steps is above limit (default threshold())."""
    return summary["states"] > 0 and summary["nonconv"] > (threshold() if limit is None else float(limit))


def message(summary, iterations, substeps, tolerance, where="nablaengine", source="probe", g1_class=False):
    """The warning's text; g1_class (engines.is_g1_class of the model) with fewer than G1_ITERATIONS adds a line."""
    tol = f"{tolerance:.3g}" if tolerance is not None else "opt.tolerance"
    what = (f"{summary['states']} world-steps of a probe from the model's initial state" if source == "probe"
            else f"{summary['states']} world-steps")
    return (f"{where}: the Newton solver ran out of iterations before meeting the tolerance in "
            f"{summary['nonconv']:.1%} of {what} ({summary['worlds_nonconv']:.1%} of the worlds at least once; "
            f"threshold {threshold():.1%}) with iterations={iterations}, substeps={substeps}, tolerance={tol}. "
            f"Contact forces and gradients of those steps can be far off: raise iterations (e.g. "
            f"{2 * max(int(iterations), 1)}) and check with check_convergence(). Silence with DK_WARN_NONCONV=0 or "
            f"the warning category nablaengine.convergence.NonConvergenceWarning (docs/configuration.md)."
            + (f"\nThe paper/benchmark configuration of the G1 uses {G1_ITERATIONS} iterations."
               if g1_class and int(iterations) < G1_ITERATIONS else ""))


def report(summary, iterations, substeps, tolerance, where="nablaengine", source="probe", warn=True, stacklevel=3,
           g1_class=False):
    """Warn (NonConvergenceWarning) if summary exceeds the threshold and warn is set; returns whether it exceeds."""
    hit = exceeds(summary)
    if hit and warn:
        warnings.warn(message(summary, iterations, substeps, tolerance, where, source, g1_class), NonConvergenceWarning,
                      stacklevel=stacklevel)
    return hit


def _servo_ctrl(m, qpos):
    import mujoco
    u = np.zeros(m.nu)
    for a in range(m.nu):
        if (m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT and m.actuator_biasprm[a, 1] < 0
                and m.jnt_type[m.actuator_trnid[a, 0]] in (mujoco.mjtJoint.mjJNT_HINGE, mujoco.mjtJoint.mjJNT_SLIDE)):
            u[a] = qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
    lim = m.actuator_ctrllimited.astype(bool)
    u[lim] = np.clip(u[lim], m.actuator_ctrlrange[lim, 0], m.actuator_ctrlrange[lim, 1])
    return u


def probe_states(m, nworld=PROBE_WORLDS, seed=0):
    """(qpos, qvel, ctrl) float32, (nworld, nq / nv / nu): the model's first keyframe (else qpos0) in world 0 and
    perturbed copies in the others: hinge and slide joints +-0.05 (rad / m; inside limited ranges), free joints'
    positions +-5 mm and a rotation up to 0.05 rad, velocities N(0, 0.1), controls holding the pose (position servos'
    targets at their joints, others zero) plus +-2 % of a limited control range."""
    import mujoco
    rng = np.random.default_rng(seed)
    q0 = np.array(m.key_qpos[0] if m.nkey else m.qpos0, np.float64)
    u0 = np.array(m.key_ctrl[0], np.float64) if m.nkey and np.any(m.key_ctrl[0]) else _servo_ctrl(m, q0)
    qpos = np.tile(q0, (nworld, 1))
    qvel = rng.normal(0.0, 0.1, (nworld, m.nv))
    ctrl = np.tile(u0, (nworld, 1))
    for j in range(m.njnt):
        a = m.jnt_qposadr[j]
        t = m.jnt_type[j]
        if t == mujoco.mjtJoint.mjJNT_FREE:
            qpos[:, a:a + 3] += rng.uniform(-0.005, 0.005, (nworld, 3))
            for w in range(nworld):
                axis = rng.normal(size=3)
                axis /= np.linalg.norm(axis)
                ang = rng.uniform(0.0, 0.05)
                dq = np.concatenate([[np.cos(ang / 2)], np.sin(ang / 2) * axis])
                out = np.zeros(4)
                mujoco.mju_mulQuat(out, qpos[w, a + 3:a + 7], dq)
                qpos[w, a + 3:a + 7] = out
        elif t == mujoco.mjtJoint.mjJNT_BALL:
            continue
        else:
            qpos[:, a] += rng.uniform(-0.05, 0.05, nworld)
            if m.jnt_limited[j]:
                qpos[:, a] = np.clip(qpos[:, a], m.jnt_range[j, 0], m.jnt_range[j, 1])
    lim = m.actuator_ctrllimited.astype(bool)
    if lim.any():
        span = m.actuator_ctrlrange[lim, 1] - m.actuator_ctrlrange[lim, 0]
        ctrl[:, lim] += rng.uniform(-0.02, 0.02, (nworld, int(lim.sum()))) * span
        ctrl[:, lim] = np.clip(ctrl[:, lim], m.actuator_ctrlrange[lim, 0], m.actuator_ctrlrange[lim, 1])
    qpos[0], qvel[0], ctrl[0] = q0, 0.0, u0
    return qpos.astype(np.float32), qvel.astype(np.float32), ctrl.astype(np.float32)


def probe_com(info, m, params=None, foot_pairs=(), com_body=None, nworld=PROBE_WORLDS):
    """The com rows (nworld, info["com_words"]) of an unchanged world: zero COM offset and fixture placements, the
    model's own per-world parameter values; None where the build has inputs the probe cannot fill (terrain object
    slots, a servo state)."""
    if info.get("terrain") or int(info.get("act_words", 0) or 0):
        return None
    cw = int(info.get("com_words", 3))
    com = np.zeros((nworld, cw), np.float32)
    pw = int(info.get("param_words", 0) or 0)
    if pw:
        if params is None or m is None:
            return None
        com[:, cw - pw:] = params.pack(m.nv, **params.defaults(m, list(foot_pairs), com_body))
    return com
