"""The engine's Metal build on an Apple GPU: persistent shared buffers (numpy views) and multi-step rollouts and their
adjoints in one command buffer, through the host library (ffi.host_library())."""
import ctypes
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def last_error(L, most=8):
    """Why the host library's last create call failed (engine.swift: dkm_last_error). Of a Metal compiler's output the
    errors with their source lines only (it lists every warning too; DK_METAL_DEBUG=1 prints all of it)."""
    L.dkm_last_error.restype = ctypes.c_char_p
    lines = (L.dkm_last_error() or b"").decode(errors="replace").splitlines()
    at = [i for i, x in enumerate(lines) if re.search(r":\d+:\d+: (fatal )?error: ", x)]
    if not at:
        return "\n".join(lines) or "unknown reason (DK_METAL_DEBUG=1 prints more)"
    head = re.sub(r": program_source:.*", "", lines[0])
    out = [head] + [x.removeprefix(head + ": ") for i in at[:most] for x in lines[i:i + 2]]
    return "\n".join(out + ([f"... {len(at) - most} more errors"] if len(at) > most else []))


class MetalEngine:
    FLAGS = {1: "a geom pair the engine does not collide", 2: "more contact points than a pair holds", 4: "more contacts than max_contacts",
             8: "a multi-contact case the engine does not cover", 16: "more constraint rows than max_rows"}

    def __init__(self, metallib, gen_dir, nworld, horizon=1, lib=None, nsub=4, strict=True):
        """strict: forward() and adjoint() raise when a world ran past a capacity of the build or hit a case the engine
        does not cover (in any step of the call); False: the caller reads self.flags / self.adj_flags itself."""
        meta = json.load(open(Path(gen_dir) / "meta.json"))
        self.nw, self.nq, self.nv, self.nu, self.T = nworld, meta["nq"], meta["nv"], meta["nu"], horizon
        self.nsub, self.maxcon = nsub, meta["maxcon"]
        self.con_words = int(meta.get("con_words", 12 if meta.get("engine") == "forest" else 8))
        ci = meta.get("contact_info")
        if ci:
            from nablaengine.jax_ffi import con_width
            self.con_width = con_width(dict(contact_forces=ci, maxcon=self.maxcon, con_words=self.con_words), nsub)
        else:
            self.con_width = self.maxcon * self.con_words
        host_maxcon = max(self.maxcon, -(-self.con_width // 12))
        self.nefc, self.strict = meta.get("nefc"), strict
        self.rec = meta["rec_words"]
        self.stride = 2 * self.nv + 2
        if lib is None:
            from nablaengine.metal.ffi import host_library
            lib = host_library()
        L = ctypes.CDLL(str(lib))
        L.dkm_create.restype = ctypes.c_void_p
        L.dkm_create.argtypes = [ctypes.c_char_p] + [ctypes.c_int32] * 7
        L.dkm_buffer.restype = ctypes.c_void_p
        L.dkm_buffer.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        for f in (L.dkm_forward, L.dkm_adjoint):
            f.restype = ctypes.c_int32
        L.dkm_forward.argtypes = [ctypes.c_void_p] + [ctypes.c_int32] * 4
        L.dkm_adjoint.argtypes = [ctypes.c_void_p] + [ctypes.c_int32] * 3
        L.dkm_last_gpu_seconds.restype = ctypes.c_double
        L.dkm_last_gpu_seconds.argtypes = [ctypes.c_void_p]
        L.dkm_destroy.argtypes = [ctypes.c_void_p]
        self._L = L
        self.com_words = int(meta.get("com_words", 3))
        self.gu_words = int(meta.get("gu_words", self.nu))
        self.info_words = int(meta.get("info_words", 4))
        self.gcon_floats = 4 + nworld * self.con_width if meta.get("contact_grad") else 0
        if self.info_words != 4 or self.gcon_floats:
            L.dkm_create_ex2.restype = ctypes.c_void_p
            L.dkm_create_ex2.argtypes = [ctypes.c_char_p] + [ctypes.c_int32] * 12
            self._h = L.dkm_create_ex2(str(metallib).encode(), nworld, self.nq, self.nv, self.nu, host_maxcon, self.rec,
                                       self.nsub, horizon, self.com_words, self.gu_words, self.info_words,
                                       self.gcon_floats)
        elif self.com_words != 3 or self.gu_words != self.nu:
            L.dkm_create_ex.restype = ctypes.c_void_p
            L.dkm_create_ex.argtypes = [ctypes.c_char_p] + [ctypes.c_int32] * 10
            self._h = L.dkm_create_ex(str(metallib).encode(), nworld, self.nq, self.nv, self.nu, host_maxcon, self.rec,
                                      self.nsub, horizon, self.com_words, self.gu_words)
        elif self.nu != self.nv - 6:
            L.dkm_create_nu.restype = ctypes.c_void_p
            L.dkm_create_nu.argtypes = [ctypes.c_char_p] + [ctypes.c_int32] * 8
            self._h = L.dkm_create_nu(str(metallib).encode(), nworld, self.nq, self.nv, self.nu, host_maxcon, self.rec,
                                      self.nsub, horizon)
        else:
            self._h = L.dkm_create(str(metallib).encode(), nworld, self.nq, self.nv, host_maxcon, self.rec, self.nsub, horizon)
        if not self._h:
            raise RuntimeError(f"dkm_create failed: {last_error(L)}")
        nw, nq, nv, nu, T, st = nworld, self.nq, self.nv, self.nu, horizon, self.stride
        v = self._view
        self._state = [dict(qpos=v(f"qpos{i}", (nw, nq)), qvel=v(f"qvel{i}", (nw, nv)), warm=v(f"warm{i}", (nw, nv)),
                            bam=v(f"bam{i}", (nw, st))) for i in (0, 1)]
        self._cot = [dict(gq=v(f"gq{i}", (nw, nq)), gv=v(f"gv{i}", (nw, nv)), gb=v(f"gb{i}", (nw, st))) for i in (0, 1)]
        self.ctrl, self.gctrl = v("ctrl", (T, nw, nu)), v("gctrl", (T, nw, self.gu_words))
        self.fric, self.com = v("fric", (nw,)), v("com", (nw, self.com_words))
        self.lossq, self.lossv = v("lossq", (T, nw, nq)), v("lossv", (T, nw, nv))
        self.info, self.adj_info = v("info", (nw, self.info_words), np.int32), v("adj_info", (nw,), np.int32)
        self.gcon = v("gcon", (self.gcon_floats,)) if self.gcon_floats else None
        self.flags, self.adj_flags = v("flags", (nw,), np.int32), v("adj_flags", (nw,), np.int32)
        self.con = v("ocon", (nw, self.con_width))
        self.tape = v("tape", (T, nw, self.nsub * self.rec))
        self.fric[:] = 1.0

    def _view(self, name, shape, dtype=np.float32):
        p = self._L.dkm_buffer(self._h, name.encode())
        if not p:
            raise KeyError(name)
        n = int(np.prod(shape))
        ctype = ctypes.c_float if dtype == np.float32 else ctypes.c_int32
        return np.ctypeslib.as_array((ctype * n).from_address(p)).reshape(shape)

    def state(self, t):
        """The state before control step t (after step t - 1): dict of views qpos, qvel, warm, bam."""
        return self._state[t & 1]

    def cot(self, t):
        """The cotangents of state(t): dict of views gq, gv, gb."""
        return self._cot[t & 1]

    def forward(self, t0=0, t1=1, iterations=10, tape=False):
        rc = self._L.dkm_forward(self._h, t0, t1, iterations, int(tape))
        if rc:
            raise RuntimeError(f"dkm_forward: {rc}")
        self._check(self.flags, "forward")
        return self._L.dkm_last_gpu_seconds(self._h)

    def _check(self, flags, what):
        bad = flags & 31
        if self.strict and bad.any():
            why = "; ".join(f"{int((bad & bit != 0).sum())} worlds: {text}" for bit, text in self.FLAGS.items() if (bad & bit).any())
            raise RuntimeError(f"{what}: results are not valid in {int((bad != 0).sum())} of {self.nw} worlds ({why}); "
                               f"this build holds {self.maxcon} contacts and {self.nefc} rows per world (gen_source.py --max-contacts / --max-rows)")

    def adjoint(self, t0=0, t1=1, loss=False):
        rc = self._L.dkm_adjoint(self._h, t0, t1, int(loss))
        if rc:
            raise RuntimeError(f"dkm_adjoint: {rc}")
        self._check(self.adj_flags, "adjoint")
        return self._L.dkm_last_gpu_seconds(self._h)

    def kin_setup(self, metallib, nbody):
        """The kinematics outputs (a metallib from gen_source.py --kinematics: k_kin, k_kin_vjp of
        nablaengine.g1_engine.kinematics): views kin_in (q, v, com), kin_out (qpos_n, xpos, xquat, cvel, subtree_com),
        kin_cot (their cotangents), kin_gin (gq, gv added to the VJP's result), kin_grad (gq, gv)."""
        L = self._L
        L.dkm_kin_setup.restype = ctypes.c_int32
        L.dkm_kin_setup.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_int32]
        for f in (L.dkm_kinematics, L.dkm_kinematics_vjp):
            f.restype, f.argtypes = ctypes.c_int32, [ctypes.c_void_p, ctypes.c_int32]
        if L.dkm_kin_setup(self._h, str(metallib).encode(), nbody):
            raise RuntimeError(f"dkm_kin_setup failed: {last_error(L)}")
        nw, nq, nv, nb, v = self.nw, self.nq, self.nv, nbody, self._view
        self.kin_in = dict(q=v("kin_q", (nw, nq)), v=v("kin_v", (nw, nv)), com=v("kin_com", (nw, self.com_words)))
        shp = dict(qpos_n=(nw, nq), xpos=(nw, nb, 3), xquat=(nw, nb, 4), cvel=(nw, nb, 6), subtree_com=(nw, nb, 3))
        self.kin_out = {k: v("kin_" + n, shp[k]) for k, n in zip(shp, ("qn", "xpos", "xquat", "cvel", "sc"))}
        self.kin_cot = {k: v("g_" + n, shp[k]) for k, n in zip(shp, ("qn", "xpos", "xquat", "cvel", "sc"))}
        self.kin_gin = dict(gq=v("kin_gqin", (nw, nq)), gv=v("kin_gvin", (nw, nv)))
        self.kin_grad = dict(gq=v("kin_gq", (nw, nq)), gv=v("kin_gv", (nw, nv)))

    def kinematics(self, n=None):
        """k_kin on the first n worlds of kin_in -> kin_out."""
        rc = self._L.dkm_kinematics(self._h, self.nw if n is None else n)
        if rc:
            raise RuntimeError(f"dkm_kinematics: {rc}")

    def kinematics_vjp(self, n=None):
        """k_kin_vjp: kin_cot (+ kin_gin) -> kin_grad for the first n worlds of kin_in."""
        rc = self._L.dkm_kinematics_vjp(self._h, self.nw if n is None else n)
        if rc:
            raise RuntimeError(f"dkm_kinematics_vjp: {rc}")

    def close(self):
        if self._h:
            self._L.dkm_destroy(self._h)
            self._h = None
