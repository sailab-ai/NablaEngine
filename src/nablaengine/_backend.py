"""The backend behind nablaengine.torch_ffi: "cuda" (the CUDA library, torch_ffi.py) or "metal" (Apple GPUs,
nablaengine.metal.ffi, the same interface on CPU tensors). The default is metal on macOS arm64 and cuda elsewhere;
$DK_BACKEND=cuda|metal overrides it. Standard library only."""
import importlib.abc
import importlib.util
import os
import platform
import sys


def name():
    """"cuda" or "metal"."""
    v = os.environ.get("DK_BACKEND", "").strip().lower()
    if v:
        if v not in ("cuda", "metal"):
            raise ValueError(f"$DK_BACKEND={v!r}: cuda or metal")
        return v
    return "metal" if sys.platform == "darwin" and platform.machine() == "arm64" else "cuda"


def torch_device():
    """The torch device of torch_ffi's tensors: "cpu" on the metal backend (memory the GPU shares), else "cuda"."""
    return "cpu" if name() == "metal" else "cuda"


class _MetalTorchFFI(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """`import nablaengine.torch_ffi` gives nablaengine.metal.ffi."""

    def find_spec(self, fullname, path=None, target=None):
        return importlib.util.spec_from_loader(fullname, self) if fullname == "nablaengine.torch_ffi" else None

    def create_module(self, spec):
        from nablaengine.metal import ffi
        return ffi

    def exec_module(self, module):
        pass

    def get_code(self, fullname):
        return compile("print('nablaengine.torch_ffi is the Metal backend here: nothing to build, init() builds and caches "
                       "the engine on first use')", "<nablaengine.torch_ffi>", "exec")


def install():
    """On the metal backend: route nablaengine.torch_ffi to nablaengine.metal.ffi (from nablaengine/__init__.py)."""
    if name() == "metal" and not any(isinstance(f, _MetalTorchFFI) for f in sys.meta_path):
        sys.meta_path.insert(0, _MetalTorchFFI())
