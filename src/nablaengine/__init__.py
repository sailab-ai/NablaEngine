"""NablaEngine (package nablaengine): fused, differentiable physics kernels (one CUDA block per world) for the Unitree G1 humanoid (the mjlab
model), with an analytic adjoint and a JAX interface."""

__version__ = "1.0.5"

from nablaengine import _backend

_backend.install()
