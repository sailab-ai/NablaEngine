# Changelog

## 1.0.5

- Experimental: the PyTorch interface on Apple GPUs (Metal). On macOS 14 or later on arm64,
  `nablaengine.torch_ffi` runs the engine on the Mac's GPU with CPU tensors, selected automatically
  (`DK_BACKEND=cuda|metal` overrides); the engine's source is translated to Metal and compiled on first use, no CUDA
  toolkit or Xcode needed (the Command Line Tools are). `python -m nablaengine.metal.check` checks an installation
  against MuJoCo C. On an M4 Pro, the G1 at 4096 worlds: 138k env-steps/s forward, 103k forward + backward. The JAX
  interface stays CUDA only. `docs/api_torch.md`, "Apple GPUs (Metal)".
- Experimental: `nablaengine.mlx_ffi`, the engine's step on MLX arrays on Apple GPUs (`pip install "nablaengine[mlx]"`,
  no PyTorch): `init`, `step` (differentiable with `mx.grad` / `mx.vjp` in `qpos`, `qvel`, `ctrl`) and `forward`,
  bitwise `torch_ffi`'s results on Metal.
- `examples/train_bptt.py`: a DMC policy learned by backpropagation through time, on either backend.
- Fix: on forest models the library's kinematics kernels do not cover (several trees, free bodies other than body 1,
  slides: `info["kinematics_error"]`), `torch_ffi.kinematics` and `torch_ffi.step` / `forward` / `backward` with
  kinematics ran those kernels anyway (wrong outputs, non-finite gradients). They now use
  `nablaengine.dyn_query`'s kinematics, as `jax_ffi` does; an entry that cannot raises `ValueError`.
  `nablaengine.dyn_query` now takes `PhysicsParams` `body_inertial`. With per-world masses, a subtree lighter than
  mjMINVAL takes its body's COM as `subtree_com` (as MuJoCo) instead of NaN.
- Fix: the `PhysicsParams` fields `foot_offset` and `sole_thickness` together failed to build (`RuntimeError`).
- Fix: `torch_ffi.init()` without a model loaded the cached library of the default model even when `$DK_ENGINE`
  selected the other engine; it now uses (or builds) the library of the engine `$DK_ENGINE` selects.
- Per-world actuator gains on the forest engine: the `PhysicsParams` fields `actuator_kp` and `actuator_kv` (one
  value per actuator, `PhysicsParams(..., nu=model.nu)`) set each position servo's kp and kv, as MuJoCo with
  `gainprm` / `biasprm` changed, with gradients. Against float64 MuJoCo C (a hand scene with saturated servos, the
  G1), median relative error: forward 4.2e-7 / 5.4e-7, kp gradients 5.8e-7 / 1.8e-6, kv gradients 7.2e-7 / 2.7e-6.
- Experimental: `DK_FOREST_FUSED=1` builds the forest engine's FFI forward as one kernel per control step
  (`k_substep`) instead of two kernels per substep, for small batches. RTX 3090, ms per control step: G1 0.45 ->
  0.41 at 1 world, Allegro hand + cube 1.41 -> 1.25 at 64 worlds and 1.94 -> 1.62 at 256; slower from a few hundred
  worlds on (G1 at 4096: 2.65 -> 8.60). Not bitwise with the default forward on every model (float32 rounding).
  Refused with the tree engine, `DK_FOREST_LATENCY=1`, noslip and more than 64 dofs. Off by default.
- `DK_FOREST_LATENCY=1` also builds for models with mesh pairs (it raised `ValueError`): `k_pre` collides them itself.
  Revo3 hand + cube on a V100: forward -6% at 1 world, -31% at 16, -27% at 64; the same bits.
- The FFI library build runs at most one nvcc job per 3 GB of available host memory by default (it used every
  CPU, which could exhaust host memory); `DK_BUILD_JOBS` still sets the count. A build killed by the system names
  `DK_BUILD_JOBS` in its error.
- Experimental: `DK_FOREST_BAM_C2=1` runs the forest engine's BAM adjoint pass through M(q) as channel-2-only sweeps
  (a faster backward). Off by default.
- Experimental: `DK_FOREST_REUSE_SMALL=1` re-uses the forest engine's Newton factor for models with at most 32
  dofs (`chol_solve_small`), with results bitwise those without the re-use. Off by default.
- Experimental: `DK_ADJ_STAGE=auto` uses `2` on the forest engine for models without contacts between two moving
  bodies (the same gradients bitwise, a smaller adjoint), else `3`. The default stays `3`.
- Experimental: `DK_FOREST_TREE_CHOL=mass|1`, the tree-sparse Cholesky in the forest engine (one-tree models,
  at most 64 dofs); `DK_TREE_CHOL_EMIT=recip` emits it with reciprocal pivots. Off by default.
- Fix: `scripts/orin/smoke.py` runs from the public tree (it imported a script that is not included).
- Docs: any nonzero `normal` also freezes near-parallel capsule-capsule contacts' segment parameters (`docs/api.md`).
- The PyPI workflow also runs when a GitHub release is published.
- Cleanup of docstrings, comments and example output paths.
- Fix: `set_terrain` and the ray sensors default to this process's GPUs, so one process per GPU with
  `jax.distributed` works.
- Fix: warp synchronisation at the entry of the tree-sparse Cholesky factor and solve (`DK_FOREST_TREE_CHOL`; a
  latent race, results unchanged).

## 1.0.2

- Available on PyPI: `pip install nablaengine`; the wheel includes the default fixtures (the G1 model and the corpus
  `mf_s0`), so the quick start runs without a checkout.

## 1.0.1

- Pollen Robotics' Microduck (20 dofs, XL330 servos) as an engine model, with BAM servo checks
  (`scripts/bam_check.py --model microduck`). Contributed by @ryougi1201 in #3.
- README: an overview of the supported scenes.

## 1.0.0

- **Forest engine**, now the default for every model: several kinematic trees, hinge and slide roots, motors and
  affine actuators, Euler, joint springs, gravity compensation, up to 64 bodies. `DK_ENGINE=tree` or
  `engines.prefer_tree(m)` keeps the G1 engine for G1-class models (`docs/engines.md`).
- Contact geoms: cylinders, ellipsoids and convex meshes; contact margins; noslip (pyramidal cone).
- Per-joint limit and per-dof frictionloss solref / solimp; MuJoCo's direct solref form.
- Joint and connect equality constraints, fixed tendons (`docs/equality.md`).
- Contact forces, contact materials, gradients of the contact output (`contact_grad=True`).
- Per-world parameters: masses, inertias, COM offsets, gravity, external wrenches, foot and physics parameters,
  inverse weights (`docs/api.md`).
- Dynamics queries: mass matrix, bias force, point Jacobians with their VJP (`nablaengine.dyn_query`).
- Actuator models: torque-speed limits (`init(actuator="unitree_g1")` or a `motor.MotorLimits`) and the BAM servo
  model for Dynamixel XL330 servos (`init(actuator="bam")`, parameters from Rhoban's BAM; `docs/actuators.md`).
- Sensors with gradients: depth camera, LiDAR, height scan and IMU, per-world objects and their geometry
  (`nablaengine.sensors`, `nablaengine.object_geometry`, `docs/sensors.md`).
- Capacity: `init(max_contacts=, max_rows=)` raise the per-world contact and constraint-row limits.
- DeepMind Control Suite and Brax tasks and a MuJoCo model converter (`nablaengine.envs`, `docs/envs.md`).
- Capability codes that name what a refused model needs (T0-T14, H codes).
- Fix: implicit integration of standalone free bodies includes MuJoCo's gyroscopic term (off by default on sm_90
  until verified there).
- Experimental: models with 65-128 dofs or more than 64 bodies; contact supports beyond 32 dofs; margins on convex
  pairs; spatial tendons; muscles and activation dynamics; distance queries (`nablaengine.dist_query`);
  contact-gradient surrogates (`cone_mu`, `impulse_clip`); per-world frictionloss; foot offsets and sand on terrain;
  `DK_FOREST_CHOL_BLK`, `DK_FOREST_LATENCY`, `DK_MIDPHASE`, `capacity_diag`; Jetson Orin build notes
  (`docs/orin.md`); JAX 0.4.38.

## 0.2.0

- **Other robots.** Models of the engine's class beyond the G1:
  - 7 to 64 dofs (the G1 has 35) and up to 8 children per body (quadrupeds);
  - joint damping and frictionloss;
  - box-box contacts following MuJoCo Warp's general convex collision (GJK, EPA, multi-contact clipping), with an
    exact adjoint;
  - `init(com_body=...)` names the body of the per-world COM offset.

  Validated against MuJoCo Warp and float64 MuJoCo on the Unitree Go1, Go2, A1 and H1, ANYbotics ANYmal C, Boston
  Dynamics Spot, Booster T1, ROBOTIS OP3 and Berkeley Humanoid (`docs/robots.md`, `docs/api.md` Other robots).
  `scripts/robots/` exports and checks a model. The G1's builds are unchanged (bitwise).
  The Unitree H1 was first brought to the engine by @ShaoxiongYao in #1; 0.2.0's implementation supersedes it.
- **Terrain.** Static boxes and heightfields shared by every world, uploaded at run time without recompiling:
  - MuJoCo's closed-form box contacts;
  - two heightfield contact modes (analytic sample points, or MuJoCo's prisms measured exactly);
  - the adjoint;
  - a height scan (`raycast`, as mjlab's `RayCastSensor`).

  Available in PyTorch and JAX (`init(terrain=TerrainConfig(...))`, `set_terrain`; `docs/terrain.md`). Checked against
  MuJoCo Warp with `scripts/terrain_check.py` on the committed scenes `fixtures/mjlab/g1_terrain_*.mjb`.

## 0.1.0

First release.

- The fused CUDA engine for the Unitree G1 (mjlab model): one control step for thousands of worlds per call, with
  MuJoCo's physics and an analytic adjoint of the step.
- JAX interface (`nablaengine.jax_ffi`, `docs/api.md`, extra `nablaengine[jax]`) and PyTorch interface
  (`nablaengine.torch_ffi`, `docs/api_torch.md`, extra `nablaengine[torch]`), with bitwise the same results; the
  PyTorch one needs no JAX and runs a library built once per GPU architecture.
- Diagnostics on the device, including worlds beyond the contact (64) or constraint-row (192) capacity, whose extra
  contacts / rows are dropped: counted and flagged, with optional warnings (`set_overflow_warnings`).
- Verification against MuJoCo Warp, float64 MuJoCo and MJX (`scripts/verify.sh`, `docs/verification.md`) and the
  benchmark harness (`benchmarks/`).
