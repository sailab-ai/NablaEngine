# Changelog

## Unreleased

- Forest engine: `DK_ADJ_POOL` (default `0`: the same code) moves the backward's contact geometry of box, cylinder and
  mesh pairs into kernels of its own ahead of `k_adjoint`. The forward is unchanged; the gradients are bitwise the
  default's, for box-box and mesh pairs to rounding. Metal builds refuse it.
  `scripts/forest/adj_pool_check.py`.

## 1.1.0 (2026-12-26)

- Fix (forest engine): a contact capacity above 128 (e.g. `max_contacts=192, max_rows=832`) faulted in `k_post` on
  some models with more than 64 dofs. Above 128 contacts, `k_post` now keeps at most 128 contacts / 576 rows in shared
  memory and runs larger worlds from global memory (same code, same results); capacities up to 128 are unchanged.
  `scripts/forest/capacity_check.py`.
- Fix (forest engine): models with more than 32 bodies (e.g. a G1 with hands and an object) gave no pose to bodies 32
  and above in distance queries (`dist_query`), so their slots read as far; per-world body parameters
  (`body_inertial` and the other body fields) now also build on these models.
- Fix (ray sensors): a robot-mesh BVH built with the surface-area heuristic could exceed the 32-entry traversal stack
  on unevenly tessellated meshes, and rays then missed hits. Splits now keep every leaf within depth 31; meshes that
  already fit build the same tree (from public PR #11 by @cmjang).
- Fix (Metal): models with a free body failed to build on 1.0.5 (`dkm_create failed`; reported in public issue #10 by
  @nhhung1810). A failed Metal build now raises with the compiler's error, and `DK_METAL_FFI_DEFINES` accepts the
  `-D` prefix.
- Fix (contacts): sphere-capsule contacts project the sphere's centre onto the capsule's segment exactly, as MuJoCo
  Warp 3.17 and MuJoCo C do (the engine added 1e-6 to |ab|^2, which moved the contact along short capsules). Both
  engines, forward and gradients; results change bitwise for models with sphere-capsule pairs (from public PR #7 by
  @squarerootminusone).
- Fix (forest engine): a world that queued more deferred convex pairs (mesh pairs; with `DK_DEFER_BOX=1` also
  box-box and capsule-box pairs) than the `k_ccd` queue holds lost those contacts and was flagged
  `OVERFLOW_CONTACTS`, although the contact and row capacities were not reached. Such pairs are now computed in
  `k_pre_a` (the same contacts, bit for bit), and the queue is sized from the model (at least 64, at most 1024 per
  world; `DK_CVQ_PER_WORLD` overrides it, see `docs/configuration.md`). Models with at most 64 such pairs are
  unchanged. The overflow warning now also names internal buffers that `max_contacts` does not change.
  `scripts/forest/cvq_check.py`.
- Forest engine: fixed-ratio mimic joints (`PhysicsParams(mimic=True)`, `forest_engine.mimic`). Every active joint
  equality that is a fixed ratio between two hinge / slide joints of one chain (polycoef `c0 c1 0 0 0`) holds exactly
  as a coupling of the two dofs instead of a soft constraint row; the dynamics are solved in the reduced coordinates
  (the Hessian, M and M + h kv folded, the solutions unfolded; the follower entries of the input state projected).
  Accepted against a reduced-coordinate reference on MuJoCo C quantities (`scripts/forest/mimic_check.py`; MuJoCo has
  no such mode): on a G1 with two Inspire hands (12 couplings) the per-world qvel error median is 1.3e-5 (the build
  without the switch against MuJoCo C: 1.5e-5) and the VJP against the reference's central differences 7.5e-5
  (relative); the equality rows' softness itself is 0.13 rad/s (median, leader dofs); also with a free object (65 dofs:
  nv128's tree factor of M). Not faster: the factors keep the full dof count (the followers' rows become the
  identity's). V100, 2048 worlds, 4 substeps, capacity 96 / 520, forward / forward + backward: that model 16.1 / 22.1 ms
  without, 17.9 / 23.3 ms with (+11 % / +5 %); a G1 + Inspire scene with an object pool (65 dofs) 27.4 / 83.6 ms
  without, 29.0 / 83.1 ms with. Default builds unchanged.
- Fluid forces (forest engine): MuJoCo's inertia-box and ellipsoid (`fluidshape="ellipsoid"`) fluid models
  (`opt.density`, `viscosity`, `wind`), forward and gradients, Euler and implicitfast (implicitfast adds the drag's
  velocity derivative to M, as MuJoCo). Models whose jointless bodies `envs.convert.to_engine` fused keep the source
  model's drag boxes. `to_engine(fluid="drop")` removes the fluid forces. A model without fluid forces builds the text
  it built before (`docs/engines.md`, "Fluid forces").
- Fluid (forest engine): per-axis linear drag coefficients (a resistive-force drag, one coefficient per box axis),
  forward and gradients, on chains up to 128 dofs (`docs/engines.md`).
- Forest engine: up to 128 hinge / slide ancestors per body (40 before), for long serial chains. Models with at most
  40 ancestors per body build the text they built before (`docs/engines.md`, "Deep chains").
- Fix (forest engine): a tree whose root is a chain of massless bodies (e.g. `to_engine`'s split of a multi-joint root
  into slides and a hinge) took its mass matrix about the root's origin, which does not follow the tree; far from the
  origin M lost its small entries to float32 cancellation and the step returned non-finite states. The point is now
  the first body below the root that carries mass or branches. Other models build the text they built before.
- Exact constraint diagonal (forest engine): a model with MuJoCo's `mjENBL_DIAGEXACT` flag, or
  `PhysicsParams(diagexact=True)`, regularizes every constraint row with the exact diagonal of J M^-1 J' at the
  current state, as MuJoCo 3.17 does, forward and adjoint (pyramidal and elliptic cones, condim 4, equality and tendon
  rows). Checked against MuJoCo C with the flag (`docs/engines.md`, "Exact constraint diagonal").
- Object pool (forest engine): `PhysicsParams.object_pool` gives one free body a fixed set of box / capsule / sphere
  geoms, and each world sets every slot's size, local pose and whether it collides, so one build holds objects of
  different shapes. Distance queries (`dist_query`), ray sensors and terrain builds see the pool. V100, 2048
  worlds, one control step of a G1 scene: 9.0 ms forward, 13.4 ms forward + backward (`docs/api.md`, "Object pool").
- Contact material per world (forest engine): `material_solref`, `material_solref_scale`, `material_solimp` and
  `material_friction` set one material, per world, for every contact of a set of geoms (`material_geoms=`), with
  gradients (`docs/api.md`, "Contact material per world"). Per-world parameters also work with the elliptic cone.
- Forest terrain builds of models with several trees (a robot and a free object): the object collides with terrain
  boxes, heightfields and object slots (`docs/terrain.md`, "Multi-tree models"). Terrain builds also take box robot
  geoms. The object slots' broad phase runs in full warps (`DK_TERRAIN_SLOT_PACK`, default 1, same results).
- Contact readout: every contact's geom, body, robot geom and target ids in one code space for terrain, object slots
  and the object pool (`info["contact_ids"]`), and `contact_ids.contact_matrix` for per-part contact forces
  (`docs/api.md`).
- BAM servo model (forest engine): per-joint servos (`Bam(joints=...)`, different servos on different joints), per-world
  physics parameters, unactuated free bodies after the robot, and terrain builds; BAM together with per-substep
  contact forces, `foot_wrench`, `contact_frame`, `sole_thickness` and `object_size` (`docs/actuators.md`).
- Tendon frictionloss (forest engine), forward and adjoint (`docs/equality.md`).
- Feature compatibility: one table of which combinations of build options, engines, backends, interfaces, switches and
  model properties are supported, allowed without verification or refused, checked by every entry point before the
  build (`nablaengine.compat`, `docs/compatibility.md`), and a pairwise combination check (`scripts/compat_pairs.py`).
- `envs.convert.to_engine(native_ccd="off")` sets MuJoCo's `mjDSBL_NATIVECCD` (box-box by the box-box primitive); the
  default is unchanged.
- Experimental (forest engine): `DK_SBB_MULTI=1` / `2`, the analytic box-box collision for models with several trees,
  with its record in the tape. Off by default.
- The fused backward of the ray sensors (`grad="first_order"`) sums in a fixed order, so its cotangents are bitwise
  the same from run to run (it used float atomics); the JAX and PyTorch gradients are now bitwise equal
  (`docs/sensors.md`).
- Metal: the fluid forces (inertia-box, ellipsoid, per-axis linear drag), tendon frictionloss, connect equalities and
  deep chains (more than 36 / 64 dofs, more than 64 bodies; checked up to 101 bodies) build and run, forward and
  gradients checked against float64 MuJoCo C. The object pool, the per-world contact materials and the exact
  constraint diagonal are refused on Metal with a message saying so.
- Fix (forest engine): on an H100, `k_post` faulted (CUDA error 700) on a G1 build with `max_contacts=32`,
  `max_rows=128`, where the split forward's shared-memory state holds the full capacity.
- Rollout extensions (`nablaengine.rollout_ext`, `DK_EXT_API` 1): `jax_ffi.init(rollout=<extension>)` builds an
  application's own CUDA (device / host / FFI source, its handlers) into the rollout library against a versioned API
  (`dk_ext_seq_step`, one control step of a world; host scratch and residency helpers; `jax_ffi.ext_call`,
  `build_info`, `ext_symbol`, `resolve_iterations`, `check_shape`). Reference extension and regression check: `scripts/ext_hook_check.py` (`docs/api.md`).
- `jax_ffi.rollout(..., parent=, bodies=)`: `parent` (B,) int32 starts world i from row `parent[i]` of S given states
  (qpos, qvel, warm, friction, com); bitwise an XLA gather followed by the rollout (G1, 64 worlds from 8 states, split
  and `DK_ROLLOUT_SEQ=1`). `bodies` keeps only the listed bodies in the per-step kinematics outputs.
- Experimental (forest engine): `DK_NEWTON_LS=2` / `3` add rounding-level line-search exits (a 1-D Newton target that
  rounds onto alpha, a bisection fallback, precomputed elliptic terms; mode 3 also starts at alpha = 1). Not bitwise
  (float32 rounding). In-hand reorientation scene on an H100: no gain over `DK_NEWTON_LS=1` (-1 .. +3 % ms per
  control step); accuracy against MuJoCo Warp unchanged (the same study also measured
  the separating-axis box-box, 25-34 % faster with a different contact set, and a smaller contact capacity).
- Experimental (forest engine, rollout builds): `DK_ROLLOUT_SEQ_WARPS=n` (with `DK_ROLLOUT_SEQ=1` and
  `DK_FOREST_LATENCY=1`) gives each world n warps in the sequence kernel. The extra warps run the capsule-box / box-box
  pairs' OBB tests and narrow phase in parallel ahead of the collision loop. Bitwise the default rollout. In-hand
  reorientation scene (RTX 3090): 1-5 % lower ms per control step than the latency mode alone at 1-64 worlds (1 world
  0.588 -> 0.559 ms at 6 warps). Fewer worlds fit one wave (82 at 6 warps), so larger batches are slower. Off by
  default; a build without it is byte-identical (`docs/configuration.md`).
- Experimental (forest engine, rollout builds): `DK_ROLLOUT_SEQ=1` runs a forward-only `jax_ffi.rollout` of H control
  steps as one kernel launch (`k_rollout_seq`, one block per world over all H x substeps), so no substep waits for the
  batch's slowest world. Bitwise the per-step rollout. For MPC-style planners: in-hand reorientation scene (RTX 3090,
  Newton cap 5): ms per control step 13-33 % lower than the per-step scan at 16-256 worlds, 3-6 % at 1 world; an
  MPPI cycle of 3 updates, horizon 50, 64 samples 151 -> 96 ms with `DK_FOREST_LATENCY=1` (83 ms adding
  `DK_NEWTON_LS=1`). Up to one wave of worlds per launch (`jax_ffi.rollout_seq_resident()`). Off by default; a
  build without it is byte-identical (`docs/configuration.md`).
- Forest engine: the Newton solve now ends after the first step that changes no constraint row's zone
  (`DK_NEWTON_ZONE_STOP=1`, previously opt-in): that step has reached the minimizer of the piecewise-quadratic cost, so
  the further refinement step is skipped. Results change at float32 rounding level (qvel per-world p99 <= 3.3e-6
  against the previous default; the MuJoCo Warp step gates are unchanged within rounding). B300, 4096 worlds,
  10 iterations: forward 9-13 % faster, forward + backward 5-8.5 % faster (G1, Microduck, H1, Go2).
  `DK_NEWTON_ZONE_STOP=0` restores the previous results bitwise.
- Metal: faster defaults for mid-size and large models. The split forward keeps its mass matrix and factor in device memory in every split build (`DK_METAL_POST_DEVICE`, previously above 32 dofs only), and part of the adjoint's state from 25 dofs up (`DK_METAL_ADJ_DEVICE`, previously above 32). Bitwise the same results. M4 Pro, 4096 worlds, forward-only: DMC humanoid −32 %, Microduck −23 %, Unitree Go2 −21 %, walker and hopper −4 to −5 %; small models unchanged. The split forward's contact arrays also move to device memory above 24 dofs (`DK_METAL_PRE_DEVICE`): Unitree G1 −5 % forward-only, −7 to −10 % forward with tape; DMC humanoid a further −3 %. k_post's read-only row and contact arrays move to device memory too (`DK_METAL_POST_ROWS`): forward-only −4 to −11 % at 4096 worlds across models.
- Metal: models with more than 32 bodies build (e.g. the Unitree G1 with hands, 45 bodies).
- `mlx_ffi.step` keeps its tape for its backward instead of running the forward a second time: a gradient through `step` costs one forward and one adjoint (G1 on an M4 Pro: 1.3-1.6x the env-steps/s of a gradient). Every `step` now records a tape (`tape_bytes` per step, kept until the gradient is taken); `forward` steps without one. Bitwise the same results. Contributed by Vittorio Pastore (sailab-ai/NablaEngine#5).
- Experimental (forest engine): `DK_CONTACT_REFRESH=k` runs the collision only every k-th substep (substep 0 of each
  control step, then every k-th); the substeps in between keep the last refresh's contacts and re-evaluate their
  distances and positions from witness points fixed to the geoms. Exact adjoint for these semantics. Off by default;
  a build without it is byte-identical (`docs/contact_refresh.md`).
- Experimental (forest engine): `DK_NEWTON_LS=1` ends a Newton line search at a fixed point of its passes (with an
  elliptic contact in the cone's middle zone the bracket can collapse onto adjacent floats, after which the default
  loop repeats the same alpha up to its 40-pass cap). Bitwise the default build. In-hand reorientation scene (V100):
  line-search passes per substep 24.5 -> 15.9 (Newton cap 3) and 94.0 -> 47.0 (cap 10); ms per control step at 1-256
  worlds 3-14 % lower at cap 3 and 12-18 % lower at cap 10 (native CCD; 4-13 % and 11-25 % with box-box by the
  separating-axis primitive). Off by default; a build without it is byte-identical
  (`docs/configuration.md`).
- `DK_FOREST_PROFILE=1`: the forest engine's FFI library with the phase cycle counters (`-DDK_PROFILE`), read with
  `jax_ffi.read_profile()`; `DK_UNIT_CACHE=1` reuses unchanged translation units' objects across library builds.
- Forward-only rollouts (forest engine): `init(rollout=True)` adds `jax_ffi.rollout(qpos, qvel, warm, ctrl_seq,
  friction, com)` (and `torch_ffi.rollout`), H control steps of B worlds in one call for sampling planners: `ctrl_seq`
  (H, B, nu) gives the state after every step (H, B, nq / nv) and the final warm start. The split forward enqueues all
  H steps' kernels from one handler (no XLA loop); with `DK_FOREST_FUSED=1` the whole rollout is one kernel launch.
  Bitwise H sequential `step` calls of the same forward mode; no tape, no gradient. Builds without the option are
  unchanged (`docs/api.md`, "Forward-only rollouts").
- Experimental: `DK_FFI_CMDBUF=1` builds the JAX FFI handlers command-buffer compatible
  (`xla::ffi::Traits::kCmdBufferCompatible`), so XLA can record them into CUDA graphs; with
  `XLA_FLAGS="--xla_gpu_enable_command_buffer=+WHILE --xla_gpu_enable_dynamic_slice_fusion=false"` a whole `lax.scan`
  over `step`, and its gradient, is one graph. Bitwise the default build's rollouts and gradients. No gain measured on a
  V100: G1 at 1 / 16 / 64 worlds 0.605 / 0.712 / 0.788 ms per control step by default, 0.615 / 0.722 / 0.800 as one
  graph; an in-hand reorientation scene unchanged within noise. Off by default; a build without it is byte-identical
  (`docs/configuration.md`, `docs/api.md` "XLA command buffers").
- `object_size` (forest engine): the size gradient through plane-box contacts. `g_params`' three `object_size`
  columns, zero until now, are the derivative of the step with respect to the box's half-extents (mass and inertia
  held) through the box's contacts with planes; the box's other contacts (with spheres, capsules, boxes, meshes,
  cylinders, ellipsoids) still add nothing to them. Every other output and gradient is bitwise unchanged, and builds
  without `object_size` are unchanged. Against float64 MuJoCo C central differences on a box resting, sliding, on an
  edge and tumbling on a plane: median relative error 1.6e-6 to 4.1e-6, p90 at most 3.2e-5
  (`scripts/forest/object_size_grad_check.py`; `docs/api.md`, "Object size").
- Fix: an `object_size` build of a model with plane-box pairs but no capsule-box pair failed at generation
  ("c_gsize reads left").
- Behaviour change: `EnginePhysics` (and `step` / `make_step`, which already did) runs 10 Newton iterations unless
  `iterations=` is passed; it no longer takes the model's `opt.iterations` (5 in mjlab's G1 model file). Callers who
  set `m.opt.iterations` to choose the iteration count must now pass `iterations=` (or `iterations="model"`, the
  previous behaviour, bitwise). A `SolverSettingWarning` says once when the model's value is not used; `init()`'s
  info records `opt_iterations` and `tolerance`, `EnginePhysics.solver` / `provenance.run_info` the effective settings.
- A warning when the Newton solve leaves many states non-converged: the first step function of each model and
  iteration count runs a short probe from the model's initial state and issues a `NonConvergenceWarning` (a
  `RuntimeWarning`) once if more than 5 % of its world-steps ran out of iterations before the tolerance held, e.g. the
  Franka with three stacked cubes at 5 iterations (7.5 %); the mjlab G1 at 10 iterations is silent. Nothing changes per
  step (the step's outputs and the jitted program are the same); about 0.5 s once in JAX, 0.07 s in PyTorch.
  `check_convergence()` (JAX and PyTorch) tests given states; `DK_WARN_NONCONV=0` turns it off,
  `DK_WARN_NONCONV_THRESHOLD` sets the share.
- Fix: `contact_grad` builds failed to compile on models with box-box contact pairs, whose contacts use the
  cooperative native-CCD backward pass (the default except on sm_90).
- Fix: `init(contact_surrogate=True)` failed to build on models with box-box contact pairs, for the same reason.
- `DK_NEWTON_ZONE_STOP=K` ends the forest engine's Newton solve after `K` consecutive steps that changed no
  constraint row's zone (default 1 since this release, see above; 0: off). With `K=1`, the mjlab G1 at 4096 worlds takes
  3.45 instead of 4.56 Newton iterations per substep. The gradient of a state with a row at its zone boundary can
  differ from `K=0` by a few percent.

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
