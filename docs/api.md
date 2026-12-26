# API reference

NablaEngine runs B worlds of a MuJoCo model on the GPU, one control step per call, with an analytic adjoint. It has a
JAX interface (`nablaengine.jax_ffi`, XLA FFI custom calls with `jax.custom_vjp`) and a PyTorch interface
(`nablaengine.torch_ffi`, `torch.autograd`) over the same CUDA library. This page uses the JAX names; the PyTorch
functions have the same names, arguments and results (see "PyTorch" below).

## Overview

- **Two engines, one interface.** The code is generated from the model by one of two engines: the **forest engine**
  (the default for every model: several kinematic trees, hinge or slide roots, motors, Euler; up to 64 dofs, or 128 as an experimental feature) and the
  **G1 engine** (single free-tree legged robots, opt-in with `engines.prefer_tree(m)` or `DK_ENGINE=tree`). Callers use
  the same functions and options with either; `info["engine"]` (`"g1"` or `"forest"`) says which one was built.
  Details: `docs/engines.md`.
- **Builds.** The library is generated for the model and compiled by nvcc on first use (about 15 s per GPU
  architecture), then loaded from a cache (`$DK_CACHE_DIR`, default `~/.cache/nablaengine`) keyed by the sources, the
  model, the options, the nvcc version and XLA's FFI headers.
- **Precision.** Everything is float32.

## `init`

```python
info = jax_ffi.init(model_dir=None, model=None, foot_pairs=None, terrain=None, com_body=None, params=None,
                    max_contacts=None, max_rows=None, motor_limits=None, contact_forces=False, actuator=None,
                    contact_surrogate=False, foot_wrench=None, contact_frame=False, contact_grad=False,
                    noslip_pairs=None, foot_normal=False, capacity_diag=False, rollout=False)
```

Loads (or builds) the library for a model and registers the FFI targets. Idempotent, and called implicitly by every
traced call. One library per process.

- `model` / `foot_pairs`: an `MjModel` and the indices of the contact pairs that take the per-world `friction` input.
  Without `model`, the bundled fixtures (`model_dir`, default `$DK_FIXTURES`, else `fixtures/mjlab` of the checkout,
  else the copy packaged with the wheel) are used.
- `com_body`: the body that takes the per-world COM offset `com` (default `torso_link` on a G1-class model; the forest
  engine has no default for other models).
- The other arguments are build options described in the sections below (`terrain`: `docs/terrain.md`; `rollout`:
  "Forward-only rollouts").
- Every entry point checks the combination of build options, engine, backend and model against one compatibility
  table before it builds (`nablaengine.compat`); an unsupported combination raises with the reason. The table:
  `docs/compatibility.md`.

The returned dict holds the library path and cache key, `arch`, `arch_flags`, `engine`, `forward` (`"split"`, or
`"fused"` with `DK_FOREST_FUSED=1`), `adj_stage`, `com_body`, `com_layout` (`{name: (offset, width)}` of the `com`
row), `com_words`, `con_words` (words per contact), `maxcon`, `nefc`, `kinematics_error` (why the library's kinematics
kernels do not cover the model, else empty) and `built`. Log it with your results.

## Shapes

For the bundled mjlab Unitree G1: `nq = 36`, `nv = 35`, `nu = 29`. B is read from the arrays at run time: one library
serves every batch size.

| argument | shape | meaning |
|---|---|---|
| `qpos` | (B, nq) | joint positions (free joint: position, unit quaternion w x y z) |
| `qvel` | (B, nv) | joint velocities |
| `warm` | (B, nv) | Newton warm start (`qacc_warmstart`); the step returns the next one |
| `ctrl` | (B, nu) | actuator controls, held over the control step |
| `friction` | (B,) | friction of the `foot_pairs` contacts (pass the model's value where it is not randomized) |
| `com` | (B, `info["com_words"]`) | COM offset of `com_body` (3 words), then any per-world parameters |

A control step is `substeps` substeps of the model's timestep (4 x 5 ms for the G1).

## `step` and `make_step`

```python
qpos1, qvel1, warm1 = jax_ffi.step(qpos, qvel, warm, ctrl, friction, com, *, iterations=10, substeps=4,
                                   clamp_kv=0, normal=3, clamp_soft=None, grad_decay=1.0, kinematics=False,
                                   contacts=False, act=None, cone_mu=0.0, impulse_clip=None)
step_fn = jax_ffi.make_step(iterations=10, substeps=4, clamp_kv=0, normal=3, clamp_soft=None, grad_decay=1.0,
                            kinematics=False, contacts=False, cone_mu=0.0, impulse_clip=None)
```

One differentiable control step. Options are static Python values; `make_step` returns the cached `custom_vjp`
function for one combination, so jit caches stay valid. Without differentiation the step runs without a tape. Under
`jax.vjp` / `jax.grad` the forward writes a tape (`tape_bytes(nworld)` bytes) and the backward replays the forward's
own contacts, rows and solver state; the result is deterministic. The VJP returns cotangents for `qpos` (in qpos
form), `qvel` and `ctrl`, and zeros for `warm`, `friction` and `com` (unless per-world parameters are built in).

```python
outs, pull = jax.vjp(lambda q, v, u: jax_ffi.step(q, v, warm, u, friction, com)[:2], qpos, qvel, ctrl)
g_qpos, g_qvel, g_ctrl = pull((cot_qpos, cot_qvel))
```

`iterations` is the number of Newton iterations per substep (`"model"`: the model's `opt.iterations`); `substeps` the
substeps per control step. The gradient
options are below; they change only the backward, so one forward and tape serve every gradient variant.

## `forward` and `backward`

```python
qpos1, qvel1, warm1, info, tape = jax_ffi.forward(qpos, qvel, warm, ctrl, friction, com, *, iterations=10,
                                                  substeps=4, tape=True, kinematics=False, contacts=False, act=None)
g_qpos, g_qvel, g_ctrl, binfo = jax_ffi.backward(tape, friction, com, g_qpos1, g_qvel1, *, substeps=4, clamp_kv=0,
                                                 normal=3, ctrl=None, clamp_soft=None, kinematics=None, act=None,
                                                 g_act=None, cone_mu=0.0, impulse_clip=None, g_contacts=None)
```

The same computation without `custom_vjp` (traceable). `info` is (B, 4) int32 per world: Newton iterations of the
last substep, contacts, constraint rows, unsupported/overflow bits. `binfo` (B,) int32 holds the adjoint's flags,
or-ed with `NONFINITE_* << NONFINITE_SHIFT` where a gradient or incoming cotangent is NaN / inf. `clamp_kv=2` needs
the step's `ctrl`. `backward` never applies `grad_decay`.

## Forward-only rollouts

```python
info = jax_ffi.init(model=m, foot_pairs=[], rollout=True)             # forest engine; also torch_ffi.init
qs, vs, warm_H = jax_ffi.rollout(qpos, qvel, warm, ctrl_seq, friction, com, *, iterations=None, substeps=4,
                                 kinematics=False, info=False, parent=None, bodies=None)
# ctrl_seq (H, B, nu) -> qs (H, B, nq), vs (H, B, nv): the state after every control step; warm_H (B, nv)
```

H control steps of B worlds in one call, for sampling planners (MPPI and similar) that evaluate many short rollouts.
The results are bitwise those of H sequential `step` calls with the same forward mode. There is no tape and no
gradient: differentiating through `rollout` fails.

- Split forward (default): one FFI handler enqueues the kernels of all H steps, with no XLA loop around them.
- `DK_FOREST_FUSED=1`: the whole rollout is one kernel launch.
- `DK_ROLLOUT_SEQ=1` (experimental): the whole rollout is one kernel launch on the split forward, one block per world,
  so no substep waits for the batch's slowest world. Used while the batch fits one wave of the GPU
  (`jax_ffi.rollout_seq_max()`); larger batches take the per-step launches. Bitwise the per-step rollout. Not with
  `DK_FOREST_FUSED=1`. `DK_ROLLOUT_SEQ_WARPS` gives each world more warps (`docs/configuration.md`).

Options:

| option | meaning |
|---|---|
| `iterations`, `substeps` | as `step`'s; `friction` and `com` stay the same over the rollout |
| `kinematics=True` | also the kinematics outputs of every step's state, (H, B, ...) each |
| `bodies=[...]` | with `kinematics=True`: keep only these body ids in `xpos`, `xquat`, `cvel`, `subtree_com` |
| `parent` | (B,) int32: world i starts from row `parent[i]` of `qpos`, `qvel`, `warm`, `friction` and `com`, which then have S rows each; bitwise a gather of those rows followed by the rollout (resampling, one start for every world) |
| `info=True` | also the forward info per step, (H, B, 4) int32, as `forward`'s |

`torch_ffi.rollout(qpos, qvel, warm, ctrl_seq, friction, com, *, iterations=None, substeps=4, info=False)` is the
PyTorch form (no autograd; no `kinematics`, `parent` or `bodies`). The diagnostics count a rollout as one forward
call of H x B worlds. No contact table is returned. A library built without `rollout=True` is unchanged.

Not available (`ValueError`): the G1 engine (route the model with `engines.prefer_forest(m)`), actuator states (BAM,
activations), the contact-force options, `capacity_diag` and fixed-ratio mimic joints.

```python
# MPPI-style: 64 noisy control sequences from one start state
ctrl_seq = u_nominal[:, None, :] + sigma * jax.random.normal(key, (H, 64, m.nu))
parent = jnp.zeros(64, jnp.int32)
qs, vs, _ = jax_ffi.rollout(q0[None], v0[None], w0[None], ctrl_seq, fr0[None], com0[None], parent=parent)
```

### Rollout extensions (experimental)

An application can build its own CUDA code (an in-kernel cost, a resampling step) into the rollout library without
patching the engine. Pass an extension object as `jax_ffi.init(..., rollout=ext)`. It provides:

| method | returns |
|---|---|
| `key()` | a string that identifies its source |
| `device_source(ctx)` | CUDA inserted next to the rollout kernels |
| `host_source(ctx)` | host code (launches, `extern "C"` entry points) |
| `ffi_source(ctx)` | XLA FFI handlers that call the entry points |
| `handlers()` | `[(kind, symbol), ...]`, the handlers to register |

`ctx` (`nablaengine.rollout_ext.ExtContext`) has `prefix` (the symbol prefix for entry points), `seq` (whether the
one-launch API is present), `model`, `com_words` and `api`. The library's cache key hashes the whole source, so an
engine change rebuilds the extension.

The API is versioned: `DK_EXT_API` in CUDA and `jax_ffi.build_info()["ext_api"]` (currently 1). Guard your code with
`#if DK_EXT_API != 1` / `#error` so a layout change fails at build time. Its main parts:

- `dk_ext_seq_step(...)` (device, `DK_ROLLOUT_SEQ=1` builds): one control step of one world by its whole block,
  bitwise a step of `jax_ffi.rollout`. State lives only in global rows between calls, so your code may use shared
  memory and registers freely between steps.
- `dk_forward_split(...)` (host): one control step of all worlds as kernel launches, for any batch size.
- `dk_ext_rollout_work_bytes`, `dk_ext_rollout_parts`, `dk_ext_resident`: scratch memory and the one-wave limit.
- Python: `jax_ffi.ext_call(kind, out_structs, B)`, `jax_ffi.build_info()`, `jax_ffi.ext_symbol(name)`,
  `jax_ffi.resolve_iterations(it)`, `jax_ffi.check_shape(name, x, shape)`.

The full list is in the docstring of `nablaengine.rollout_ext`. `scripts/ext_hook_check.py` is a reference extension
(the per-step sum of qvel squared) and checks that its states are bitwise `jax_ffi.rollout`'s.

### XLA command buffers (experimental)

XLA can record a jitted function's GPU work into CUDA graphs, but only for FFI handlers that declare themselves
command-buffer compatible. A library built with `DK_FFI_CMDBUF=1` does. To record a whole `lax.scan` over `step`, or
its gradient, as one graph, also set

```bash
XLA_FLAGS="--xla_gpu_enable_command_buffer=+WHILE --xla_gpu_enable_dynamic_slice_fusion=false"
```

Results are bitwise those of the default build, and calls through `jax_ffi` need no change. Measured on a V100 (a
25-step scan, G1, 10 iterations): no gain, 0.605 / 0.712 / 0.788 ms per control step at 1 / 16 / 64 worlds by default
and 0.615 / 0.722 / 0.800 ms as one graph; the kernels take nearly all of the time at these batch sizes.

## Gradient options

| option | default | meaning |
|---|---|---|
| `clamp_kv` | 0 | dofs whose actuator force is clamped at its limit: 0 keeps the damping term -kv (as MuJoCo Warp's adjoint), 1 drops it (exact), 2 soft clamp of width `clamp_soft` |
| `normal` | 3 | contact normal of sphere / capsule self contacts: 3 frozen below 1e-3 m (finite gradients), 0 exact, 1 and 2 other approximations. Any nonzero value also freezes the segment parameters of near-parallel capsule-capsule contacts, where sin²θ < 1.2e-3 (`DK_ADJ_PARALLEL`, `DK_ADJ_PARALLEL_EPS`) |
| `clamp_soft` | None | width for `clamp_kv=2` (None: 0.2); must stay None for `clamp_kv` 0 and 1 |
| `grad_decay` | 1.0 | multiplies the returned qpos / qvel cotangents (1.0: no change) |

`clamp_kv=1, normal=0` is the exact derivative of the forward ("exact mode"). The defaults differ from it only on
dofs at their force limit and near-singular self contacts. Measured: on a robot whose actuators often saturate
(MuJoCo Playground's H1), median error against finite differences is 1-4% in the default mode and about 1e-6 in exact
mode.

The backward differentiates each substep's constraint solve by the implicit function theorem at the solver's last
iterate (its zones and acceleration); it does not differentiate through the iterations. A substep that stops at
`iterations` before the tolerance (`nonconv_records` in the diagnostics) is differentiated at a point that is not the
solution. Measured on MuJoCo Playground's LeapCubeReorient scene (box-box contacts, 5 substeps of 10 ms, 6976 states
with hand-cube contact, V100): 34% of the substeps stop at 5 iterations (the scene's setting), 0.6% at 10, none at 30.
Against float64 MuJoCo C linearized along the engine's trajectory (box-box through MuJoCo C's `mjc_Convex`, the
collision MuJoCo Warp uses), the VJP of one control step has a median / p90 relative error of 2.0e-6 / 1.3e-2 at 5
iterations and 5.3e-7 / 2.3e-5 at 10; over 16 control steps 8.8e-3 / 0.86 and 7.4e-5 / 7.8e-3.

### `scale_grad`

```python
state = jax_ffi.scale_grad(state, decay)
```

Identity on a pytree whose cotangent is multiplied by `decay` (a static float). On the whole carried state at the top
of a `lax.scan` body, every derivative that crosses n steps is scaled by exactly `decay ** n`. On only the physics
call's `qpos`, `qvel` it equals `step(..., grad_decay=decay)`.

### Remat

```python
body = jax.checkpoint(body, policy=jax_ffi.remat_policy())   # = save_only_these_names(*REMAT_NAMES, *extra)
```

The tape and outputs carry checkpoint names (`TAPE_NAME = "dk_tape"`, `OUT_NAME = "dk_out"`, `KIN_NAME = "dk_kin"`,
all in `REMAT_NAMES`). With `remat_policy()` a rematerialized rollout still runs one forward per control step; a plain
`jax.checkpoint(body)` reruns the forward for the tape. `remat_policy(*extra_names)` adds your own names.

## Contact-gradient surrogates (forest engine; experimental)

```python
jax_ffi.init(model=m, foot_pairs=[], contact_surrogate=True)
step_fn = jax_ffi.make_step(..., cone_mu=0.1, impulse_clip=0.02)   # also step / backward / EnginePhysics
```

Two backward-only surrogates for contact-rich scenes (an object pushed, lifted, struck). The forward, tape and
outputs are unchanged. `cone_mu=0`, `impulse_clip=None` (the defaults) give the exact adjoint bitwise.

| option | default | meaning |
|---|---|---|
| `cone_mu` | 0.0 | central-path relaxation of the pyramidal friction cone, barrier `mu` in (m/s^2)^2: inactive rows and stick/slip switches get smooth sensitivities; transition half-width about 2 sqrt(mu) m/s^2, useful range ~1e-3 to 1; mu -> 0 gives the exact gradient |
| `impulse_clip` | None | per contact and substep, where the impulse h\|F\| (N s) exceeds the value, that contact's explicit partials are scaled by `impulse_clip / I` |

They compose with per-world parameters (`init(params=..., contact_surrogate=True)`). Limits: pyramidal cones only
(elliptic raises `ValueError`), forest engine only; joint-limit, equality and tendon rows stay exact. A second `init`
with another `contact_surrogate` value raises `RuntimeError`.

## Kinematics outputs

```python
qpos_n, xpos, xquat, cvel, subtree_com = jax_ffi.kinematics(qpos, qvel, com)
*state, qpos_n, xpos, xquat, cvel, subtree_com = jax_ffi.step(..., kinematics=True)
```

MJX's `kinematics` + `com_pos` + `com_vel`, with VJP: `qpos_n` (B, nq) with normalized free-joint quaternions,
`xpos` (B, nbody, 3), `xquat` (B, nbody, 4) (world body included), `cvel` (B, nbody, 6) twists [angular; linear],
`subtree_com` (B, nbody, 3). `step(..., kinematics=True)` computes them for the output state inside the step;
`kinematics()` is for other states and gives the same bits on a step's output. `kinematics_forward` /
`kinematics_backward` are the versions without `custom_vjp`. On forest models the step library's kernels do not cover
(several trees, slides, free bodies other than body 1) these calls go through `dyn_query.kinematics` automatically.
`torch_ffi.kinematics` and `torch_ffi.step` / `forward` / `backward` with kinematics do the same; the library then has
to be loaded with `torch_ffi.init(model=...)`, not from a prebuilt artifact alone. A call that would run the library's
kinematics kernels on a model they do not cover raises `ValueError` naming `info["kinematics_error"]`.

## Contact forces

```python
info = jax_ffi.init(contact_forces="substeps", foot_wrench=True, contact_frame=True)   # any subset; either engine
q1, v1, w1, con = jax_ffi.step(qpos, qvel, warm, ctrl, friction, com, contacts=True)
c = jax_ffi.contact_table(con)       # dict of arrays; torch_ffi.contact_table gives the same keys
```

| `init` option | values | effect |
|---|---|---|
| `contact_forces` | `False`, `True` = `"last"`, `"substeps"` | contact table with forces (12 words per contact) for the last substep, or one per substep |
| `foot_wrench` | `None`, `True` (the G1's ankle-roll links), or 1-8 body names / ids | per substep and foot: summed contact force and moment; per step: largest total normal force |
| `contact_frame` | `False`, `True` | 3 more words per contact: the frame's first tangent `t1` |

The forces are MuJoCo's `mj_contactForce` at the end of each substep's solve, in world coordinates. The options change
no state, tape or gradient (bitwise). The forest engine's default build already holds the last substep's 12-word
table. `EnginePhysics(..., contacts=True)` makes `.step` return the output too.

Per-contact words: `pair` (contact pair id, -1 past the world's contacts), `dist` (signed distance; on a pair with a
margin (experimental, forest engine) dist - margin), `pos`, `normal` (from the pair's first geom to its second),
`force` (on the second geom), `force_normal`, `tangent1` (with `contact_frame`), `element` (terrain builds).
`contact_table(con, substeps=None)` decodes them into arrays `(B, maxcon, ...)` or `(B, substeps, maxcon, ...)` with
keys `valid`, `pair`, `dist`, `pos`, `normal`, `force`, `force_normal`; with `contact_frame` also `tangent1`,
`tangent2`, `force_t1`, `force_t2`; with `foot_wrench` also `foot_force`, `foot_moment` (B, substeps, nfoot, 3) and
`foot_fn_max`, `foot_fnet_max`, `foot_fup_max` (B, nfoot). `contact_forces.pair_geoms(m, foot_pairs, terrain)` maps
pair ids to geoms. The tangents follow MuJoCo's frame convention (plane-capsule contacts use the capsule axis; use
`contact_frame=True` to get it). The foot moment is about the foot body's origin.

Limits: forward only on the G1 engine; condim-4 torsional moments in `foot_moment` are not validated. Measured
against float64 MuJoCo C on G1 states: per-contact force median relative error 4.7e-6.

### Who touches what (`contact_ids`)

`contact_table` also returns, per contact (same leading shape as `pair`; -1 on invalid rows):

| key | meaning |
|---|---|
| `geom` | (..., 2) the pair's two geoms; `force` is the force on `geom[..., 1]` (-1: the terrain side of a terrain contact) |
| `body` | (..., 2) their bodies |
| `robot_geom` | the geom on the robot's side, -1 where neither is (an object on the floor) |
| `other_geom` | the other geom |
| `target` | what is touched, in one code space (below) |

The robot is every body except the world body and the bodies that carry object-pool geoms.

| `target` | meaning |
|---|---|
| -1 | a model geom that is neither terrain nor a pool slot (the floor, another robot geom); see `other_geom` |
| `0 <= t < nbox` | terrain box `t` |
| `nbox <= t < terrain.OBJ_E0` | heightfield element `t - nbox` |
| `terrain.OBJ_E0 + k` | object slot `k` (`TerrainConfig(objects=)`) |
| `contact_ids.POOL_E0 + k` | object-pool slot `k` ("Object pool" below) |

The codes come from a per-pair table that `init` builds (`info["contact_ids"]`); they cost nothing on the GPU.

`contact_ids.contact_matrix(table, rows, cols, ngeom)` sums the normal force per (row, column): `rows` is a list of
robot-geom id lists (one body part each), `cols` a list of `target` lists. It returns (B, len(rows), len(cols)); a
`"substeps"` table is averaged over the substeps. `contact_ids.pad_forces(table, pads, ngeom, rot=None)` sums the
contact force vector per pad (a list of geom ids): (B, npad, 3) in world coordinates, or in each pad's frame with
`rot` (B, npad, 3, 3). Both are differentiable in `contact_grad` builds.

```python
from nablaengine import contact_ids, terrain
c = jax_ffi.contact_table(con)                       # init(contact_forces="substeps")
parts = [[g for g in range(m.ngeom) if m.geom_bodyid[g] in ids] for ids in body_groups]
cols = [[terrain.OBJ_E0 + k] for k in range(nslot)] + [[contact_ids.POOL_E0 + k] for k in range(npool)]
F = contact_ids.contact_matrix(c, parts, cols, m.ngeom)   # (B, nparts, nslot + npool)
```

### Gradients of the contact output (`contact_grad`, forest engine)

```python
info = jax_ffi.init(contact_forces="substeps", foot_wrench=True, contact_frame=True, contact_grad=True)
def loss(qpos, qvel, ctrl):
    q1, v1, w1, con = jax_ffi.step(qpos, qvel, warm, ctrl, friction, com, contacts=True)
    c = jax_ffi.contact_table(con)
    return jnp.sum(c["foot_force"][..., 2] ** 2) + jnp.sum(c["force_normal"])
g = jax.grad(loss, (0, 1, 2))(qpos, qvel, ctrl)
# lower level: backward(tape, friction, com, g_qpos, g_qvel, g_contacts=g_con)
```

Makes the contact output of `step` differentiable (PyTorch: `torch_ffi.init(contact_grad=True)`). Differentiated:
`dist`, `pos`, `normal`, `force`, `force_normal`, `tangent1`, `foot_force`, `foot_moment` (and `foot_fnet_max` /
`foot_fup_max`, derived from `foot_force`). Not differentiated: `pair`, `element`, `foot_fn_max`. The derivative is
that of the active set at the state: the output jumps where the contact set or a row's zone changes. Without a contact
cotangent results are bitwise those of the build without it.

Limits: pyramidal cone, condim 1 and 3; not with `contact_surrogate` or BAM. Measured (G1, exact mode, float64
MuJoCo C central differences): gradient of last-substep forces, median relative error 1.1e-4 (qpos), 2.6e-5 (qvel),
1.3e-5 (ctrl).

## Diagnostics and capacities

The library keeps exact integer counters per GPU, added to by every call (also inside `jit` and `lax.scan`):
`fwd_calls`, `fwd_worlds`, `fwd_unsupported_worlds`, `fwd_iteration_limit_worlds`, `tape_records`, `refact_records`,
`nonconv_records`, `singular_records`, `bwd_calls`, `bwd_rows`, `nonfinite_rows`, `nonfinite_qpos_rows`,
`nonfinite_qvel_rows`, `nonfinite_ctrl_rows`, `nonfinite_cotangent_rows`, `replay_mismatch_worlds`,
`fwd_contact_overflow_worlds`, `fwd_row_overflow_worlds`, `fwd_nonfinite_worlds` (worlds whose output
`qpos'` or `qvel'` has a NaN / inf; the fused rollout counts every step's state).

| call | where | returns |
|---|---|---|
| `read_diagnostics(reset=True)` | outside jit (host sync) | `{name: int}` since the last reset |
| `diagnostics(*deps, reset=True)` | inside jit, after `deps` | (19, 2) uint32; `decode_diagnostics(arr)` -> `{name: int}` |
| `last_forward(nworld=None)` | outside jit | last forward's `worlds`, `contacts`, `contacts_max`, `rows_max` |
| `launch_info(device=0)` | outside jit | adjoint kernel launch per variant: shared memory, worlds per SM |

**Capacity.** By default a G1-class world holds 64 contacts and 192 constraint rows (a frictional contact takes 4
rows, a joint limit 1); a multi-tree forest model gets 4 rows per contact plus 64 (320 at 64 contacts).
`init(max_contacts=, max_rows=)` raises them: up to 64 contacts / 1023 rows for the G1 class, 255 / 1023 on the
forest engine. Rows usually run out first, so raise `max_rows` first. Worlds that fit the default capacity give
bitwise the same results with a larger one; measured cost on the RTX PRO 6000 (G1, `max_rows=1023`): 2% in the
forward.

A world beyond its capacity drops the extra contacts / rows, so its step is not the model's. It is flagged in
`forward()`'s `info[:, 3]` (`OVERFLOW_CONTACTS = 4`, `OVERFLOW_ROWS = 16`) and counted in
`fwd_contact_overflow_worlds` / `fwd_row_overflow_worlds`. `set_overflow_warnings(True)` (or `DK_OVERFLOW_WARN=1`)
makes the diagnostics readers warn when these are non-zero. Mask or reset flagged worlds.

**Newton convergence.** A Newton solve that runs out of `iterations` before the model's `opt.tolerance` holds is
flagged on the tape (`nonconv_records`). Contact-rich scenes need more iterations than a walking robot. The first step
function of each model, `iterations` and `substeps` runs a short probe once (25 steps of 64 perturbed worlds from the
model's first keyframe or `qpos0`; about 0.5 s, nothing per step) and issues a
`nablaengine.convergence.NonConvergenceWarning` if more than 5% of its world-steps did not converge. Turn it off with
`DK_WARN_NONCONV=0`; set the share with `DK_WARN_NONCONV_THRESHOLD`. To check the states of a run:

```python
s = jax_ffi.check_convergence(qpos, qvel, warm, ctrl, friction, com, iterations=5)   # torch_ffi likewise
# s["nonconv"]: share of world-steps not converged; s["exceeds"]: above the threshold
```

### Capacity diagnostics (`capacity_diag`, forest engine; experimental)

```python
info = jax_ffi.init(..., capacity_diag=True)              # forward()'s info becomes (B, 6)
contacts_found, rows_needed = jax_ffi.capacity_counts(info)   # (B,) int32 each; torch_ffi.capacity_counts likewise
```

Per world, the largest over the call's substeps of the contacts the collision found and the rows the assembly needed,
including those beyond the capacity. Use it to size `max_contacts` / `max_rows` for a new scene. State, tape and
gradients are bitwise unchanged; no measurable cost. Not counted: contacts lost when an internal candidate buffer
fills, and contacts removed by foot offsets.

## `EnginePhysics`

```python
phys = jax_ffi.EnginePhysics(mjm, nworld, foot_pairs, torso_id, *, iterations=None, substeps=4, clamp_kv=0,
                             normal=3, clamp_soft=None, grad_decay=1.0, kinematics=False, use_model=False,
                             params=None, max_contacts=None, max_rows=None, motor_limits=None,
                             contact_forces=False, actuator=None, cone_mu=0.0, impulse_clip=None,
                             foot_wrench=None, contact_frame=False, contacts=False)
qpos1, qvel1, warm1 = phys.step(qpos, qvel, warm, ctrl, friction, com)
phys.stats()          # nacon, naconmax, nefc_max, njmax of the last forward with this batch size
phys.diagnostics()    # read_diagnostics()
```

A batched physics object with MuJoCo Warp's capacity names (`nconmax`, `njmax`: 64 and 192 by default). By default
the constants come from the fixtures and `mjm` must be the same model; with `use_model=True` they come from `mjm`, on
either engine (`torso_id`: the COM-offset body's id, -1 for none). Other keyword options of a MuJoCo Warp based physics
object are accepted and ignored. `step`, `make_step` and `EnginePhysics` run 10 Newton iterations unless `iterations=` is passed, whatever the model's `opt.iterations` says (mjlab's G1 model file has 5; the G1's paper and benchmark configuration uses 10); `iterations="model"` runs the model's `opt.iterations` (MuJoCo / MuJoCo Warp semantics). When the model's value differs from the 10 used, a `SolverSettingWarning` says so once. `.solver` holds the effective settings; `init()`'s info records the model's `opt_iterations` and `tolerance`.

This is a change in 1.1.0: `EnginePhysics` used to take the model's `opt.iterations`. Code that set
`m.opt.iterations` to choose the iteration count must now pass `iterations=` (or `iterations="model"`, the previous
behaviour, bitwise).

## Per-world physics parameters

Domain randomization and system identification beyond `friction` and `com`. Choose the fields at build time with
`params` (`nablaengine.params.PhysicsParams`, or a tuple of names). Each field gets its own gradient.

| field | width | meaning |
|---|---|---|
| `foot_solref` | 2 | solref of the `foot_pairs` (standard or direct form, each entry read as in MuJoCo) |
| `foot_solimp` | 4 | solimp (dmin, dmax, width, midpoint) of the `foot_pairs` |
| `dof_damping` | nv | joint damping per dof |
| `dof_armature` | nv | armature per dof |
| `dof_frictionloss` | nv | forest only: joint dry friction per dof (experimental) |
| `frictionloss_solref` | 2 | forest only: solref of every frictionloss row, standard form (experimental) |
| `frictionloss_solimp` | 4 | forest only: solimp of every frictionloss row (experimental) |
| `torso_mass` | 1 | mass of `com_body` |
| `torso_inertia` | 3 | principal moments of `com_body` (axes stay the model's) |
| `foot_torsional` | 1 | torsional friction of condim-4 `foot_pairs` (pyramidal cone) |
| `object_size` | 3 | forest only: half-extents of one box geom |
| `gravity` | 3 | forest only: gravity vector (world frame, m/s^2) |
| `xfrc` | 9 per body | forest only: force, torque (world frame) and force point (body frame) on each `xfrc_bodies` body |
| `body_inertial` | 7 per body | forest only: mass, principal moments, COM offset of each `inertial_bodies` body |
| `sole_thickness` | 1 | forest only: added thickness of the sole geoms |
| `foot_offset` | 4 | forest only: support offset under each foot (experimental) |
| `actuator_kp` | nu | forest only: position gain of each actuator (`PhysicsParams(..., nu=m.nu)`) |
| `actuator_kv` | nu | forest only: velocity gain of each actuator (`PhysicsParams(..., nu=m.nu)`) |
| `material_solref` | 2 | forest only: solref of every contact of the `material_geoms` (below, "Contact material per world") |
| `material_solref_scale` | 1 | forest only: a factor on each of those contacts' own solref; not with `material_solref` |
| `material_solimp` | 4 | forest only: their solimp (dmin, dmax, width, midpoint) |
| `material_friction` | 3 | forest only: their friction (sliding, torsional, rolling; rolling is not read) |
| `object_pool` | 11 per slot | forest only: size, pose and on flag of each geom of an object pool (below, "Object pool") |

```python
phys = jax_ffi.EnginePhysics(mjm, nworld, foot_pairs, torso_id,
                             params=("foot_solref", "foot_solimp", "dof_damping", "dof_armature"))
rand = phys.pack_rand(foot_solref=sr, foot_solimp=si, dof_damping=d, dof_armature=a)  # G1: (B, 2 + 4 + 35 + 35)
qpos1, qvel1, warm1 = phys.step(qpos, qvel, warm, ctrl, friction, com, rand)
```

With the functional calls, pass `init(..., params=P)` and append `P.pack(m.nv, **values)` to the COM offset in `com`
(`info["com_layout"]` gives the columns). `P.defaults(m, foot_pairs, com_body)` returns the model's own values. The
gradients arrive as the cotangent of `rand` or of `com`'s parameter columns; `backward` returns `g_params` and
`g_friction` as fifth and sixth outputs. With every world at the model's values the results are bitwise those of the
build without `params`. On the forest engine the foot fields apply to whatever pairs `init(foot_pairs=)` names, and the
torso fields need an explicit `init(com_body=)` (any moving body). Measured (G1, float64 MuJoCo C central
differences): median relative error 1.7e-6 (`dof_damping`) to 1.8e-5 (`foot_solimp`).

Notes per field:

- **Mass and inertia fields** act as MuJoCo with `body_mass` / `body_inertia` changed without `mj_setConst`: the
  constraints' `invweight0` stays the model's unless `invweight0="per_world"` (below).
- **`object_size`**: see "Object size" below.
- **`gravity`, `xfrc`**: `PhysicsParams(("gravity", "xfrc"), xfrc_bodies=("torso_link", "box"))`. Gravity replaces
  `opt.gravity` (an accelerating support is equivalent to gravity g - a). Each `xfrc` body takes f and t in the world
  frame and the force point p in the body frame, applied each substep as `mj_applyFT`; `defaults` puts p at the COM.
  Exact gradients for all values. Measured VJP median relative error (an internal G1 + box scene): wrenches 4.2e-6,
  gravity 4.6e-5. `scripts/forest/xfrc_gravity_check.py` runs on `scripts/forest/models/g1box.xml`.
- **`body_inertial`**: `PhysicsParams(..., inertial_bodies=(...))`, per body mass, moments and COM offset added to
  `body_ipos`. A body cannot be both an inertial body and the torso fields' body.
- **`sole_thickness`**: `PhysicsParams(..., sole_geoms=(...), sole_normal=(0, 0, -1))` (default geoms: the moving geoms
  of `foot_pairs`). Moves each sole geom by t along its normal; negative values thin the sole. Not with terrain or the
  collision mid-phase.
- **`actuator_kp`, `actuator_kv`**: each position servo's kp and kv per world (PD-gain randomization, servo
  identification), as MuJoCo with `gainprm[0] = kp`, `biasprm[1] = -kp`, `biasprm[2] = -kv`: f = kp (u - q) - kv qdot,
  then the actuator's forcerange and the joint's actfrcrange. Under implicitfast kv is also in the matrix, as the
  model's kv. One value per actuator, so the build needs the count:

  ```python
  P = PhysicsParams(("actuator_kp", "actuator_kv"), nu=m.nu)
  info = jax_ffi.init(model=m, foot_pairs=fp, params=P)
  d = P.defaults(m, fp)                                   # the model's kp and kv
  kp = d["actuator_kp"] * rng.uniform(0.75, 1.5, (B, m.nu))
  com = np.concatenate([com_offset, P.pack(m.nv, actuator_kp=kp, actuator_kv=d["actuator_kv"])], 1)
  ```

  Every actuator must be a position servo on a hinge or slide (MJCF `<position>`, gear 1); other actuators, the BAM
  servo model, torque-speed limits, noslip and the elliptic cone raise `ValueError`. Gradients are exact with
  `clamp_kv=1`; a clamped actuator's kp gets no gradient. With every world at the model's values `actuator_kv` alone
  is bitwise the build without `params`; with `actuator_kp` some models differ by rounding (G1: qvel 1.2e-7 relative
  median after one substep). Measured against float64 MuJoCo C (`scripts/forest/actuator_gains_check.py`, most worlds
  with a saturated actuator), median relative error: forward 5.4e-7 (G1) and 4.2e-7 (a hand with 21 servos at their
  forcerange and a free cube); kp / kv gradients 1.8e-6 / 2.7e-6 (G1) and 5.8e-7 / 7.2e-7 (hand).
- **`invweight0="per_world"`** (on `PhysicsParams`, default `"model"`): recomputes each world's constraint inverse
  weights from its own mass matrix at `qpos0`, as `mj_setConst`, including its gradient. A parameter build then matches
  per-model builds of each world's values bitwise. Not with equality constraints, limited tendons, frictionloss,
  per-geom inverse weights or `contact_surrogate`.
- **Frictionloss fields** (experimental): the model decides which dofs have a frictionloss row; give each such dof a
  positive `dof_frictionloss` (and its `dof_solref` / `dof_solimp`). A world's 0 means no friction on that dof. `pack`
  refuses negative values and non-positive solref entries. Not with noslip or `invweight0="per_world"`. Measured
  `g_params` against MuJoCo C central differences: within 1.1e-5 (frictionloss) and 2.6e-4 (impedance) relative.

  ```python
  m.dof_frictionloss[6:18] = 1.0                       # the 12 leg dofs get rows
  P = PhysicsParams(("dof_frictionloss",))
  info = jax_ffi.init(model=m, foot_pairs=fp, params=P)
  F = np.tile(P.defaults(m, fp)["dof_frictionloss"], (B, 1)); F[:, 6:18] = rng.uniform(lo, hi, (B, 12))
  com = jnp.asarray(np.concatenate([com_offset, P.pack(m.nv, dof_frictionloss=F)], 1))
  ```

`PhysicsParams` also takes two switches that need no fields and add no `com` words, both forest engine only and off
by default: `diagexact=True` (MuJoCo's exact constraint diagonal, `docs/engines.md`, "Exact constraint diagonal") and
`mimic=True` (fixed-ratio joint equalities as exact couplings, `docs/equality.md`, "Fixed-ratio mimic joints").

The G1 engine raises `ValueError` for every forest-only field; route a G1-class model with `engines.prefer_forest(m)`.

### Object size

```python
P = PhysicsParams(("object_size", "torso_mass", "torso_inertia"), size_geom="box_collision",
                  object_size_max=(0.24, 0.23, 0.26))   # the largest half-extents of any world (required)
com = np.concatenate([com_offset, P.pack(m.nv, object_size=sizes, torso_mass=mass, torso_inertia=inertia)], 1)
```

The half-extents of one box geom per world. `size_geom` defaults to `com_body`'s single box collision geom;
`object_size_max` bounds every world (`pack` raises above it). The size changes only the geometry, as MuJoCo with
`geom_size` changed; set mass and inertia with the torso fields. Not with a terrain the object touches, and not with
the elliptic cone.

Gradient: the three `object_size` columns of `g_params` are the derivative with respect to the half-extents (mass and
inertia held) through the box's contacts with planes. Its other contacts (with spheres, capsules, boxes, meshes,
cylinders, ellipsoids) add nothing to them. Measured against float64 MuJoCo C central differences on a box resting,
sliding, on an edge and tumbling on a plane: median relative error 1.6e-6 to 4.1e-6, p90 at most 3.2e-5
(`scripts/forest/object_size_grad_check.py`).

### Object pool

One free body carries a fixed set of box, capsule and sphere geoms (the slots), and each world sets every slot's size,
local pose and whether it collides. One build then holds objects of different shapes, each made of up to k
primitives.

```python
P = PhysicsParams(("object_pool", "body_inertial"),
                  pool_geoms=("p0", "p1", "p2", "p3", "p4", "p5", "c0", "c1"),   # the slots, in this order
                  pool_size_max=[(0.4, 0.4, 0.4)] * 6 + [(0.06, 0.8, 0.0)] * 2,    # per slot the largest size
                  pool_reach=[0.9] * 8,                                       # per slot max |pos| + bounding radius
                  inertial_bodies=("obj",), invweight0="per_world_mass")
info = jax_ffi.init(model=m, foot_pairs=fp, com_body="obj", params=P)
slots = np.zeros((B, 8, 11), np.float32)   # per world and slot: size (3), pos (3), quat (4, w x y z), on (1)
com = np.concatenate([com_offset, P.pack(m.nv, object_pool=slots, body_inertial=inertial)], 1)
```

- `pool_geoms`: boxes, capsules or spheres on one free body (free joint, parent the world, no child bodies),
  consecutive in the model. Their contact pairs are the model's, so the contact capacity is that of the full pool.
- A slot's 11 words: the size (box: half-extents; capsule: radius, half-length, unused; sphere: radius, unused,
  unused), position and quaternion in the body frame, and the on flag (1 collides, 0 collides with nothing).
- `pool_size_max`, `pool_reach`: per slot the largest size and the largest |pos| + bounding radius of any world. They
  also give the slot's type. `pack` checks the slots that are on against them and normalizes the quaternions.
- Mass and inertia are the body's: set them per world with `body_inertial` (and `invweight0="per_world_mass"` for the
  contacts' inverse weights). `material_friction` on the pool geoms sets their friction per world.
- No gradient with respect to the slots (their `g_params` columns are zero); the other gradients use each world's
  geometry.
- Distance queries, ray sensors and terrain builds see each world's pool. In the contact readout a pool slot is
  `target = contact_ids.POOL_E0 + k`.
- Not with the collision mid-phase, contact margins on the pool's pairs, `contact_surrogate`, noslip, terrain
  materials, sand, moving or material object slots, the native heightfield mode, Metal, or the G1 engine. A pool
  geom cannot be `object_size`'s geom or a sole geom.
- Builds without the field are bitwise unchanged.

Checked against per-object models (each object a plain model of its primitives, 53 objects): forward, contact
tables and VJPs bitwise equal for 52, the last within float32 rounding. V100, 2048 worlds, one control step of a G1
scene with an object pool: 9.0 ms forward, 13.4 ms forward + backward.

### Contact material per world

```python
P = PhysicsParams(("material_solref", "material_solimp", "material_friction"), material_geoms=("cube",))
info = jax_ffi.init(model=m, foot_pairs=fp, params=P)
d = P.defaults(m, fp)                       # the first material pair's values
fr = d["material_friction"] * rng.uniform(0.5, 1.5, (B, 1))
com = np.concatenate([com_offset, P.pack(m.nv, material_solref=sr, material_solimp=si, material_friction=fr)], 1)
```

Every contact of a pair with a `material_geoms` geom on either side takes the world's values in place of its own
(not mixed with the other geom's). In MuJoCo terms, a world equals the model with the material geoms' `geom_solref`,
`geom_solimp` and `geom_friction` set to the values and a `geom_priority` above every geom they touch.

- `material_solref`: standard or direct form, as `foot_solref`. `material_solimp`: dmin, dmax, width, midpoint.
  `material_friction`: sliding, torsional, rolling (rolling is not read).
- `material_solref_scale` (s > 0, default 1) scales each material contact's own solref instead of replacing it, for
  contacts whose solrefs differ: direct form, both entries times s (stiffer for s > 1); standard form, the time
  constant times s (softer for s > 1). s = 1 is bitwise the build without it. Not together with `material_solref`.
- Pyramidal and elliptic cones, condim 1, 3 and 4. Exact gradients for every field, also through the contact output
  with `contact_grad=True`.
- Not with a pair that is also a foot pair, `foot_torsional`, terrain builds, noslip, `contact_surrogate`, BAM,
  Metal, or the G1 engine.

### Foot offsets, foot normal force and sand (forest engine; experimental)

```python
P = PhysicsParams(("foot_offset",))   # feet ("left_ankle_roll_link", "right_ankle_roll_link"),
                                      # foot_line=(-0.064, 0.142) (heel, toe; m), foot_axis=(1, 0, 0)
info = jax_ffi.init(model=m, foot_pairs=fp, params=P, foot_normal=True, contact_grad=True)
com = np.concatenate([com_offset, P.pack(m.nv, foot_offset=s)], 1)   # s (B, 4): heel, toe left; heel, toe right
q1, v1, w1, con = jax_ffi.step(qpos, qvel, warm, ctrl, friction, com, contacts=True)
fn = jax_ffi.contact_table(con)["foot_normal"]   # (B, 4) N: left heel, left toe, right heel, right toe
```

- `foot_offset` (>= 0, m): each foot contact uses distance d + s(x), with s linear from heel to toe along the foot.
  The support sinks by s; 0 is the model, bitwise. Gradients flow to the offsets and through the contact point.
- `foot_normal=True` (needs `foot_offset`): splits each foot's normal force into heel and toe; differentiable with
  `contact_grad=True`.
- Sand: `TerrainConfig(terrain_sand=True)` gives each terrain element a sand fraction, so the offset applies only on
  sand (`docs/terrain.md`).

Limits: sphere or capsule feet; not with noslip or `contact_surrogate`; G1 engine refuses. Measured (G1, exact mode,
float64 MuJoCo C central differences): offset gradient median relative error 3.0e-5.

## Actuator models (`actuator=`)

```python
info = jax_ffi.init(..., actuator="unitree_g1")      # also torch_ffi.init / EnginePhysics
info = jax_ffi.init(..., motor_limits="unitree_g1")  # permanent alias; passing both raises ValueError
```

The model defines the actuators (MuJoCo semantics). `actuator=` adds a model on top (`nablaengine.actuators`):

- `None` (default): the model's actuators unchanged.
- **Torque-speed limits**: a preset (`"unitree_g1"`, `"mjlab_g1_dc"`), a `motor.MotorLimits`, a `{joint regex:
  MotorCurve}` dict, or `actuators.Actuators((joint_regex, actuators.TorqueSpeed(curve)), ...)`. Each force is limited
  by |f| <= min(peak, max(0, c - k |qdot|)), with separate driving and braking curves; the model's force range still
  applies. Custom curves: `motor.MotorCurve.unitree(y1, y2, x1, x2)` or `motor.MotorCurve.dc(saturation_effort,
  velocity_limit, effort_limit)`. Both engines. Not with `DK_CLAMP_IMPLICIT=2`. Measured (G1, forward against MuJoCo
  Warp): qvel median relative error 1.4e-6.
- **BAM**: `"bam"` or `actuators.Bam(params="xl330/m6", kp_fw=200, vin_nom=7.4, vin_min=6.0,
  max_current="firmware")`, the Dynamixel XL330 servo model for single-tree robots. `step` / `forward` then take and
  return the state `act` (B, `info["act_words"]`), differentiable (`backward(..., act=, g_act=)`). See
  `docs/actuators.md`.

`info["actuator"]` names the option (`None` without one).

**Muscles and activation dynamics** (forest engine; experimental): a model with MuJoCo muscles or activation states
needs no option; `act` (MuJoCo's `d.act`, `info["act_words"]` = na) is then required in `forward` / `step` /
`make_step` and `backward(..., act=, g_act=)`. See `docs/equality.md`.

## Unsupported models and capability codes

`init`, `check_model`, `EnginePhysics` and `torch_ffi.build` run the capability checker of the model's engine
(`nablaengine.model.capability`) before building. A model outside the scope raises `UnsupportedModel` (a subclass of
`ValueError` and `AssertionError`) listing the failing codes and values; the engine never silently simulates other
physics. `check_model(mjm, foot_pairs, torso_id)` raises `ValueError` when a model differs from the loaded library's.
`DK_ALLOW_UNSUPPORTED` turns named codes into warnings for experiments (`docs/configuration.md`); such results are not
MuJoCo's.

At call time, buffers of the wrong rank or shape raise `InvalidArgument` (a `JaxRuntimeError`); `make_step` raises
`ValueError` for an unknown variant or a non-finite `grad_decay`.

## Other robots

Pass any supported model as `init(model=m, foot_pairs=[...], com_body=...)`, set `friction` to its foot friction
unless randomized, and set `substeps` to its control step.

The G1 class (either engine): a floating base with one hinge per body, 7 <= nv <= 64, at most 63 bodies and 8
children per body; one position servo per hinge, damping, armature, frictionloss, joint limits; explicit contact pairs
among planes, spheres, capsules, boxes, cylinders and convex meshes (with exact adjoints); Newton solver, pyramidal
cone, implicitfast. The forest engine also takes several trees, hinge and slide roots, motors and Euler; see
`docs/engines.md` for its scope, including these experimental features:

- models with 65-128 dofs or more than 64 bodies (experimental), and up to 128 hinge / slide ancestors per body;
- fluid forces (`docs/engines.md`);
- contact supports beyond 32 dofs (experimental);
- convex-pair margins (experimental);
- spatial tendons and muscles / activation dynamics (experimental; `docs/equality.md`).

Validated robots: Unitree G1, Go1, Go2, A1, H1; ANYmal C; Spot; Booster T1; ROBOTIS OP3; Berkeley Humanoid; Apptronik
Apollo; PNDbotics Adam Lite; Fourier N1. Measured qvel gradient median relative error against float64 MuJoCo C:
5.7e-7 to 1.0e-5. Exporting a robot and step times: `docs/robots.md`. Terrain: `docs/terrain.md`.

## Per-geom contact inverse weights

When jointless bodies are fused into their parents (`fusestatic`), their contacts take the parent's inverse weight and
become softer or stiffer than in the source model. A model can carry the source's values per geom:

```xml
<custom>
  <numeric name="nablaengine_geom_invweight" size="NGEOM" data="..."/>  <!-- per geom; -1: the body's -->
</custom>
```

Both engines then use each geom's value for every contact quantity, forward and adjoint.
`nablaengine.envs.convert.to_engine(xml, assets, invweight="geom")` writes the field where bodies were fused. MuJoCo
ignores it (the unfused model is its equivalent). Without the field results are unchanged.

## Dynamics queries (`dyn_query`, forest engine)

```python
from nablaengine import dyn_query
info = dyn_query.init(model=m, foot_pairs=[], com_body=None, params=None)
M, bias = dyn_query.dynamics(qpos, qvel, com=None)     # (B, nv, nv), (B, nv)
jacp, jacr = dyn_query.jacobian(qpos, bodies, points)  # (B, P, 3, nv) each; bodies (P,) / (B, P), points (P, 3) / (B, P, 3)
qpos_n, xpos, xquat, cvel, subtree_com = dyn_query.kinematics(qpos, qvel, com)
# PyTorch: dyn_query.torch_init(device, model=m, ...); torch_dynamics; torch_jacobian; torch_kinematics
```

| output | MuJoCo equivalent |
|---|---|
| `M` | `mj_fullM` of `qM` (armature included, zeros between trees) |
| `bias` | `qfrc_bias` (Coriolis, centrifugal, gravity; no passive or applied forces) |
| `jacp`, `jacr` | `mj_jac(point, body)` |
| `kinematics` | `jax_ffi.kinematics`'s outputs, for any forest model (several trees, slides, free bodies) |

`com` is the step's com row; `dof_armature`, `torso_mass`, `torso_inertia`, `body_inertial` and `gravity` change
`M` / `bias` (the mass fields also `subtree_com` and `cvel` of `kinematics`), other fields do not (`xfrc` is an
applied force: use `jacp' f + jacr' t`). For a terrain build with object slots pass
`init(com_layout=step_info["com_layout"])`. Gradients: `jacobian()` and `kinematics()` have analytic VJPs;
`dynamics()` is forward only. Separate library from the step's (no `jax_ffi.init` needed); one per process; no
per-world fixture placements. Measured against float64 MuJoCo: `M` <= 1.6e-7, `bias` <= 6.3e-7 (worst world,
relative).

## Distance queries (forest engine; experimental)

`nablaengine.dist_query` measures signed distances between chosen geom or body pairs, batched over worlds, with a
VJP with respect to `qpos`. Pairs add no constraint rows to the step.

```python
from nablaengine import dist_query

pairs = [("geom", "floor", "box_g"), ("body", "finger", "box"), (12, 17)]   # by geom name, body name or geom id
info = dist_query.init(model, pairs, max_distance=0.3)                     # also initialises jax_ffi
dist, points, normal, far = dist_query.query(qpos, com)                    # jax.custom_vjp
```

PyTorch: `dist_query.torch_init(model, pairs, max_distance=0.3, device=0)`, `dist_query.torch_query(qpos, com)`.

Outputs (`S` pairs): `dist (B, S)` (negative when overlapping, `max_distance` beyond it), `points (B, S, 2, 3)` (the
closest point on each geom, world frame), `normal (B, S, 3)` (geom 1 to geom 2), `far (B, S)`; `faces=True` adds the
box face ids, `elements=True` the terrain element. On a terrain build `dist_query.TERRAIN` names the terrain as the
second geom of a pair. Gradients flow from `dist` and `points` to `qpos`.

Limits: forest engine only; plane, sphere, capsule, box, convex mesh, cylinder, ellipsoid (not two planes); up to 128
pairs; not with an actuator model, and not with both a terrain and per-world parameters. Check:
`scripts/forest/dist_query_check.py`.

## PyTorch

```python
from nablaengine import torch_ffi
info = torch_ffi.init(device=None, model=m, foot_pairs=fp)   # same build options as jax_ffi.init, plus artifact=
q1, v1, w1 = torch_ffi.step(qpos, qvel, warm, ctrl, friction, com)   # torch.autograd through qpos, qvel, ctrl
```

Inputs are contiguous float32 CUDA tensors on one device; nothing is cast or copied implicitly (wrong dtypes, devices
or shapes raise `TypeError`). `step`, `forward`, `backward`, `kinematics`, `scale_grad`, `contact_table`,
`capacity_counts` and `read_diagnostics` mirror the JAX functions, and outputs and gradients are bitwise those of
`jax_ffi` on the same GPU. Calls run on torch's current stream without host synchronization after the first upload,
so they can be captured in a CUDA graph (call `init(device)` first), and are `torch.library` custom ops under
`torch.compile`. Build an artifact ahead of time with `python -m nablaengine.torch_ffi build [--arch sm_XY ...]`;
loading it needs only torch, NumPy and the NVIDIA driver (`DK_TORCH_ARTIFACT` selects one).
