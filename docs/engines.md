# Engines

NablaEngine generates CUDA code from the MuJoCo model. Two code generators share one interface:

- the **G1 engine** (also called the tree engine, `nablaengine.g1_engine`): one kinematic tree whose root (body 1) has a
  free joint and whose other bodies each have one hinge, driven by one position servo per hinge (legged robots);
- the **forest engine** (`nablaengine.forest_engine`): every supported model, including several trees under the world
  (an arm and free objects, a hand and a cube), hinge and slide roots (the DeepMind Control Suite tasks) and free trees
  with motors, Euler or joint springs (humanoid, ant).

`jax_ffi.init`, `torch_ffi.init` / `torch_ffi.build` and `jax_ffi.EnginePhysics` pick the engine from the model. The
functions, shapes and options are the same for both. `info["engine"]` (`"g1"` or `"forest"`) says which one a library
was built for.

## Which model goes where

The forest engine is the default for every model. A model goes to the G1 engine only when all of these hold:

1. body 1 has exactly one joint, and it is free;
2. every body descends from body 1 (one tree);
3. you asked for it: `engines.prefer_tree(m)`, or `DK_ENGINE=tree`.

```python
from nablaengine import engines

engines.name(m)            # "g1" or "forest", without building anything
engines.prefer_tree(m)     # route this G1-class model to the G1 engine (ValueError for other models)
engines.prefer_forest(m)   # route it to the forest engine (the last call for a model wins)
```

`DK_ENGINE`: `forest` or `auto` / unset (the default: forest), `tree` or `g1` (G1-class models to the G1 engine). A
per-model `prefer_*` call wins over the variable. A G1-class model on the forest engine by default or through
`DK_ENGINE` keeps the G1 engine's COM-offset body (`torso_link`); with `prefer_forest` it has none unless
`init(com_body=...)` names one.

The G1 engine is built around the structure of one free tree and is faster on it. It gets bug fixes only: new features
go to the forest engine.

So the mjlab G1 and the robots of [robots.md](robots.md) (Go1, Go2, A1, ANYmal C, Spot, H1, Apollo, ...) run on the
forest engine unless you ask for the G1 engine; everything else (DMC and Brax tasks, arms, hands, scenes with free
objects) always does.

## What is the same on both engines

- `step` / `forward` / `backward` / `make_step` (JAX), `step` / `forward` / `backward` (PyTorch), with qpos `(B, nq)`,
  qvel and warm `(B, nv)`, ctrl `(B, nu)`, friction `(B,)`, com `(B, info["com_words"])`.
- The adjoint options (`clamp_kv`, `normal`, `clamp_soft`, `grad_decay`), `tape_bytes`, diagnostics and overflow
  counters, `EnginePhysics`, the contact output (`contacts=True`, `contact_table`).
- Per-world physics parameters (`init(params=)`, [api.md](api.md)) and actuator models (`init(actuator=)`,
  [actuators.md](actuators.md)).
- Model validation: an unsupported model raises `nablaengine.model.capability.UnsupportedModel` (a `ValueError`) before
  anything is built, listing the failing checks by code (`capability.check` for the G1 engine, `capability.check_forest`
  for the forest engine). `DK_ALLOW_UNSUPPORTED` lets named codes through with a warning.

Read `info["com_layout"]` rather than assuming 3 com words: each engine appends its own per-world extras (fixtures,
terrain object slots, parameters) after the COM offset.

## What each engine supports

| | G1 engine | forest engine |
|---|---|---|
| Structure | one free tree, one hinge per body, at most 63 bodies, 7 <= nv <= 64 | any number of trees; free roots, hinges, slides; up to 128 bodies and 128 dofs (beyond 64: experimental); up to 128 hinge / slide ancestors per body |
| Actuators | one position servo per hinge, gear 1, no forcerange | motors, position and velocity servos (affine bias), at most one per dof; tendon actuators; muscles and activation dynamics (experimental) |
| ctrl | not clamped to ctrlrange | clamped to ctrlrange (zero gradient where clamped) |
| Integrator | implicitfast | implicitfast, Euler (with or without eulerdamp) |
| Passive forces | damping, armature, frictionloss (one solref / solimp for all dofs) | also joint springs, gravity compensation, tendon stiffness / damping / armature / frictionloss, per-dof frictionloss impedance, fluid forces |
| Joint limits | hinge limits, one solref / solimp | hinge and slide limits, each joint's own solref / solimp |
| Contact geoms | plane, sphere, capsule, box, cylinder, convex mesh | the same plus ellipsoids; every pair of these types |
| Contact margins | 0 only | MuJoCo's margin and gap (convex pairs: experimental) |
| Friction cone, condim | pyramidal, elliptic; condim 1, 3, 4 | pyramidal, elliptic; condim 1, 3, 4 |
| Equalities, tendons | none | joint, connect and tendon equalities; fixed tendons; spatial tendons (experimental). See [equality.md](equality.md) |
| Noslip | no | yes (below) |
| Solref | standard form | standard and direct forms (a mixed solref is refused, T13) |
| Contacts per world | default 32 or 64, at most 64 | default 32 / 64 / 255 (by pair count), at most 255 |
| Contact table | 8 words; 12 with `init(contact_forces=True)` | always 12 words (with the forces) |
| `com_body` default | `torso_link` | none |
| Kinematics outputs | yes | models with one free tree; on other models through `dyn_query` (`info["kinematics_error"]`) |
| BAM servo model | yes | yes, without deferred (mesh) pairs, at most 64 dofs |
| Per-world `foot_torsional` / `object_size`, `gravity`, `xfrc`, `actuator_kp` / `actuator_kv`, contact materials, object pool | `foot_torsional` only | all but `foot_torsional` |
| Exact constraint diagonal, fixed-ratio mimic joints | no | yes (below; [equality.md](equality.md)) |

Neither engine takes ball joints, more than 128 bodies or dofs, condim 6 (rolling friction), or height fields as contact
pair geoms. For condim 6, `envs.convert.to_engine(condim6_to=3)` converts the pairs to condim 3 explicitly (with a
warning). Height fields go through a terrain build ([terrain.md](terrain.md)), or
`envs.convert.to_engine(drop_types=(mjGEOM_HFIELD,))` drops their pairs where they are decoration. `to_engine` freezes
mocap bodies at their model pose.

`step`, `make_step` and `EnginePhysics` default to 4 substeps and 10 iterations, the G1's paper and benchmark
configuration, whatever the model's `opt.iterations` says (mjlab's G1 model file has 5; a `SolverSettingWarning` says
so once); `iterations="model"` runs the model's value. `opt.tolerance` stays the model's. For other models pass
`iterations=m.opt.iterations` and the model's own control step.

On the forest engine the Newton solve also ends after the first step that changes no constraint row's zone: that step
has reached the minimizer of the solver's piecewise-quadratic cost, so the next refinement step is skipped. This is
the default since 1.1.0 (`DK_NEWTON_ZONE_STOP=1`); results change at float32 rounding level, and
`DK_NEWTON_ZONE_STOP=0` restores the earlier results bitwise. Measured on a B300 (4096 worlds, 10 iterations; G1,
Microduck, H1, Go2): forward 9-13% faster, forward + backward 5-8.5% faster.

If the solve often runs out of iterations, the first step function warns once (`NonConvergenceWarning`,
[api.md](api.md), "Diagnostics and capacities").

## Speed of the two engines

The same single-tree robots on both engines (RTX PRO 6000, 4096 worlds, 4 substeps, 10 iterations; ms per control
step, forward / forward + backward). Both give the same physics up to float32 rounding (qvel max relative difference
4e-7 to 2.4e-5).

| robot | G1 engine | forest engine |
|---|---|---|
| G1 (mjlab) | 1.28 / 1.89 | 1.44 / 2.13 |
| Go1 | 0.65 / 0.92 | 0.78 / 1.06 |
| Go2 | 0.79 / 1.05 | 0.88 / 1.15 |
| H1 | 0.66 / 0.98 | 0.76 / 1.10 |
| Spot | 0.72 / 0.98 | 0.83 / 1.09 |
| T1 | 1.49 / 2.41 | 1.68 / 3.60 |

On V100 the forest engine is the faster of the two on robots with at most 32 dofs.

## Forest engine features

Nothing has to be switched on for these: the model's fields are what the engine simulates.

### Velocity servos

MuJoCo's `<velocity kv>`, with or without forcerange. Gradients at the forcerange follow `clamp_kv`
(`make_step(clamp_kv=)`): the default 0 keeps the kv term on a clamped actuator (a surrogate), 1 gives the exact
derivative of the clamped force. Use `clamp_kv=1` when the gradient must match the simulated step. Measured with
`clamp_kv=1`: gradients against float64 MuJoCo C, relative error at most 5.7e-5.

### Joint dry friction

`dof_frictionloss` rows with each dof's own `solreffriction` / `solimpfriction`, forward and gradients. Set it in the
model (`m.dof_frictionloss[i]`, `m.dof_solref[i]`, `m.dof_solimp[i]`, or the joint's MJCF attributes). The gradient is
exact for the stick / slip pattern the forward took; it jumps when a row changes between sticking and sliding. Not with
noslip or `invweight0="per_world"`. Measured on the G1 with leg frictionloss: qvel against MuJoCo Warp, median relative
error 1.6e-6.

### Per-world frictionloss (experimental)

`PhysicsParams` fields `dof_frictionloss` (nv), `frictionloss_solref` (2) and `frictionloss_solimp` (4), with gradients
([api.md](api.md), "Per-world physics parameters").

### Standalone free bodies

A free body without jointed children (a manipulated object) gets MuJoCo's implicit gyroscopic term under implicitfast,
forward and gradients. Per-world inertials on such a body are not used in this term. Not enabled on sm_90 by default
(`DK_FOREST_FREE_GYRO`).

### Contact margins

MuJoCo's pair margin and gap: a contact is a constraint while dist < margin. Supported on the analytic pairs (plane
against sphere, capsule, ellipsoid, cylinder or box; sphere-sphere, sphere-capsule, capsule-capsule, sphere-cylinder).
Refused (T10): margins with a terrain build, the mid-phase, noslip or `contact_surrogate`, and two pairs of the same
geoms with different margins.

### Convex-pair margins (experimental)

Margins on sphere-box, capsule-box, box-box, plane-mesh and the other convex pairs. A box-box margin on a G1-class model
is refused.

### Contact-gradient surrogates (experimental)

Backward-only relaxations for contact-rich scenes: `init(contact_surrogate=True)`, then `cone_mu` and `impulse_clip` on
`make_step` / `step` / `backward`. The defaults give the exact adjoint. Pyramidal cone only. See [api.md](api.md) and
"Contact gradients: limitations and smoothing options" below.

### Fluid forces

MuJoCo's fluid models, forward and gradients, under Euler and implicitfast. Set `opt.density`, `opt.viscosity` and
`opt.wind` in the model:

- **inertia-box model**: every body with mass gets a box from its inertia, with quadratic and viscous drag; the wind
  is subtracted from the velocity;
- **ellipsoid model**: geoms with `fluidshape="ellipsoid"` use MuJoCo's ellipsoid model (added mass, Magnus and
  Kutta lift, viscous, blunt and slender drag, angular drag).

Under implicitfast the drag's velocity derivative is added to the update's matrix, as MuJoCo does; Euler keeps the
drag explicit. When `envs.convert.to_engine` fuses jointless bodies, the converted model keeps the source model's
drag boxes and ellipsoids, so the engine applies the source's drag. `to_engine(fluid="drop")` removes the fluid
forces. A model without fluid forces builds the same code as before.

Limits: a body with box drag may have up to 128 dofs on its chain, a body with ellipsoid drag up to 32; beyond 64
dofs under implicitfast only on chains whose mass matrix is factored densely (a long serial chain). Not with noslip,
BAM, the latency mode (`DK_FOREST_LATENCY=1`) or the exact constraint diagonal.

Measured (one substep, 64 states per scene): inertia-box scenes against MuJoCo Warp, per-world velocity change dv
median relative error 0 to 8.7e-7; ellipsoid scenes against MuJoCo C, 3.0e-7 to 8.8e-7. Gradients against float64
MuJoCo C central differences: median relative error 4.1e-8 to 1.4e-6.

#### Per-axis linear drag

The inertia-box model's viscous term is isotropic. A slender body at low Reynolds number has a larger drag normal to
its axis than along it (resistive-force drag), which is what lets a travelling bending wave propel it. Custom
numerics give one linear coefficient per box axis:

```xml
<custom>
  <!-- body frame: force x, y, z (N s/m), torque x, y, z (N m s) -->
  <numeric name="nablaengine_fluid_linear" size="6" data="1 10 10 0.01 0.01 0.01"/>  <!-- every box -->
  <numeric name="nablaengine_fluid_linear_head" size="6" data="2 20 20 0.02 0.02 0.02"/>  <!-- body "head" -->
</custom>
```

- A box with coefficients gets f_i = -c_f,i v_i and t_i = -c_t,i w_i in its frame in place of the isotropic viscous
  term; the quadratic density term stays. A segment along its body's x axis takes `[c_t, c_n, c_n, c_r, c_r, c_r]`.
- The coefficients must be diagonal in the box frame (`ValueError` otherwise). Density and viscosity may be 0: then
  only boxes with coefficients have drag.
- Forest engine only, forward and gradients, on chains up to 128 dofs. MuJoCo ignores these numerics. Coefficients
  equal to the isotropic viscous term give bitwise the same steps and gradients as `opt.viscosity` alone.

Measured on a 24-capsule chain against a float64 reference of the same drag (one control step, 64 states): qvel
median relative error 3.3e-6 to 4.6e-6, VJP median 3.6e-5 to 4.2e-5.

## Large models (experimental)

The forest engine takes models with up to 128 dofs and 128 bodies (world included) with no switch. Models with 65 to 128
dofs or more than 64 bodies are experimental. What changes:

- beyond 64 dofs, M and the Newton Hessian are factored on their sparsity patterns or by a blocked dense factor
  (`DK_NV128_*`, [configuration.md](configuration.md));
- a model with many resting contacts may need `init(max_contacts=...)`; the constraint rows stop at 1023 (a warning says
  when they do not fit);
- not available beyond 64 bodies: kinematics outputs, `invweight0="per_world"`, noslip.

Measured: exact-mode gradients against float64 MuJoCo C, median relative error 1e-4 to 3e-4 on 65- and 113-dof scenes.

### Deep chains

A body may have up to 128 hinge / slide ancestors (40 before 1.1.0), for long serial chains (a snake, a worm, a rope
of links). Beyond 40 the mass matrix's rows walk the parents instead of reading an ancestor table; the arithmetic and
its order are the same. A planar serial chain of N segments (`envs.convert.to_engine` gives nv = N + 2) is admitted up
to N = 125 and checked up to N = 98. Models with at most 40 ancestors per body build the same code as before.

Measured (one control step from 64 MuJoCo C states, qvel median relative error against float64 MuJoCo C): 5.1e-6 at
42 dofs, 3.8e-6 to 5.2e-6 at 66, 6.0e-6 to 6.5e-6 at 100. Step time grows quickly with chain length (the mass matrix is
dense on a serial chain): V100 (shared, indicative), 4096 worlds, per-axis drag, 4 substeps, forward 5.1 ms at 26
dofs, 48 ms at 66, 248 ms at 100.

### Contact supports beyond 32 dofs (experimental)

A contact's support (the dofs on one of its two bodies' chains) may have up to 64 dofs (T11). Models with supports of at
most 32 build as before.

### `DK_FOREST_CHOL_BLK=1` (experimental)

For models with 44 <= nv <= 64, factor M and the Newton Hessian with the register-blocked dense factor used beyond 64
dofs. Faster on V100 from 44 dofs (forward 0.85x at 48 dofs, 0.21x at 64); results equal to float rounding.

### `DK_FOREST_LATENCY=1` (experimental)

Two warps per world for small batches (a few worlds: search, evaluation of one robot). Faster at 1 to 64 worlds, slower
from a few hundred. Not for models with mesh pairs. Results are bitwise those of the default build.

### Capacity diagnostics (experimental)

`init(..., capacity_diag=True)`, then `contacts_found, rows_needed = jax_ffi.capacity_counts(info)` gives per world the
contacts and constraint rows a scene needs, to size `max_contacts` / `max_rows`. Results are bitwise those of a build
without it.

## Noslip

A model with `opt.noslip_iterations > 0` gets MuJoCo's noslip post-pass on the forest engine, forward and gradients. The
model options are the API (`noslip_iterations`, `noslip_tolerance`). `init(noslip_pairs=...)` restricts the pass to
chosen pairs (pair indices or names, (body, body) or (geom, geom) name pairs, or `"objects"`: the pairs between a free,
unactuated object and another non-world body).

Limits: pyramidal cone; no equality constraints, tendons, terrain, motor limits, BAM, margins or contact-gradient
surrogates; at most 31 bodies and 64 dofs. The backward costs about twice the plain one. Measured on a standing G1: qvel
against float64 MuJoCo C, median relative error 1.1e-5.

## Terrain on the forest engine

Terrain builds (`init(terrain=)`, `set_terrain`, `raycast`, object slots, `nablaengine.sensors`) run on both engines. On
the forest engine (route a G1-class model with `engines.prefer_forest(m)` or `DK_ENGINE=forest`) they also take models
with several trees, such as a robot and a free object ([terrain.md](terrain.md), "Multi-tree models"), box robot
geoms, fixtures, the mid-phase and the model's own sphere-box / capsule-box pairs. Moving object slots, slot and
terrain materials and sand are forest-only ([terrain.md](terrain.md), [sensors.md](sensors.md)).
Measured against the G1 engine on the same inputs: the same contact sets, qvel median relative difference 1.5e-7.

## Exact constraint diagonal

MuJoCo regularizes each constraint row with R = (1 - imp) / imp * diagA. By default diagA is an approximation from the
`invweight0` constants computed at `qpos0`. With MuJoCo's flag `mjENBL_DIAGEXACT`, diagA is the exact diagonal of
J M^-1 J' at the current state (M with armature). The forest engine does the same, forward and adjoint, when the model
has the flag or the build asks for it:

```xml
<option><flag diagexact="enable"/></option>
```

```python
info = jax_ffi.init(model=m, foot_pairs=fp, params=PhysicsParams(diagexact=True))   # also torch_ffi.init
```

- Default: off. With the flag the results differ from the default build; without it the generated code is
  unchanged.
- Rows: joint limits and dof frictionloss rows, contacts (pyramidal and elliptic cones, condim 1, 3, 4), joint and
  tendon equality rows, tendon limit and frictionloss rows (fixed tendons), as MuJoCo 3.17.
- Gradients are exact, including the diagonal's dependence on the state and on the mass parameters the build
  differentiates (`dof_armature`, `torso_mass`, `torso_inertia`, `body_inertial`).
- Not with: the G1 engine, Metal, condim 6, connect equalities, spatial tendons, contact margins, more than 31 bodies
  or 64 dofs, noslip, fluid forces, fixtures, deferred (mesh) pairs, per-geom inverse weights,
  `invweight0="per_world"` / `"per_world_mass"`, terrain, BAM, `contact_surrogate`, `contact_grad`, the latency mode,
  the fused forward, `DK_CONTACT_REFRESH` > 1 and `DK_CLAMP_IMPLICIT=2`.

Checked against MuJoCo C with the flag (MuJoCo Warp has no such mode) on box, arm (with equality and tendon rows) and
G1 scenes: the rows' D median relative error 7e-8 to 2e-6.

## Contact gradients: limitations and smoothing options

The gradient of a step is the exact derivative of that step at its state, with the contact set and each row's zone
held fixed. It does not see contacts that have not happened yet, and it jumps where the contact set changes:

- **Onset.** MuJoCo's soft contacts start with a finite force (solimp `dmin`, 0.9 by default, plus damping on the
  approach velocity). When the first contact moves from one substep to the next, the trajectory jumps, and that jump
  is in no per-state derivative. Averaged over states, per-state gradients can then differ from the slope of the
  averaged objective, even in sign, where onsets dominate (an uncontrolled drop, a fast impact).
- **Before contact.** A geom that is about to touch gets no gradient towards the contact.

A linearized correction of the onset jump fixes the gradient in single cases (for example a knee striking the
ground), but it did not make policy learning more efficient in our tests. It is not part of the engine.

What the engine offers instead:

| option | effect | where |
|---|---|---|
| solimp `dmin`, `width` (per pair, or per world with `foot_solimp` / `material_solimp`) | a small `dmin` makes the onset force start near zero and grow over `width`; per-state gradients and the averaged objective then agree, at the cost of changed contact physics | model, [api.md](api.md) "Per-world physics parameters" |
| contact margin (`margin`, `gap`) | a contact becomes a constraint while dist < margin, so rows exist before touching; with a small `dmin` they start with little force | model, "Contact margins" above |
| `contact_surrogate` (`cone_mu`, `impulse_clip`) | backward-only relaxations: smooth sensitivities for inactive rows and stick / slip switches, and a bound on large impulses; the forward is unchanged | [api.md](api.md), "Contact-gradient surrogates" |
| distance queries (`dist_query`) | signed distances and closest points of chosen geom pairs, with a VJP, also before contact, for a distance term in your objective | [api.md](api.md), "Distance queries" |

Changing `dmin`, `width` or a margin changes the simulated physics, the surrogates change only the gradient, and a
distance term changes only your objective.

## Collision mid-phase (experimental)

`DK_MIDPHASE` adds a mid-phase in front of the per-pair broad phase: bounding spheres per body (and per body group), so
that only pairs between nearby bodies are tested. It helps scenes with many pairs per body pair (object clutter, objects
made of many convex pieces), not typical robots.

| `DK_MIDPHASE` | effect |
|---|---|
| `auto` / unset | only models that name explicit groups (a text element `nablaengine_midphase` holding a JSON list of lists of body names) |
| `1` | body-level spheres for every forest model with contact pairs |
| `2` | body and group levels |
| `0` | never |

The contact set is unchanged; mid-phase builds sort contacts by (pair, slot), so results can differ from the default
build by float32 rounding. Refused with contact margins.

## Environment variables

`DK_DEFER_BOX` and `DK_MIDPHASE` act on the forest engine only. `DK_MAXCON` overrides the default contact capacity on
both (the defaults differ). `DK_FIXTURES` sets the G1 engine's default model; the forest engine always needs
`init(model=...)`. All variables: [configuration.md](configuration.md).

## Checks

- `scripts/verify.sh --engine forest`, `engine_step_check.py --engine forest`, `gradient_check.py --engine forest`: the
  forward and gradient checks on either engine.
- `scripts/identity_gate.py`: the G1 engine's default builds are unchanged.
- `scripts/velocity_servo_check.py`: velocity servos against float64 MuJoCo C.
- `scripts/forest/`: the forest engine's feature checks (frictionloss, solref forms, margins, free bodies, large models,
  contact supports, contact capacity above 128, the deferred-pair queue, fixed-ratio mimic joints, the `object_size`
  gradient, contact refresh).
- `scripts/compat_check.py`, `scripts/compat_pairs.py`: the feature compatibility table and its pairwise check
  ([compatibility.md](compatibility.md)).
- `scripts/collision/`: cylinder and ellipsoid pairs, the mid-phase.
- `scripts/forest_terrain_check.py`: terrain builds on the forest engine against the G1 engine.
