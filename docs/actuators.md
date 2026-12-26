# Actuator models

The model's MJCF actuators define the actuator force (MuJoCo's semantics). `init(actuator=...)` adds an actuator model
on top of it (`nablaengine.actuators`):

- `None` (default): the model's actuators as MuJoCo defines them;
- torque-speed limits: a preset (`"unitree_g1"`, `"mjlab_g1_dc"`), a `motor.MotorLimits`, or
  `actuators.Actuators((joint_regex, actuators.TorqueSpeed(curve)), ...)`. Details in [api.md](api.md), "Actuator
  models"; `motor_limits=` is a permanent alias of `actuator=`;
- `"bam"` or `actuators.Bam(...)`: the BAM servo model, below.

`info["actuator"]` is the option's key. Torque-speed limits and BAM cannot be combined in one build.

## The BAM servo model

**BAM** is Rhoban's *Better Actuator Models* (model M6) for the Dynamixel **XL330** servo: the firmware's proportional
position controller, a DC motor with back-EMF, the firmware current limit and a load-dependent friction model. It is
stateful: the motor and external torques of the previous solve and the supply voltage are a per-world actuator state
that goes in and out of every step, differentiably.

```python
from nablaengine import jax_ffi
from nablaengine.actuators import Bam, bam

info = jax_ffi.init(model=m, foot_pairs=fp, com_body="trunk_base", actuator="bam")   # or actuator=Bam(...)
act = bam.initial_state(info["nv"], B, vin0=7.4, drop=0.1)                            # (B, info["act_words"]) float32
qpos, qvel, warm, act = jax_ffi.step(qpos, qvel, warm, ctrl, friction, com, act=act)  # act' is the next step's act
```

`jax.grad` through a rollout of `step` calls (or a `jax.lax.scan` of `make_step`) carries the state's cotangent from
each step to the one before it.

Per physics substep and servo dof (the form of mjlab's `bam.mjlab.BamActuator`):

| | |
|---|---|
| supply | `vin = max(vin0 - drop · Σ_i |τ_i|, vin_min)`, `sc = vin / vin_nom` |
| servo | `act = sc · kp · (u - q)` |
| current limit | `act = clamp(act, KD·v - kt·I_max, KD·v + kt·I_max)` |
| PWM limit | `act = clamp(act, -sc·frclim, sc·frclim)` (applied last) |
| friction | the friction row's bound: Coulomb, Stribeck, load-dependent and quadratic terms |
| motor torque | `τ' = act - KD·v` (`KD = kt² / R`, the back-EMF, part of `dof_damping`) |

**State.** A world's row holds `act_words = 2·nv + 2` floats (`info["act_layout"]`): `τ (nv)`, `e (nv)`, `vin0`,
`drop`. Only the servo dofs are used. `vin0` (V) and `drop` (V per N·m of summed |τ|) pass through unchanged, so a
world's supply can be randomized by setting them in the row (mjlab's ranges: `vin0` 6.5 to 8.2 V, `drop` 0 to 0.2).
They get gradients through `g_act`.

**Options.** `Bam(params="xl330/m6", kp_fw=200, vin_nom=7.4, vin_min=6.0, max_current="firmware", joints="model")`:

- `params`: a bundled parameter set, `"xl330/m6"` or `"xl330m288t-MG/m6"` (the metal-gear XL330-M288-T; both from
  Rhoban/bam, Apache-2.0), or a path to another XL330-family M6 json in BAM's format;
- `joints`: per-joint servos (below);
- `kp_fw`: the firmware's proportional gain;
- `vin_nom`, `vin_min`: the nominal voltage and the supply's floor (V);
- `max_current`: `"firmware"` (the servo's own limit: 1.75 A motor current for the XL330, 1.0 A supply current for
  the XL330-M288-T), a current in A, or `None` (off).

`actuator="bam"`, `{"kind": "bam", ...}` and `Actuators((r".*", Bam(...)),)` are equivalent. The M6 parameters (kt,
R, friction constants) are compile-time constants and get no gradient.

**Model preparation.** `init(actuator="bam")` prepares a copy of the model (`bam.prepare(m, bam)`, then
`bam.check_model`): position servos without kv, gear 1 and no forcerange; `jnt_actfrcrange = ±frclim`; the servo's
damping, armature and a friction row per servo dof with BAM's stiff impedance. The model needs a free root and one
actuator per hinge, in dof order. Unactuated free bodies may follow the robot (a ball, a box): they get no servo and
their words in `act` stay zero; such a model has several trees and runs on the forest engine. Pass the prepared model
to MuJoCo when you compare against it.

## Per-joint servos

A robot may carry different servos on different joints, all on one battery. `Bam(joints=...)` assigns a servo per
joint:

```python
from nablaengine.actuators import Bam
mg = r"(left|right)_hip_pitch|(left|right)_knee|neck_pitch"
b = Bam(joints=((mg, "xl330m288t-MG/m6", "firmware"),   # (joint regex, params, max_current)
                (r".*", "xl330/m6", None)))
b = Bam(params="xl330/m6", max_current=None, joints={mg: "xl330m288t-MG/m6"})   # the same; a bare params: "firmware"
info = jax_ffi.init(model=m, foot_pairs=fp, com_body="trunk_base", actuator=b)
```

- Each actuated joint takes the first entry whose regular expression matches its full name; the others take
  `Bam.params` / `Bam.max_current`. `kp_fw`, `vin_nom` and `vin_min` are shared.
- The supply is shared: `vin0`, `drop` and the sag from the sum of |τ| over all servo joints.
- Every servo value is per joint: kp, the force limit, back-EMF, damping, armature, the friction terms and the current
  limit.
- The default `joints="model"` takes the model's own assignment if it has one: the MJCF custom text element
  `bam_joints`, a JSON list of `[regex, params, max_current]`. `joints=()` or `None` ignores it.
- `bam.bind(b, m)` resolves the assignment on a model's joints; `info["bam"]["joints"]` lists each servo's values.
- When every joint gets the same servo, the build is the uniform one (the same generated code).

## Per-world parameters

On the forest engine a BAM build takes `params=` with `torso_mass`, `torso_inertia`, `dof_armature`, `bam_friction`
(a factor on BAM's friction budget per dof, 1 = the model), `sole_thickness`, `object_size` and `object_pool`
([api.md](api.md), "Per-world physics parameters"). Take the defaults from the prepared model (`bam.prepare(m, Bam())`):
it sets each servo's armature.

```python
P = PhysicsParams(("torso_mass", "torso_inertia", "dof_armature", "bam_friction"))
info = jax_ffi.init(model=m, foot_pairs=fp, com_body="trunk_base", actuator="bam", params=P)
d = P.defaults(bam.prepare(m, Bam()), fp, "trunk_base")
```

BAM owns the servo dofs' friction rows and damping, so `dof_frictionloss`, `frictionloss_solref`,
`frictionloss_solimp`, `dof_damping` and `actuator_kp` / `actuator_kv` are refused; use `bam_friction`. Gradients
are exact. With every world at the model's values the results are bitwise those of the build without `params`.

## Interfaces

- **JAX.** `forward(..., act=)` returns `(qpos', qvel', warm', act', info[, contacts][, tape])`; `step(..., act=)` and
  `make_step(...)(qpos, qvel, warm, ctrl, friction, com, act)` return `(qpos', qvel', warm', act'[, contacts])`;
  `backward(tape, friction, com, g_qpos, g_qvel, act=, g_act=)` returns `(g_qpos, g_qvel, g_ctrl, g_act, info)`.
  `grad_decay` scales the state's cotangents (qpos, qvel, act). `clamp_kv` 0 and 1 give the same gradients.
- **PyTorch.** `torch_ffi.forward`, `step` and `backward` take the same `act=` / `g_act=` and return the same tuples;
  `step` is a `torch.autograd.Function` when an input requires grad. Results are bitwise those of JAX.
- **`EnginePhysics(..., actuator="bam")`**: `.step(qpos, qvel, warm, ctrl, friction, com, act)` and
  `.initial_act(B, vin0, drop)`. For a robot whose COM body is not `torso_link`, call
  `jax_ffi.init(model=, foot_pairs=, com_body=, actuator="bam")` first, then `EnginePhysics(nworld=B)`.

- **Terrain builds (forest engine)**: `init(terrain=..., actuator="bam")`, also with terrain materials and object
  slots.
- **Contact output**: the contact table, per-substep forces, `foot_wrench` and `contact_frame` (forest engine).

In a BAM build `act` is required; elsewhere it is refused.

## Limits

- A free-root robot with one position servo per hinge, on either engine; unactuated free bodies after it on the
  forest engine. On the forest engine: no deferred pairs (meshes, `DK_DEFER_BOX`) and at most 64 dofs.
- Only on the forest engine: per-world parameters, terrain builds, the contact output.
- Not with BAM (`ValueError` at `init`): kinematics outputs, the per-world fields listed above as refused, moving or
  material object slots, per-world contact materials, `contact_grad`, `contact_surrogate`, forward-only rollouts,
  fluid forces, `DK_CLAMP_IMPLICIT=2`, the elliptic cone, condim-4 pairs, joint stiffness, `clamp_kv=2`, noslip.
  The full list: [compatibility.md](compatibility.md).
- XL330-family servos only (XL330, XL330-M288-T); no gradients for the M6 parameters.

Measured (a G1-sized tree with 29 XL330 servos, free flight, 50 solver iterations): qvel against the float64 reference
on MuJoCo C, median relative error 9.5e-7.

## Checks

- `scripts/bam_check.py`: the forward against `bam.Reference` (the same servo model on MuJoCo C in float64);
  `--backend torch`, `--max-current none`; `--model microduck`: Pollen Robotics' Microduck, the robot with these
  servos, standing on the floor (`fixtures/robots/microduck`, `fixtures/robots/README.md`).
- `scripts/bam_grad_check.py`: the adjoint against float64 central differences of the reference, including
  backpropagation through several control steps; same options.
- `scripts/motor_check.py`: torque-speed limits.
