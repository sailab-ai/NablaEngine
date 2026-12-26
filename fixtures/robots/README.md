# Robot fixtures (`fixtures/robots`)

The robots of `docs/robots.md`, as engine models with reference data, so that `scripts/robots/regress.py` (and
`scripts/verify.sh`) checks them without the robots' sources or MuJoCo Warp installed.

Per robot `<r>/`:

| File | Content |
|---|---|
| `<r>_flat.xml`, `<r>_flat.json` | The engine model written by `scripts/robots/export_robot.py` (visual meshes dropped, explicit contact pairs, actuator force limits on the joints) and its metadata (foot pairs, COM body, initial state, substeps; `source` names the scene it was exported from). |
| `ref.npz` | 512 states of the robot's `robot_check.py corpus` (rollouts of random PD targets in MuJoCo Warp) and native MuJoCo Warp 3.17.0's control step from each (`robot_check.py ref`, 10 iterations): the inputs, `out_qpos` / `out_qvel`, the contact counts; drawn at random (seed 0) from the 4096-state reference of `docs/results/robots_check_v100.json` (`source_rows`: their rows there; `scripts/robots/make_fixtures.py`). |
| `<r>_flat_reference.xml` | Only for a model with per-geom contact inverse weights (`n1_full`): the same export without `--fusestatic`, MuJoCo's equivalent of the model (`reference_model` in the JSON). `ref.npz`'s outputs are MuJoCo Warp's on this model (for `n1_full` recomputed on 2026-11-12 from the same 512 inputs), and `grad64`'s MuJoCo C runs it. |
| `LICENSE` | The licence of the robot's description, copied verbatim from its MuJoCo Menagerie directory. |
| `meshes/` | Collision meshes (N1's feet), the files of the robot's MuJoCo Menagerie directory. |

`results.json`: `robot_check.py check` and `grad64` (64 states) on exactly these inputs through the JAX interface,
V100 (sm_70); `regress.py` gates on it (its docstring). The PyTorch interface gives bitwise the same numbers.

| Robot | Exported from | Description licence |
|---|---|---|
| Unitree Go1 (`go1`) | mjlab's `unitree_go1_flat_env_cfg` | BSD 3-Clause, Unitree Robotics (Menagerie `unitree_go1`) |
| Unitree Go2 (`go2`) | MuJoCo Menagerie `unitree_go2/scene.xml` | BSD 3-Clause, Unitree Robotics |
| Unitree A1 (`a1`) | MuJoCo Menagerie `unitree_a1/scene.xml` | BSD 3-Clause, Unitree Robotics |
| ANYbotics ANYmal C (`anymal_c`) | MuJoCo Menagerie `anybotics_anymal_c/scene.xml` | BSD 3-Clause, ANYbotics AG |
| Boston Dynamics Spot (`spot`) | MuJoCo Playground `spot/xmls/scene_mjx_feetonly_flat_terrain.xml` | BSD 3-Clause, Clearpath Robotics (Menagerie `boston_dynamics_spot`) |
| Unitree H1 (`h1`) | MuJoCo Playground `h1/xmls/scene_mjx_feetonly.xml` | BSD 3-Clause, Unitree Robotics (Menagerie `unitree_h1`) |
| Booster T1 (`t1`) | MuJoCo Playground `t1/xmls/scene_mjx_feetonly_flat_terrain.xml` | Apache 2.0 (Menagerie `booster_t1`) |
| ROBOTIS OP3 (`op3`) | MuJoCo Playground `op3/xmls/scene_mjx_feetonly.xml` | Apache 2.0 (Menagerie `robotis_op3`) |
| Berkeley Humanoid (`berkeley_humanoid`) | MuJoCo Playground `berkeley_humanoid/xmls/scene_mjx_feetonly_flat_terrain.xml` | BSD 3-Clause, Hybrid Robotics (Menagerie `berkeley_humanoid`) |
| Apptronik Apollo (`apollo`) | MuJoCo Playground `apollo/xmls/scene_mjx_feetonly_flat_terrain.xml` (`--fusestatic`) | Apache 2.0 (Menagerie `apptronik_apollo`) |
| PNDbotics Adam Lite (`adam_lite`) | MuJoCo Menagerie `pndbotics_adam_lite/scene.xml` | MIT, pndrobotics (Menagerie `pndbotics_adam_lite`) |
| PNDbotics Adam Lite, full collision (`adam_lite_full`) | the same scene, every collision geom's pairs (cylinder-cylinder, box-cylinder, sphere-cylinder, sphere-box, box-box) | MIT, pndrobotics |
| Fourier N1 (`n1`) | MuJoCo Menagerie `fourier_n1/scene.xml` (`--fusestatic`; mesh feet: `meshes/`, the two collision meshes as in Menagerie) | Apache 2.0 (Menagerie `fourier_n1`) |
| Fourier N1, full collision (`n1_full`) | the same scene, every collision geom's pairs (mesh-mesh, cylinder-mesh, sphere-mesh, cylinder-cylinder, ...) | Apache 2.0 (Menagerie `fourier_n1`) |
| ANYbotics ANYmal B (`anymal_b`) | MuJoCo Menagerie `anybotics_anymal_b/scene.xml` | BSD 3-Clause, ANYbotics AG |
| Google Barkour v0 (`barkour_v0`) | MuJoCo Menagerie `google_barkour_v0/scene_mjx.xml` | Apache 2.0, DeepMind Technologies (Menagerie `google_barkour_v0`) |
| Google Barkour vB (`barkour_vb`) | MuJoCo Menagerie `google_barkour_vb/scene_mjx.xml` with MuJoCo Playground's Barkour joystick changes (`--fusestatic`) | Apache 2.0, DeepMind Technologies (Menagerie `google_barkour_vb`) |
| Boston Dynamics Spot with arm (`spot_arm`) | MuJoCo Menagerie `boston_dynamics_spot/scene_arm.xml` (`--fusestatic`) | BSD 3-Clause, Clearpath Robotics (Menagerie `boston_dynamics_spot`) |
| Unitree G1 with hands (`g1_with_hands`) | MuJoCo Menagerie `unitree_g1/scene_with_hands.xml` (45 bodies, nv 49) | BSD 3-Clause, Unitree Robotics (Menagerie `unitree_g1`) |
| Pollen Robotics Microduck (`microduck`) | pollen-robotics/microduck_rl @ bae39f5 (14 servos) and @ 29fe1f1a (15 servos with the mouth, files `*_m15`), `robot/microduck/scene_walk.xml` with the Velocity task's options, the sole meshes replaced by 4 spheres per foot (below) | MJCF: Apache 2.0, Pollen Robotics. Meshes: CC BY-NC-SA 4.0, not distributed |

mjlab and MuJoCo Playground, whose scene files and settings the exports follow, are Apache 2.0
([mjlab](https://github.com/mujocolab/mjlab), [MuJoCo Playground](https://github.com/google-deepmind/mujoco_playground));
the robot descriptions come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie).

### Actuator gains of the later fixtures

The last five robots (added 2026-11-12, MuJoCo Menagerie commit f3b6013) keep the actuator gains of the stack that
trains them, or, where no MuJoCo Playground or mjlab environment trains the variant, Menagerie's own position
actuators as shipped; no gain is chosen here. All are feet-only exports (`--feet-only`, explicit foot-floor pairs).

| Robot | Gains from | kp | kv | Force limit | Armature | Joint damping / frictionloss | Timestep, substeps | Export options |
|---|---|---|---|---|---|---|---|---|
| `anymal_b` | Menagerie `anymal_b.xml` (class `affine`) | 100 | 0 | 40 | 0 | 1 / 0.1 | 2 ms, 10 | `--foot-class foot --feet-only --locomotion --com-body base --substeps 10` |
| `barkour_v0` | Menagerie `barkour_v0_mjx.xml` (class `multi_mode_controlled_actuator`) | 35 | 0.65 | 18 | 0.0109 | 0.5239 / 0 | 2 ms, 10 | `--key home --foot-class lowerLegFootLeft,lowerLegFootRight --feet-only --com-body chassis --substeps 10` |
| `barkour_vb` | MuJoCo Playground 0.2.0 `locomotion/barkour/joystick.py` (it sets kp, damping and `sim_dt` on Menagerie's scene; `ctrl_dt` 0.02) | 35 | 0.5 | 18 | 0.011 | 0.5239 / 0 | 4 ms, 5 | `--key home --foot-geoms foot_front_left,foot_hind_left,foot_front_right,foot_hind_right --feet-only --fusestatic --kp 35 --damping 0.5239 --timestep 0.004 --com-body torso --substeps 5` |
| `spot_arm` | Menagerie `spot_arm.xml` (class `spot`, legs and arm) | 500 | 40 | 1000 (joint `actuatorfrcrange`) | 0 | 0 / 0 | 2 ms, 10 | `--key home --foot-geoms FL,FR,HL,HR --feet-only --locomotion --fusestatic --invweight converted --drop-unpaired-meshes --com-body body --substeps 10` |
| `g1_with_hands` | Menagerie `g1_with_hands.xml` (class `g1`: `kp="500" dampratio="1"`) | 500 | 4.48-16.2 (dampratio 1) | 1.4-139 per joint (`actuatorfrcrange`) | 0.01 | 0 / 0.3 | 2 ms, 10 | `--key stand --foot-class foot --feet-only --drop-unpaired-meshes --com-body torso_link --substeps 10` |

`barkour_vb` and `spot_arm` need `--fusestatic` (welded jointless bodies: barkour_vb's camera mount `oak/` and an
unnamed one, spot_arm's `arm_link_hr0`); no geom's contact inverse
weight changes (`geom_invweight` false), so `spot_arm` takes `--invweight converted` with the same values.
`--drop-unpaired-meshes` drops the collision meshes in no contact pair (no body's inertia changes).

## Microduck

Pollen Robotics' Microduck, the robot the BAM servo model (`init(actuator="bam")`, `docs/actuators.md`) is for: 20 dofs,
14 Dynamixel XL330 servos. One model, `microduck/microduck_spheres4.{xml,json}`, instead of a `<r>_flat` with
`ref.npz` (not in `results.json` / `regress.py` yet):

- **Feet.** The sole meshes are replaced by 4 spheres per foot, fitted to their convex hulls, with one explicit
  floor-sphere pair each (8 pairs). The three collision geoms in no contact pair (trunk and shins) and their meshes are
  removed (masses, inertias and the pairs do not change). The model references no mesh file: the robot's meshes are
  CC BY-NC-SA 4.0 and not in this repository. `scripts/robots/microduck/README.md` has the fit and its comparison with
  the meshes in MuJoCo C (a standing robot's trunk within 0.5 mm of the mesh model's over 8 s).
- **Servos.** The description's position servos: kp 0.55 N m/rad, force limit 0.96 N m, damping 0.053, armature 0.0018,
  frictionloss 0.0048, BAM's nominal XL330 values at 7.4 V rounded to two significant digits. `init(actuator="bam")` prepares the
  model itself (`bam.prepare`: 0.554, 0.963, 0.0530, 0.00181, 0.00477 here) and checks it (`bam.check_model`: passes).
- **Standing.** With these servo values the robot does not stand when `init_qpos` (the description's STAND keyframe) is
  held as the servo target: it falls within about 1 s (MuJoCo C 3.17.0); with kp 2.0 it stands (5 s tested). At
  `init_qpos` the feet's lowest point is 2.8 mm above the floor. Only the feet collide: a fallen robot passes through
  the floor.
- **Provenance.** `scripts/robots/microduck/make_fixtures.py` writes both files (scene, `export_robot.py`, the unpaired
  geoms removed); `--check` regenerates them and compares. The json's `provenance` has the source's commit and file
  hashes, the export command and the MuJoCo versions.
- **The mouth-v1 model** (microduck_rl 29fe1f1a, the final production CAD):
  `microduck_spheres4_m15`, `microduck_spheres4_bam_m15` (feet as above, 8 pairs) and the whole-body
  `microduck_body_m15`, `microduck_body_bam_m15` (the feet's spheres and 36 body spheres, 44 floor pairs, condim 3,
  friction 1; the `mouth_tip` site on the head body `bottom_head_shell`). nv 21, 15 XL330 servos in microduck_rl's
  layout "mouth-v1" (left leg 0-4, neck/head 5-8, mouth 9, right leg 10-14), 0.821 kg. The 14-servo files above are
  unchanged. As there, the robot does not stand when STAND is held with kp 0.55 (MuJoCo C 3.17.0: down within 1 s);
  with kp 2.0 it stands. The json's `provenance` records the source commit, file hashes and export command.
- **Per-joint servos (mouth-v1, metal gears):** `microduck_spheres4_bam_mg_m15`, `microduck_body_bam_mg_m15`. These
  are `microduck_*_bam_m15` with microduck_rl 29fe1f1a's default servo assignment: the metal-gear XL330-M288-T (BAM
  m6, 1 A supply-current limit) on the hip pitches, knees and neck pitch, and the plastic XL330 m6 without a current
  limit on the other joints, the mouth included.
  - Each joint has its own servo values at 7.4 V (metal gear: kp 0.596, force limit 1.036 N·m, damping 0.0546, armature
    0.00166, frictionloss 0.00984).
  - The XML carries the assignment as the custom text `bam_joints`. `init(actuator="bam")` uses it
    (`docs/actuators.md`, "Per-joint servos"). The json repeats it as `bam.joints` and lists each joint's values in
    `bam.servos`.
  - Generated from the committed `*_m15` files (BAM profile `mouth-v1`).
    Without `--profile`, the same script reproduces `*_bam_m15` byte for byte.
  - STAND held with 0.02 rad joint noise, 64 worlds, 1 s, vin0 7.4 V: 64/64 stand, against 52/64 for the all-plastic
    `microduck_spheres4_bam_m15` (2026-12-07, V100; trunk above 70 % of the STAND height and tilted less than about 37°).

