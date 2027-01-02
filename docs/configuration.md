# Configuration

Physics comes from the model, the `init()` options and the per-world parameters (`docs/api.md`), not from these
knobs. There are two kinds of `DK_*` knobs:

- **Environment variables**, read by Python at build or run time.
- **Compile-time switches**, C preprocessor macros (`-DNAME=VALUE`) of the CUDA source. They act only in a build that
  passes them; exporting one as an environment variable does nothing. The FFI libraries use the defaults.

"Changes results?" compares with the default build: **no** means bitwise identical outputs, tape and gradients;
**rounding** means float32 rounding differences only; **yes** means different results.

## Environment variables

### Build and toolchain

| variable | default | effect | changes results? |
|---|---|---|---|
| `NVCC` | `$NVCC`, `nvcc` on `PATH`, `$CUDA_HOME/bin/nvcc`, pip `nvidia.cuda_nvcc`, `/usr/local/cuda/bin/nvcc` | nvcc for every build; use CUDA 12.x (sm_120 needs 12.8+) | yes (another nvcc gives other binaries) |
| `CUDA_HOME` | unset | `$CUDA_HOME/bin/nvcc` is an nvcc candidate | as `NVCC` |
| `DK_ARCH` | first visible GPU's | build target (`sm_70`, `sm_86`, `sm_90`, `sm_120`, ...); set it to build without a GPU | yes if not the GPU's own architecture |
| `DK_BUILD_JOBS` | CPU count, at most one per 3 GB of available host memory | parallel nvcc / ptxas units of a library build; lower it if a build is killed for lack of host memory | no |
| `DK_CACHE_DIR` | `$XDG_CACHE_HOME/nablaengine`, else `~/.cache/nablaengine` | where built libraries are kept (never pruned) | no |
| `XDG_CACHE_HOME` | `~/.cache` | see `DK_CACHE_DIR` | no |
| `DK_TORCH_ARTIFACT` | the cache's `torch_<arch>_current.json` | PyTorch artifact to load | no |
| `CUDA_VISIBLE_DEVICES` | all GPUs | GPUs a process uses; `DK_ARCH` follows the first | no (one GPU type) |
| `DK_FIXTURES` | `<checkout>/fixtures/mjlab`, else the packaged copy (model only) | fixtures directory (default model and references) | selects data |
| `DK_BENCH_DATA` | `<checkout>/benchmarks/data`, else the packaged copy (`mf_s0` only) | where benchmark state sets are read from | selects data |
| `DK_UNIT_CACHE` | `0` | `1`: keep every translation unit's object in `$DK_CACHE_DIR/units` and reuse it in later library builds with the same unit (a development aid; never pruned) | no |
| `DK_KEEP_WORK` | unset | `1` keeps the scripts' temporary work directories | no |
| `TMPDIR` | `/tmp` | where work directories are made | no |
| `DK_RAYS_FLAGS` | unset | extra nvcc options of the ray-casting sensor library, separated by spaces (part of its cache key) | build-only; as the options |
| `JAX_PLATFORMS` | JAX's | some scripts set `cpu` | no |
| `XLA_PYTHON_CLIENT_PREALLOCATE` | `true` | set `false` when JAX shares a GPU | no |

### Engine and physics

| variable | default | effect | changes results? |
|---|---|---|---|
| `DK_ENGINE` | `auto` (forest) | engine for G1-class models: `forest`, `tree` (or `g1`), `auto`; `engines.prefer_forest/prefer_tree(m)` override per model | `tree` vs `forest`: rounding |
| `DK_CLAMP_IMPLICIT` | `0` | implicitfast damping on a dof clamped at its actuator force range: 0 keeps kv, 1 drops it, 2 fades it (differentiated); one value per process | 1, 2: yes |
| `DK_CLAMP_IMPLICIT_DELTA` | `0.2` | width of mode 2 (only with `DK_CLAMP_IMPLICIT=2`) | yes (mode 2) |
| `DK_MAXCON` | 64 (32 for models with at most 64 pairs) | contact capacity per world; experiment switch, warns when set (prefer `init(max_contacts=)`) | yes |
| `DK_OVERFLOW_WARN` | `0` | `1`: diagnostics readers warn on contact / row capacity overflow | no |
| `DK_WARN_NONCONV` | `1` | `0`: no Newton convergence probe and warning on the first step function | no |
| `DK_WARN_NONCONV_THRESHOLD` | `0.05` | share of non-converged probe steps above which it warns | no |
| `DK_ALLOW_UNSUPPORTED` | unset | comma-separated capability codes (or `all`) turned into warnings; the result is no longer MuJoCo's physics | yes, for the models it lets through |
| `DK_DEFER_BOX` | `0` | forest: `1` computes box-box and capsule-box pairs in the deferred collision kernel | yes (contact order) |
| `DK_CVQ_PER_WORLD` | the model's deferred pairs, 64 to 1024 | forest: entries per world of the deferred-pair queue (1-4096); pairs that find it full are computed in the collision kernel instead (slower, same contacts) | no |
| `DK_NEWTON_ZONE_STOP` | `1` | forest: the Newton solve ends after `K` consecutive steps that changed no constraint row's zone (that step reached the minimizer); `0`: off, the behaviour before 1.1.0. The gradient of a state with a row at its zone boundary can differ from `0`'s by a few percent | `0`: rounding (bitwise the releases before 1.1.0); other `K`: rounding |
| `DK_NEWTON_LS` (experimental) | `0` | forest: `1` ends a line search at a fixed point of its passes (skips passes that repeat the same step); `2` adds rounding-level exits and a bisection fallback; `3` is `2` starting at step 1 | `1`: no; `2`, `3`: rounding |
| `DK_CONTACT_REFRESH` (experimental) | `1` | forest: `k` > 1 runs the collision only on substep 0 of each control step and every k-th substep after; the substeps in between keep the contacts and re-evaluate their distances (`docs/contact_refresh.md`) | `k` > 1: yes (other physics) |
| `DK_ADJ_POOL` (experimental) | `0` | forest: the backward's contact geometry in kernels of its own ahead of `k_adjoint`, for the models with such pairs. `box`: box-box by the separating axis (not the default native-CCD box-box), sphere-box, capsule-box; `convex`: pairs with a cylinder or a mesh (needs `DK_CCD_NT` >= 2); `1`: both. More GPU memory. Not with the Metal backend | forward: no; gradients: box-box and mesh pairs rounding, else no |
| `DK_SBB_MULTI` (experimental) | `0` | forest, models with several trees: `1` collides box-box pairs with the analytic box-box CCD and its exact VJP (as G1-class models do); `2` also records each contact's pose dependence in the tape instead of replaying the collision in the backward. Not in terrain builds | `1`, `2`: yes (another box-box collision) |
| `DK_TERRAIN_SLOT_PACK` | `1` | forest terrain builds with object slots: the slots' broad phase runs on full warps; `0`: one pair per lane | no (while no world's contact capacity overflows) |
| `DK_TERRAIN_DEFER_BOX` | `1` (sm_90: `0`) | forest terrain builds with a box robot geom: the box's collision with terrain boxes and object slots runs in a separate kernel and its pose dependence is recorded in the tape | no |
| `DK_ENVS_FK` | `auto` | PyTorch envs kinematics form: `batched`, `bodies`, `auto` | rounding |
| `DK_GJK_MJ4` | `0` | `1`: MuJoCo Warp's newer GJK termination rule | only in degenerate GJK cases |
| `DK_CCD_NT` | `4` | tangents per pass in the native-CCD contact VJP: 1, 2, 3, 4, 6 or 12; larger is faster and uses more local memory | n > 1: rounding |
| `DK_MIDPHASE` (experimental) | `auto` | forest collision mid-phase: `auto` (models naming groups), `0`, `1` (node level), `2` (node and group level) | rounding (contact order) |
| `DK_FOREST_LATENCY` (experimental) | `0` | `1`: two warps per world for small batches (faster below a few hundred worlds, slower above); with mesh pairs `k_pre` collides them itself (V100, a hand with a mesh palm and a cube: forward -31% at 16 worlds) | no |
| `DK_FOREST_FUSED` (experimental) | `0` | `1`: the forest FFI forward as one kernel per control step (`k_substep`) instead of two per substep, for small batches (RTX 3090, G1: 0.45 -> 0.41 ms at 1 world, 2.65 -> 8.60 ms at 4096). Not with the G1 engine, `DK_FOREST_LATENCY=1`, noslip or more than 64 dofs (`ValueError`); `init()` reports `forward: "fused"` | rounding on some models (bitwise on the G1) |
| `DK_FOREST_TREE_CHOL` (experimental) | `0` | tree-sparse Cholesky for forest models with at most 64 dofs in one tree. `mass`: the mass-matrix factors; `1`: also the Newton factor where every contact pair is with a world geom or within one chain and there are no equality or tendon rows (e.g. Microduck). Other models: no effect (a warning). `init()` reports `tree_chol` | rounding |
| `DK_TREE_CHOL_EMIT` (experimental) | `straight` | form of `DK_FOREST_TREE_CHOL`'s code: `straight`, `tables`, or `recip` (reciprocal pivots; RTX 3090, Microduck, 4096 worlds: forward + backward 3.20 -> 2.78 ms per control step) | `straight` / `tables`: no; `recip`: rounding |
| `DK_FOREST_REUSE_SMALL` (experimental) | `0` | `1`: forest models with at most 32 dofs re-use the Newton factor while no row changes zone (RTX 3090, Microduck, 4096 worlds: forward 2.50 -> 2.32 ms per control step); no effect where `DK_FOREST_TREE_CHOL=1` takes the Newton factor | no |
| `DK_FOREST_BAM_C2` (experimental) | `0` | `1`: forest BAM builds (`actuator="bam"`, at most 32 bodies) run the backward's pass through M(q) as channel-2-only sweeps (RTX 3090, 4096 worlds, forward + backward: Microduck 4.04 -> 3.76 ms, G1 7.6 -> 6.9 ms) | rounding (gradients; the forward bitwise) |
| `DK_FOREST_CHOL_BLK` (experimental) | `0` | `1`: register-blocked Cholesky for forest models with 44-64 dofs (faster from 44 dofs on V100) | 49-64 dofs on V100: no; otherwise rounding |
| `DK_CCD_FLOAT` (experimental) | `0` | `1`: forest models with native-CCD pairs run the CCD forward in plain float (FMA-contracted) instead of explicitly rounded arithmetic; not with per-pair contact margins | yes |

### Backward ablations (forest)

Each switch disables one numerical safeguard of the forest backward, for ablation studies only. Unset, the library
source is byte-identical to the default build.

| variable | default | effect | changes results? |
|---|---|---|---|
| `DK_ABLATE_FREEZE_GEOM` | unset | `1`: the backward treats the contacts' geometry (Jacobian, distance, point, frame) as constant in the pose, so no pose gradient flows through the contacts | yes (gradients) |
| `DK_ABLATE_PLAIN_ROUND` | unset | `1`: the replayed contact geometry drops its explicit roundings, so the compiler may contract the forward and the backward differently (replay mismatches can appear) | yes |
| `DK_ABLATE_STALE_LH` | unset | `1`: the forward does not refactor the Newton Hessian at the final zones for the tape when the last Newton step changed a zone; the backward uses the previous factor | yes (gradients; the forward unchanged) |
| `DK_ABLATE_REFACT_ALWAYS` | unset | `1`: the forward refactors the Newton Hessian for the tape in every substep, not only when a zone changed (measures the cost of skipping factor reuse); not with `DK_ABLATE_STALE_LH` | no (slower) |

### Rollouts and XLA

| variable | default | effect | changes results? |
|---|---|---|---|
| `DK_ROLLOUT_SEQ` (experimental) | `0` | forest rollout builds (`init(rollout=True)`): `1` runs `jax_ffi.rollout` as one kernel launch, one block per world, while the batch fits one wave; not with `DK_FOREST_FUSED=1` | no (bitwise the per-step rollout) |
| `DK_ROLLOUT_SEQ_WARPS` (experimental) | `1` | with `DK_ROLLOUT_SEQ=1` and `DK_FOREST_LATENCY=1`: `n` warps per world (2-8); the extra warps run the capsule-box / box-box pairs' tests and narrow phase in parallel. Fewer worlds fit one wave | no |
| `DK_ROLLOUT_SEQ_PER_SM` | `2` (`1` with `DK_FOREST_LATENCY=1`) | `DK_ROLLOUT_SEQ=1` builds: the one-launch kernel runs only while the batch has at most this many worlds per SM; `0`: up to one wave. `jax_ffi.rollout_seq_max()` gives the limit | no |
| `DK_ROLLOUT_SEQ_MINB` | `0` | `DK_ROLLOUT_SEQ=1` builds: minimum blocks per SM of the one-launch kernel (register allocation) | no |
| `DK_ROLLOUT_SEQ_INLINE` | `post` | `DK_ROLLOUT_SEQ=1` builds: which forward halves the one-launch kernel inlines: `post`, `pre`, `none`, `pre,post` | `pre,post`: rounding; others: no |
| `DK_FFI_CMDBUF` (experimental) | `0` | `1`: every JAX FFI handler is declared command-buffer compatible, so XLA can record it into CUDA graphs (`docs/api.md`, "XLA command buffers") | no |

### Apple GPUs (Metal)

| variable | default | effect | changes results? |
|---|---|---|---|
| `DK_BACKEND` | `metal` on macOS arm64, else `cuda` | the backend behind `nablaengine.torch_ffi`: `cuda` (the CUDA library) or `metal` (Apple GPUs, `docs/api_torch.md`) | yes: the backends are not bitwise the same |
| `DK_METAL_CACHE` | `~/.cache/nablaengine_metal` | where the Metal builds are kept | no |
| `DK_METAL_FFI_SLOTS` | `40` | tape slots per pool; pools are added as a differentiable window needs them | no |
| `DK_METAL_RUNTIME` | `0` | `1`: compile the Metal source at run time even where Xcode's offline compiler is installed (without it, always) | no |
| `DK_METAL_PREBUILT_HOST` | `0` | `1`: use the prebuilt host library | no |
| `DK_METAL_POST_DEVICE` | `auto` (on in every split build) | `0`: the split forward's mass matrix and factor in threadgroup memory instead of device memory | no |
| `DK_METAL_ADJ_DEVICE` | `auto` (on above 24 dofs) | `1` / `0`: part of the adjoint's state in device memory, on / off | no |
| `DK_METAL_ADJ_ARRAYS` | `X,Wl,Wy,AL2` where `DK_METAL_ADJ_DEVICE` is on | which adjoint arrays go to device memory | no |
| `DK_METAL_PRE_DEVICE` | `auto` (on above 24 dofs) | `1` / `0`: the split forward's contact arrays in device memory, on / off | no |
| `DK_METAL_POST_ROWS` | `auto` (on in every split build) | `0`: the split forward's read-only row and contact arrays in threadgroup memory instead of device memory | no |
| `DK_METAL_WPT` | `1` | worlds per threadgroup per kernel, e.g. `pre=4,post=3` | no |
| `DK_METAL_FFI_DEFINES` | unset | extra `NAME` or `NAME=VALUE` defines of the Metal build, separated by spaces (a `-D` prefix is accepted) | as the define |
| `DK_METAL_SPLIT` | auto (split where the library has it) | `0`: the fused forward kernel; `1`: require the split forward | no |
| `DK_METAL_SPLIT_ORDER` | `1` | `0`: the split forward's second kernel takes worlds in launch order instead of most constraint rows first | no |
| `DK_METAL_CCD` | `1` | `0`: forest models with deferred convex pairs use the fused forward instead of the split one | no |
| `DK_METAL_NEWTON_REUSE` | `1` | tree-engine models reuse the Newton factor while no row changes zone; `0`: only where the CUDA build does (33-35 dofs) | rounding |
| `DK_METAL_CHOL` (experimental) | `0` | `1`: a threadgroup-memory Cholesky instead of the SIMD-shuffle one (slower in the measured cases); `noop`: no factorization, for timing only | `1`: rounding; `noop`: wrong results |
| `DK_METAL_INCLUDE` | unset | extra directory searched for `prelude.metal` when Metal source is compiled at run time | no |
| `DK_METAL_DEBUG` (debugging) | `0` | `1`: print every Metal load, compile and pipeline message to stderr | no |

`DK_DEFINES` is set by the Metal build for its own source translator and replaced on every build; use
`DK_METAL_FFI_DEFINES` instead.

### Per-architecture code generation

| variable | default | effect | changes results? |
|---|---|---|---|
| `DK_SM120_FRONTEND` | `n7` | sm_120 front end: `n7` (all units from compute_90 PTX), `split`, `native` | yes on sm_120 |
| `DK_SM120_FORWARD_FRONTEND` | unset | deprecated alias of `DK_SM120_FRONTEND` | as `DK_SM120_FRONTEND` |
| `DK_SM120_PRE_CAP` | `1` | sm_120 NVVM 7 forward: register cap on `k_pre` | no |
| `DK_SM103_FRONTEND` | `adjoint` | sm_103: `adjoint` (adjoint units from compute_90 PTX), `n7`, `native` | yes on sm_103 (gradients) |
| `DK_SM103_REG_CAPS` | `1` | sm_103: register caps on the forward and the light adjoints | no |
| `DK_SM103_FOREST_ADJ_CAP` | `1` | sm_103 forest adjoint cap: `1` automatic, `0` none, `N` (64-255) | no |
| `DK_SM90_REG_CAPS` | `1` | sm_90: register caps on the forward kernels (needs nvcc 12.4+) | no |
| `DK_SM90_CAPBOX_COOP` | `0` | sm_90: cooperative capsule-box contact VJP pass | no |
| `DK_SM90_ADJ_CAP` | `1` | sm_90: G1-engine adjoint cap for terrain builds: `1`, `0`, `N` (64-255) | no |
| `DK_SM90_FOREST_ADJ_CAP` | `0` | sm_90: apply the terrain adjoint cap to forest terrain builds | no |
| `DK_FOREST_POST_CAP` | target default | forest forward `k_post` register cap: unset, `0`, `1` | no |
| `DK_FOREST_HESS_UNROLL` | unset (unrolled except sm_90) | forest Hessian mask loop: `1` unrolled everywhere, `0` loops everywhere | no |
| `DK_FOREST_CHOL_REG` | `0` | sm_90: `chol_solve_reg` for forest models with nv <= 32 | rounding |
| `DK_FOREST_CHOL_WIDE` | `0` | sm_90: `chol_solve_bcast_wide` for forest models with 36-48 dofs | rounding |
| `DK_FOREST_CCD_COOP` | `0` | sm_90: cooperative box-box CCD VJP pass | rounding (gradients) |
| `DK_FOREST_FREE_GYRO` | `0` | sm_90: gyroscopic implicit block for standalone free bodies | yes (those bodies) |
| `DK_NV128_MCHOL` | `loop` | M factor beyond 64 dofs: `loop`, `straight`, `dense` | rounding |
| `DK_NV128_HCHOL` | `auto` | Newton Hessian factor beyond 64 dofs: `auto`, `sparse`, `dense` | rounding |
| `DK_NV128_REUSE` | `0` | `1`: reuse the Hessian factor when no row changed zone (beyond 64 dofs) | rounding |
| `DK_NV128_DCHOL` | `blk` | dense factor form beyond 64 dofs: `blk`, `crout` | no |
| `DK_NV128_DCHOL_W` | `8` (<= 72 dofs), else `12` | block width (1-32) of the `blk` factor | no |
| `DK_NV128_PRE_WPSM`, `DK_NV128_POST_WPSM` | `0` | cap on resident worlds per SM of `k_pre` / `k_post` beyond 64 dofs | no |
| `DK_NV128_HWCOLS` (debugging) | `12` | `DK_NV128_HCHOL=sparse`: column capacity of the low-rank Hessian correction (a multiple of the columns per contact); worlds that need more take the dense factor | rounding |
| `DK_NV128_HFORCE` (debugging) | unset | `DK_NV128_HCHOL=sparse`, timing diagnosis: force one factor path for every world: `dense`, `dense_all`, `lowrank_all`, `sparse_all`, `hp_only` (the last two are inexact) | yes (`sparse_all`, `hp_only`: wrong); others: rounding |

### Testing and tooling

| variable | default | effect | changes results? |
|---|---|---|---|
| `DK_TEST_VIRTUAL_ARCH` | unset | testing: every unit from this virtual architecture's PTX | as a front-end change |
| `DK_TEST_FORWARD_VIRTUAL_ARCH` | unset | testing: the forward unit from this virtual architecture's PTX | as a front-end change |
| `DK_DIGESTS` | unset | extra manifest of forward digests to compare with | no |
| `DK_FOREST_PROFILE` | `0` | `1`: a timing build of the forest FFI library with phase cycle counters; read them with `jax_ffi.read_profile()` | timing build |
| `DK_SBB_TAPE_READ` | `1` | checks: `0` makes a `DK_SBB_MULTI=2` backward replay the box-box collision instead of reading the tape | no |
| `DK_SPLIT_ONLY` | unset | timing binary: run only `k_pre` (`1`) or `k_post` (`2`) | timing only |
| `DK_TAPE_IN` | unset | internal: the adjoint binary runs on another binary's tape | n/a |
| `CUOBJDUMP` | next to nvcc, then `PATH`, then conda | tool for SASS digests | no |
| `PTXAS` | pip `nvidia.cuda_nvcc`, then next to nvcc | ptxas for targets the local nvcc cannot compile for (SASS digests only) | no |
| `ROBOT_DROP_BOX` | unset | robot comparison script: drop box-geom pairs | yes |

Benchmark and timing kits document their own `*_BENCH_*` variables; none changes results.

## Build options

`init()` options are arguments, documented in `docs/api.md`. Only `actuator=` (alias `motor_limits=`) selects
physics: `None` leaves the generated source unchanged; torque-speed limits change results where a force reaches a
curve; `"bam"` changes the step signature (state `act`) and every result. For velocity servos with a force range,
`clamp_kv=1` is the exact derivative and the default 0 is MuJoCo Warp's surrogate.

## Compile-time switches

| macro | default | effect | changes results? |
|---|---|---|---|
| `DK_ADJ_STAGE` | `3` | adjoint coverage: 1 smooth dynamics; 2 + limits and world-geom contacts; 3 + body-body contacts (`jax_ffi` passes `$DK_ADJ_STAGE`). `auto` (experimental): 2 on the forest engine where no contact pair joins two moving bodies (then bitwise 3's gradients), else 3 | 1, 2: yes (gradients); `auto`: no |
| `DK_ADJ_CLAMP_KV` | `1` | clamped actuators in the adjoint (the FFI's `clamp_kv`) | yes (gradients) |
| `DK_ADJ_NORMAL`, `DK_ADJ_NORMAL_EPS` | `3`, `1e-3f` | self-contact normal derivative (the FFI's `normal`) and its eps | yes (gradients) |
| `DK_ADJ_PARALLEL`, `DK_ADJ_PARALLEL_EPS` | `DK_ADJ_NORMAL != 0`, `1.2e-3f` | hold near-parallel capsule-capsule parameters constant | yes (near-parallel states) |
| `DK_ADJ_WORLDS_PER_SM` | `-1` | adjoint worlds per SM: -1 GPU's choice, 0 max, N cap | no |
| `DK_ADJ_DEBUG` | undefined | write the adjoint's per-substep intermediates | no |
| `DK_CAPBOX_COOP` | `1` (G1 engine on sm_90: `0`) | cooperative capsule-box / sphere-box contact VJP pass | no |
| `DK_CCD_COOP` | `1` (sm_90: `0`) | forest: cooperative box-box CCD VJP pass | rounding (gradients) |
| `DK_FREE_GYRO` | `1` (sm_90: `0`) | forest: gyroscopic implicit block for standalone free bodies | yes (those bodies) |
| `CY_REC` | `1` | CCD contact VJP replays only the recorded final features | no |
| `DK_SPLIT` | `1` | forward: split `k_pre` / `k_post` (1) or fused `k_substep` (0) | no |
| `DK_SPLIT_ORDER`, `SPLIT_NBUCKET`, `SPLIT_ROW_SHIFT` | `1`, `64`, `1` | `k_post` dispatch by row count | no |
| `SPLIT_PRE_MINB`, `SPLIT_POST_MINB`, `SPLIT_POST_MAXNREG` | `12`, `12`, undefined | forward register caps | no at the defaults and 16 / 128 |
| `SPLIT_NCON`, `SPLIT_NEFC`, `DK_SPLIT_ALL_BIG` | `min(MAXCON, 32)`, `min(NEFC, 128)`, undefined | `k_post` shared-memory capacity; debug: all worlds in global memory | no |
| `DK_UNIFORM`, `DK_JTF_GATHER`, `DK_JV_VEC`, `DK_HESS_DOFPAR`, `DK_GRAD_COST` | `1` | optimization toggles | no |
| `NEWTON_REUSE` | on for 33-35 dofs | reuse the Cholesky factor when no row changed zone | rounding |
| `CHOL_BCAST`, `CHOL_COMPACT`, `CHOL_INLINE` | model / architecture dependent | Cholesky variant and inlining | rounding |
| `CHOL_SMALL`, `CHOL_TREES`, `CHOL_COMPS`, `CB` | model dependent | forest Cholesky variants (small, per tree, per component) | rounding |
| `DK_INL_GRAD`, `DK_INL_MATVEC`, `DK_INL_COLLIDE`, `DK_INL_ROWSJV`, `DK_INL_COST` | see source | helper inlining | can (FMA contraction) |
| `DKC` | `__device__` | memory space of the model arrays | performance experiment |
| `BOX_BOX_CCD` | `1` | box-box contacts: native CCD (1) or separating-axis primitive (0) | yes |
| `CV_DEFER`, `CVQ_PER_WORLD`, `DEFER_BOX` | model dependent, `$DK_CVQ_PER_WORLD`, `$DK_DEFER_BOX` | forest deferred-pair collision kernel and its queue | no (`DEFER_BOX`: yes) |
| `CV_EXHAUSTIVE`, `CV_NO_CCD` | `1`, undefined | mesh support by exhaustive search; timing: skip CCD | can; `CV_NO_CCD`: yes |
| `TERRAIN_SORT` | `1` (terrain builds) | sort terrain contacts by (pair, element, slot) | yes (contact order) |
| `DK_PROFILE`, `DK_TAPE_VERIFY`, `KIN_WPB` | undefined, undefined, `4` | phase timers; debug Hessian check; kinematics worlds per block | timing / debug / no |

`DK_EXT_API` and `DK_EXT_SEQ` are written only into builds with a rollout extension (`docs/api.md`, "Rollout
extensions"): the API version (1) and whether the one-launch step exists. They are not switches.

Generated from the model, not meant to be overridden: `MAXCON` (`init(max_contacts=)`), `NEFC` (192,
`init(max_rows=)`), `KDOF` (largest contact support: up to 64 on the forest engine, beyond 32 experimental), model
sizes (`NQ`, `NV`, `NU`, `NB`, `NPAIR`, ...), the tape layout, and feature macros written only into builds that use
the feature (equality rows, foot offsets, sand).
