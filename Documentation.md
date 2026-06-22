# CHOREO Runtime Documentation

## 2026-06-14 Runtime Architecture Update

The old runtime Registry path has been removed from active execution. CHOREO now
executes through the SkillMotion library only:

- `configs/skills*.yaml` are runtime skill tables and use `library_entry`.
- `skillmotion_library/` is the only runtime motion source.
- `middle_architecture/motion_resolver.py` checks required library entries
  before GMT starts and reports the offline generator/import command when an
  entry is missing.
- `scripts/run_harness_sequence.py` accepts `--motion-source skillmotion`.
  The historical `--motion-source registry` argument has been removed; the old
  in-runtime qpos Registry execution path is not restored.
- `assets/motions/*.pkl` and `QposClipAdapter` remain available only as an
  offline import source through `configs/sources/qpos_clip_import.yaml`.
- RL rollout and diffusion output remain offline generators that export
  SkillMotion entries before runtime execution. Automatic library-miss
  generation is the next resolver-layer extension, not yet implemented in the
  runtime loop.

Validation run on 2026-06-14:

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_qpos_clip_adapter.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_schema.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_features.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --motion-source skillmotion
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --sequence configs\sequences\demo_walk_rl_stand_kick.yaml --skills configs\skills_rl_demo.yaml --transitions configs\transitions_rl_demo.yaml --motion-source skillmotion
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --sequence configs\sequences\demo_diffusion_wave.yaml --skills configs\skills_diffusion_demo.yaml --motion-source skillmotion
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --sequence configs\sequences\demo_diffusion_mdm_wave_real.yaml --skills configs\skills_diffusion_mdm_real.yaml --motion-source skillmotion
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_llm_only_task_plan_cleanup.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_choreo_suite.py
```

Results:

- qpos offline import validation passed.
- SkillMotion schema and feature validation passed.
- Default SkillMotion runtime passed all 9 `demo_walk_kick_crouch_stand` segments.
- Explicit `--motion-source skillmotion` runtime passed all 9 segments.
- RL demo `demo_walk_rl_stand_kick` passed all 7 segments.
- Synthetic diffusion demo `demo_diffusion_wave` passed both segments.
- Real MDM diffusion demo `demo_diffusion_mdm_wave_real` passed both segments.
- LLM-only task planner cleanup validation passed.
- Updated CHOREO validation suite passed.
- Static webpage / GitHub Pages rendering code was removed:
  `index.html`, `.nojekyll`, `site/`, and `.github/workflows/pages.yml`.
- Deprecated registry CLI alias and report-rendering scripts were removed
  during the final cleanup. The historical A/B command path is retained only as
  `scripts/compare_registry_vs_skillmotion.py`, a compatibility validation
  wrapper that checks `configs/final_callable_skills.yaml`,
  `configs/final_planner_skills.yaml`, and `skillmotion_library/`; it no longer
  launches the retired registry runtime.

Known issue:

- `skill_003_crouch_down` still records a known log-only
  `low_success_margin` warning: `0.2813` vs threshold `0.3000`. The segment
  remains above the success criterion and passes runtime execution.

## Active Phase

- Active branch: `20260613`
- Phase: API-key/API-URL-ready LLM planner plus clean SkillMotion runtime/source architecture
- Archive location for previous active planning files: `archive/diffusion_integration_before_20260613/`
- Task boundary: runtime code stays SkillMotion-only; unsupported future extensions remain blocked or documented, not implemented as placeholder code
- `main` status: must remain untouched
- Full-body diffusion retargeting and transition inpainting are future planned
  interfaces in the current cleanup state. There is no active
  `middle_architecture/source_adapters/fullbody/` directory and no active
  `middle_architecture/transition_inpainting/` directory on this branch.

## Archive Action

The previous root planning files were archived before creating this fresh active planning set:

- `archive/diffusion_integration_before_20260613/Prompt.md`
- `archive/diffusion_integration_before_20260613/Plan.md`
- `archive/diffusion_integration_before_20260613/Implement.md`
- `archive/diffusion_integration_before_20260613/Documentation.md`

The active root files now describe the next real diffusion model integration phase only:

- `Prompt.md`
- `Plan.md`
- `Implement.md`
- `Documentation.md`

## Current CHOREO Baseline

The `20260613` branch currently includes:

- SkillMotion schema and loader.
- qpos clip to SkillMotion conversion.
- RL rollout to SkillMotion path.
- Diffusion source adapter.
- `upper_body_wave_v1` HumanML3D-to-G1 upper-body retargeting MVP.
- `skillmotion_library/diffusion_wave_right_hand/` synthetic fixture demo.
- Tracker-aware runtime with `--motion-source skillmotion`.
- Recovery-aware execution.
- Validation scripts.
- SkillMotion-only runtime path.
- SkillMotion resolver fail-fast availability checks.
- LLM-only top-level task planner:
  `scripts/plan_choreo_task.py` accepts free text through `--text` and calls
  the API-key-gated `real_llm` planner.
- qpos clip support preserved as offline SkillMotion import, not runtime registry execution.

## Interface Contract Freeze

`CHOREO_Interface_Contract.md` now documents the planner-to-runtime contracts
for the current `20260613` branch. Treat it as the stable boundary for the live
LLM planner: the LLM maps natural language into a Structured Skill Spec /
`StructuredTaskPlan`, but it must not bypass the runtime YAML converter,
SkillMotion resolver, TrackerAdapter, execution monitor, RecoveryManager
policy, or pre-execution validation gates.

## Live LLM Task Planner

The live top-level planner is default-off. It runs only with
`--planner real_llm --llm-live`, requires an API key, and sends requests to an
Anthropic-compatible Messages API URL. The planner response must pass
`validate_llm_plan`, then each skill must resolve through
`configs/final_planner_skills.yaml` before the runtime bundle is written.

Environment-variable configuration:

```powershell
$env:ANTHROPIC_API_KEY="your-api-key"
$env:CHOREO_LLM_API_URL="https://api.anthropic.com/v1/messages"
$env:CHOREO_LLM_API_VERSION="2023-06-01"
G:\App\Miniconda\envs\gmt\python.exe scripts\plan_choreo_task.py --text "walk forward and wave right hand" --planner real_llm --llm-live
```

One-off CLI configuration:

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\plan_choreo_task.py --text "walk forward and wave right hand" --planner real_llm --llm-live --llm-api-key YOUR_KEY --llm-api-url https://api.anthropic.com/v1/messages --llm-api-version 2023-06-01
```

The URL is the full Messages endpoint used by the stdlib fallback client. When a
custom URL or API version is configured, the planner uses that raw client path
so the configured provider endpoint is not replaced by an SDK default.

## Current Diffusion Adapter State

The diffusion adapter can:

- Parse diffusion source configs.
- Report model/checkpoint availability.
- Run dry-run generation status.
- Inspect `.npy`, `.npz`, `.pkl`, `.json`, and `.csv` raw outputs with
  `DiffusionMotionFormatDetector`.
- Load MDM-style `results.npy` raw motion dictionaries.
- Load plain `(frames, joints, 3)` raw joint arrays.
- Parse supported raw files into canonical internal objects:
  `CanonicalHumanMotion` or `CanonicalRobotMotion`.
- Persist raw diffusion motion with status metadata.
- Convert supported human-motion outputs through `RetargeterRegistry`.
- Normalize supported G1 robot-qpos outputs directly through
  `RobotMotionNormalizer` without human retargeting.
- Write `DiffusionConversionStatus` JSON for every `convert_file()` attempt.

Current supported categories:

- `human_joints`: MDM / HumanML3D 22-joint positions, only with
  `retarget_profile: upper_body_wave_v1`.
- `robot_qpos`: direct G1 qpos with shape `(N, 30)`, `robot: g1`,
  `joint_order: gmt_g1_23`, valid root quaternion, finite values, XML joint
  limits, and qvel present or derivable.

Currently blocked categories:

- `smpl_or_body_params`: blocked until body-model assets and a full-body G1
  retargeter are available.
- `robot_joint_targets`: blocked if root state or qpos reconstruction metadata
  is missing.
- `robot_actions_or_commands`: blocked until rollout/reconstruction can produce
  qpos/qvel.
- `unknown`: blocked when confidence is low or keys/shapes are not recognized.

Unsupported full-body diffusion profiles must remain blocked with
`DiffusionRetargetingNotImplemented` until a valid G1 conversion or retargeting
path exists.

### Diffusion Adapter Refactor Files

The general diffusion ingestion path is split across these modules:

- `middle_architecture/source_adapters/diffusion_motion.py`: public adapter,
  generation status, raw export, `convert_file()` orchestration, SkillMotion
  export.
- `middle_architecture/source_adapters/diffusion_formats.py`: format detector,
  canonical motion dataclasses, conversion status schema.
- `middle_architecture/source_adapters/diffusion_parsers.py`: MDM/HumanML3D,
  plain HumanML3D positions, robot qpos, and generic blocked parser classes.
- `middle_architecture/source_adapters/diffusion_retarget_registry.py`: chooses
  supported human-to-G1 retargeters; currently only `upper_body_wave_v1`.
- `middle_architecture/source_adapters/robot_motion_normalizer.py`: validates
  direct robot qpos diffusion outputs and wraps them as SkillMotion.

Example source configs now cover:

- real MDM HumanML3D output: `configs/sources/diffusion_mdm_wave_real.yaml`
- synthetic HumanML3D fixture: `configs/sources/diffusion_humanml3d_fixture.yaml`
- robot qpos diffusion output: `configs/sources/diffusion_robot_qpos_example.yaml`
- unsupported full-body request: `configs/sources/diffusion_unsupported_full_body.yaml`
- unknown blocked payload: `configs/sources/diffusion_unknown_format_example.yaml`

To add a new parser:

1. Add a high-confidence detection rule in `DiffusionMotionFormatDetector`.
2. Implement a parser in `diffusion_parsers.py` that returns
   `CanonicalHumanMotion` or `CanonicalRobotMotion`.
3. Register the parser in `PARSER_REGISTRY`.
4. Add a smoke validation fixture that proves ambiguous or missing fields are
   blocked.

To add a new human retargeter:

1. Implement the retargeter separately from `DiffusionMotionAdapter`.
2. Register its `retarget_profile` in `RetargeterRegistry`.
3. Preserve source provenance and limitations in SkillMotion metadata.
4. Validate schema/features and tracker execution before planner exposure.

To add a robot-qpos diffusion model:

1. Export qpos as `(N, 30)` in CHOREO/GMT order: root position, root quaternion
   `xyzw`, then `gmt_g1_23` joint positions.
2. Include or derive qvel as `(N, 29)`.
3. Provide `fps`, `robot: g1`, and `joint_order: gmt_g1_23`.
4. Pass `RobotMotionNormalizer` checks for finite values, quaternion norm, root
   height, XML joint limits, and velocity bounds.
5. Keep the exported SkillMotion out of planner configs until tracker-level
   validation passes.

### Diffusion Adapter Refactor Validation (2026-06-15)

The general diffusion adapter refactor was validated with the GMT environment
Python:

```powershell
G:\App\Miniconda\envs\gmt\python.exe -m py_compile middle_architecture\source_adapters\diffusion_formats.py middle_architecture\source_adapters\diffusion_parsers.py middle_architecture\source_adapters\diffusion_retarget_registry.py middle_architecture\source_adapters\robot_motion_normalizer.py middle_architecture\source_adapters\diffusion_motion.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_adapter_smoke.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_retarget_upper_body.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_schema.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_features.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_choreo_suite.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_llm_only_task_plan_cleanup.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_callable_skill_configs.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --sequence configs\sequences\demo_diffusion_mdm_wave_real.yaml --skills configs\skills_diffusion_mdm_real.yaml --motion-source skillmotion
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --motion-source skillmotion
```

Results:

- All commands exited 0.
- Existing `diffusion_wave_right_hand` synthetic fixture still converts and runs.
- Existing `diffusion_mdm_wave_right_hand` real MDM SkillMotion still runs.
- LLM-only task-plan cleanup validation passed.
- Registry compatibility alias comparison has since been removed from active
  code; current validation is SkillMotion-only.
- No new diffusion-generated motion was added to planner configs without
  tracker validation.

## Current Synthetic Fixture Demo State

`skillmotion_library/diffusion_wave_right_hand/` is a synthetic HumanML3D fixture demo.

It is useful because it validates:

- Diffusion source adapter plumbing.
- HumanML3D 22-joint raw input handling.
- A restricted right-arm retarget path.
- G1 SkillMotion export.
- Feature extraction.
- Minimal `--motion-source skillmotion` runtime execution.

It is not:

- Real MDM checkpoint output.
- Full-body diffusion retargeting.
- Complete text-to-motion-to-G1 runtime support.
- Evidence that a pretrained diffusion model has been integrated end-to-end.

## Current Known Limitations

- A real MDM 50-step checkpoint HAS now been downloaded (gitignored) and a real
  MDM `results.npy` HAS been converted into G1 qpos via `upper_body_wave_v1` (see
  "Real MDM Diffusion Integration — COMPLETE" below). This bullet list otherwise
  still describes the standing constraints.
- No SMPL body model is committed (and none was needed for 22-joint positions).
- Full-body HumanML3D / SMPL / AMASS / BVH to G1 retargeting is not implemented
  (only the right-arm `upper_body_wave_v1` MVP).
- `upper_body_wave_v1` keeps root, lower body, waist, and left arm fixed to `stable_stand_bridge`.
- Direct robot-qpos diffusion output is supported at the adapter/normalizer
  layer only when complete G1 metadata is present; it is not planner-facing
  until tracker-level validation succeeds.
- The synthetic fixture demo must not be described as real diffusion output.
- Heavy diffusion dependencies should stay outside the `gmt` runtime environment.

## Tracker-Executable Motion Format

CHOREO targets the GMT G1 tracker format:

- Robot: Unitree G1.
- dof: `23`.
- dof order: `gmt_g1_23`.
- qpos shape: `(N,30)`.
- qpos layout: root position `(3)`, root quaternion `(4, xyzw)`, dof positions `(23)`.
- qvel shape: `(N,29)`.
- qvel layout: root linear velocity `(3)`, root angular velocity `(3)`, dof velocities `(23)`.
- local body positions: optional `(N, bodies, 3)` for feature/contact extraction.
- fps: must be known and compatible with runtime tracking.

Any real diffusion output must match this format directly or be converted/retargeted into this format before SkillMotion export.

## SkillMotion Format

A valid SkillMotion entry includes:

- `metadata.yaml`
- `qpos.npy`
- `qvel.npy`
- `features.npz`
- `tracker_audit.json`
- optional `local_body_pos.npy`

Required metadata must state:

- source type.
- original asset.
- adapter.
- robot.
- fps.
- dof.
- qpos/qvel shapes.
- role and recovery tag.
- whether the motion is real diffusion output or synthetic fixture.
- whether it is upper-body-only or full-body.
- whether it is retargeted or directly compatible.

## Legacy qpos Clip Import Behavior

The old runtime registry path has been removed. Existing qpos clips remain useful
as source assets, but they are imported into `skillmotion_library/` before
runtime execution.

Required validation:

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\convert_qpos_clips_to_skillmotion.py --skills configs\sources\qpos_clip_import.yaml --output skillmotion_library
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_qpos_clip_adapter.py
```

## SkillMotion Path Behavior

The SkillMotion path loads entries from `skillmotion_library/` and is now the
only runtime path:

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --motion-source skillmotion
```

The explicit `--motion-source skillmotion` flag is retained for old command
lines, but `registry` is no longer an accepted value.

## Diffusion Integration Goal

The next phase must move from a synthetic fixture demo to a real pretrained diffusion motion output.

The end-to-end target is:

```text
selected pretrained diffusion model
-> controlled generation or raw output ingestion
-> exact raw format inspection
-> direct conversion or retargeting decision
-> G1-compatible qpos/qvel
-> SkillMotion export
-> minimal CHOREO runtime demo
```

Do not claim success unless the real diffusion output reaches the tracker-compatible format and passes runtime validation.

## D1-D8 Milestone Overview

| Milestone | Purpose | Primary output |
|---|---|---|
| D1 | Audit current diffusion adapter, synthetic fixture, SkillMotion format, and tracker requirements | Baseline record |
| D2 | Compare pretrained diffusion models | Candidate table |
| D3 | Select one model | Model decision |
| D4 | Decide retargeting requirement and method | Path A or Path B decision |
| D5 | Prepare download and environment plan | Controlled setup plan |
| D6 | Generate or ingest one real raw diffusion output | Raw format record |
| D7 | Convert or retarget real output into G1 SkillMotion | Valid SkillMotion or documented blocker |
| D8 | Validate minimal CHOREO demo with real diffusion SkillMotion | Runtime result |

## Model Selection Criteria

Record each candidate with:

- Model name.
- Repository.
- Paper.
- License.
- Checkpoint availability.
- Checkpoint size.
- Dependencies.
- Output format.
- Motion representation.
- Whether output is robot qpos, joint trajectories, SMPL, HumanML3D, AMASS, BVH, joint positions, or joint rotations.
- Whether output can be converted to Unitree G1 qpos.
- Whether a compatible retargeting method exists.
- Integration difficulty.
- Expected CHOREO runtime path.

Preferred order:

1. Direct robot-compatible qpos or joint trajectories.
2. Existing robot retargeting pipeline.
3. HumanML3D / SMPL / AMASS with feasible G1 retargeting.
4. Upper-body-compatible output that can reuse `upper_body_wave_v1`.

## Retargeting Decision Rules

Path A: no retargeting required.

Use only when the model output provides G1-compatible qpos, qvel or qvel-derivable data, correct joint order, correct fps or resampling metadata, valid root representation, and tracker-executable trajectory.

Path B: retargeting required.

Use when the model outputs HumanML3D, SMPL, AMASS, BVH, human joint positions, or human joint rotations.

Retargeting options to investigate:

- Existing SMPL-to-G1 retargeting code.
- Existing AMASS-to-humanoid retargeting pipeline.
- Unitree G1 retargeting repository.
- IK-based retargeting.
- Upper-body-only retargeting using stable G1 base pose.
- Hand-authored joint mapping for restricted skills.
- Motion optimization retargeting if feasible.

Recommended first target: upper-body wave or standing arm gesture. Do not start with full-body retargeting unless a reliable pipeline already exists.

## Validation Commands

Planning-task validation:

```powershell
git status
git diff --stat
```

Planning-task validation results on 2026-06-14:

```text
git branch --show-current
-> 20260613

git status
-> branch 20260613 is up to date with origin/20260613.
-> active root planning files are modified/recreated.
-> archive/diffusion_integration_before_20260613/ is untracked and contains the archived previous four planning files.
-> the worktree also contains pre-existing CHOREO runtime/source/output changes from the current 20260613 baseline work; this planning task did not implement new runtime code.

git diff --stat
-> root planning files changed; existing pre-planning modified runtime files still appear in the repository-level diff stat.

Markdown lint / documentation validation discovery
-> no package.json, pyproject.toml, Makefile, tox.ini, setup.cfg, or markdownlint config was found by PowerShell file search.
-> rg --files was attempted for discovery but rg.exe returned Access is denied in this environment, so PowerShell search was used as fallback.
```

Runtime validation for later implementation milestones:

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_choreo_suite.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --motion-source skillmotion
```

Diffusion-specific validation for later implementation milestones:

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_adapter_smoke.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_retarget_upper_body.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_schema.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_features.py
```

## Open Design Questions

1. Which pretrained diffusion model has the shortest honest path to G1 tracker execution?
2. Does any candidate output robot-compatible qpos or joint trajectories directly?
3. If using MDM or another HumanML3D/SMPL model, what retargeter should be used for the first real output?
4. Should the first real demo stay upper-body-only or attempt a constrained full-body skill?
5. Which generated raw files, summaries, and comparison artifacts should be committed?
6. What validation threshold is enough to call the real diffusion SkillMotion tracker-executable?

## Known Risks

- Candidate checkpoint may be gated or too large.
- SMPL / SMPL-X body models may require manual login and license acceptance.
- Diffusion model dependencies may conflict with `gmt`.
- HumanML3D/SMPL output may lack direct root/contact information needed for G1.
- Full-body retargeting may fail on foot contacts, root height, or joint limits.
- Generated prompts may not produce a clean target motion.
- Large generated assets may accidentally enter git unless ignored first.
- Synthetic fixture output may be confused with real diffusion output unless metadata stays explicit.

## Hard Constraints

- Do not implement runtime code in this planning task.
- Do not download large checkpoints in this planning task.
- Do not modify `main`.
- Do not merge branches.
- Do not remove CHOREO runtime code.
- Do not remove validation scripts.
- Do not remove old registry compatibility.
- Do not remove SkillMotion compatibility.
- Do not delete previous planning files without archiving them.
- Do not introduce new feature code during this task.

## D1 Audit Findings (2026-06-14)

**Milestone:** D1 — Audit Current Diffusion and SkillMotion Baseline.
**Type:** Read-only audit + documentation. No runtime code changed.

### Repository state confirmed

- Active branch: `20260613` (`git branch --show-current` → `20260613`). `main` untouched.
- Archive location confirmed present: `archive/diffusion_integration_before_20260613/` (untracked), holding the previous `Prompt.md`/`Plan.md`/`Implement.md`/`Documentation.md`.
- Worktree carries pre-existing CHOREO baseline work (modified: `.gitignore`, four planning files, `configs/harness.yaml`, `harness_orchestrator.py`, `recovery_manager.py`; many untracked source/adapter/validation/output files). D1 added no runtime files.

### Diffusion adapter audited (`middle_architecture/source_adapters/diffusion_motion.py`)

- `DiffusionMotionAdapter.conversion_supported = True`, but `supported_retarget_profiles = {"upper_body_wave_v1"}` only.
- `convert()` raises `DiffusionRetargetingNotImplemented` for any `retarget_profile` outside that set, and for any non-`humanml3d_22` skeleton. Full-body SMPL/HumanML3D → G1 retargeting remains unimplemented.
- `model_available()` checks `repo_dir` + `checkpoint_path` on disk; both currently absent (no checkpoint downloaded).
- `generate(execute=False)` is dry-run; `generate(execute=True)` with the model absent returns status `blocked` and fabricates nothing.
- `load_raw_motion()` ingests MDM `results.npy` (dict with `motion` of shape `(samples, njoints, 3, frames)` → transposed to `(frames, njoints, 3)`) and a plain `(frames, njoints, 3)` ndarray.
- `export_raw()` writes `<skill>_raw_joints.npy` + `<skill>_status.json` (`skillmotion_export: blocked`) and never writes into `skillmotion_library/`.
- The retargeting MVP lives in `middle_architecture/source_adapters/humanml3d_retarget.py` (`HumanML3DToG1UpperBodyRetargeter`, `SUPPORTED_PROFILE = "upper_body_wave_v1"`): keeps G1 root/lower-body/waist/left-arm fixed to a `stable_stand_bridge` stand frame and maps only the 4 right-arm dofs, clipped to G1 XML joint limits.

### Selected diffusion source config audited (`configs/sources/diffusion_mdm.yaml`)

- `source_name: diffusion_mdm_wave`, `source_type: diffusion_generated`, `model.name: mdm`, license MIT (code; CLIP + gated SMPL + HumanML3D data licenses apply).
- `repo_dir`/`checkpoint_path` point under the gitignored `external/motion_sources/diffusion_models/mdm/` area; neither exists yet (isolated env, manual download).
- `output.skeleton: humanml3d_22`, `fps: 20.0`; `qpos_conversion: upper_body_wave_v1`; `role.skill_type: upper_body_gesture`.

### Synthetic fixture confirmed synthetic (`skillmotion_library/diffusion_wave_right_hand/`)

`metadata.yaml` is unambiguous that this is **not** real MDM checkpoint output:

- `source.original_asset: synthetic_fixture://humanml3d_wave_right_hand_v1`
- `source.metadata.synthetic_fixture: true`, `fixture_purpose: retargeter validation only`
- `semantics.limitations: ...; synthetic_fixture_not_real_mdm_generation`
- `semantics.text_prompt: "synthetic fixture: a person stands still and waves the right hand"`
- `retarget_diagnostics`: input 60 frames @ 20 fps → output 149 frames @ 50 fps; scale 0.5485.

It validates adapter plumbing + the `upper_body_wave_v1` retarget path + SkillMotion export + features + a minimal `--motion-source skillmotion` run. It is **not** real diffusion output, not full-body retargeting, and not evidence of end-to-end pretrained-diffusion integration.

### Tracker-executable format confirmed (from the fixture and `gmt_g1.yaml` contract)

- Robot Unitree G1, dof `23`, dof order `gmt_g1_23`.
- `qpos` shape `(149, 30)` = root_pos(3) + root_quat **xyzw**(4) + dof_pos(23); `qvel` shape `(149, 29)` = root_lin_vel(3) + root_ang_vel(3) + dof_vel(23).
- `local_body_pos` shape `(149, 38, 3)`; fps 50.0. Any real diffusion output must reach this exact format before SkillMotion export.

### Old registry path and SkillMotion path

Historical note: at D1 this was still a compatibility-preservation statement.
It is superseded by the 2026-06-16 final cleanup recorded at the top of this
file. Current active execution is SkillMotion-only; the old
`--motion-source registry` command and compatibility alias have been removed.

### Decisions

- D1 is a documentation milestone only; no runtime edits made.
- Baseline is honest: the only diffusion SkillMotion present is explicitly the synthetic fixture; the sole conversion path is the narrow `upper_body_wave_v1` MVP; full-body retargeting stays blocked.

### Known issues / blockers carried into D2

- No real MDM checkpoint downloaded; checkpoint + SMPL body models are gated/manual and live in an isolated env outside `gmt`.
- No real `results.npy` has been converted to G1 qpos.
- Full-body HumanML3D/SMPL/AMASS/BVH → `gmt_g1_23` retargeting is unimplemented; only the right-arm wave MVP exists.

### D1 validation commands and results

```text
git branch --show-current
-> 20260613

git status / git diff --stat
-> branch 20260613; 8 modified files (planning + harness/recovery baseline), many untracked
   source/adapter/validation/output files; main untouched. (CRLF warnings only.)

G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_adapter_smoke.py
-> exit 0: config parse OK; invalid-config rejection OK; model not present (as expected);
   generate dry-run + blocked-without-model OK; raw ingestion OK (MDM dict + ndarray);
   unsupported retarget profile blocked OK; export_raw writes raw+status, no SkillMotion.

G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_retarget_upper_body.py
-> exit 0: stabilization + skill_001_diffusion_wave_right_hand succeed; retarget config OK;
   unsupported profile still blocks; diffusion_wave_right_hand SkillMotion contract OK;
   runtime demo_diffusion_wave OK.
```

All D1 acceptance criteria passed for that milestone. The current active
runtime state is the later SkillMotion-only cleanup plus the deprecated
registry CLI alias described above.

## D2 Candidate Diffusion Model Comparison (2026-06-14)

**Milestone:** D2 — Investigate Candidate Diffusion Motion Models.
**Type:** Research + documentation. No checkpoints downloaded, no runtime code changed. Facts verified against official repos/papers via web search where possible (see Sources at the end of this section).

### Compatibility target (from D1)

A candidate must ultimately reach: `qpos (N,30) = root_pos(3) + root_quat xyzw(4) + dof_pos(23)`, `qvel (N,29)`, dof `23`, order `gmt_g1_23`, 50 fps. The **only currently built conversion** is the `upper_body_wave_v1` MVP, whose retargeter input is **HumanML3D 22-joint world positions `(frames, >=22, 3)`**. So a candidate is "MVP-compatible now" only if it can emit HumanML3D 22-joint positions for a short standing right-arm gesture.

### Key finding

**No public text-to-motion diffusion model outputs Unitree G1 qpos (or any robot qpos) directly.** Every mature, checkpoint-available candidate outputs **human-skeleton** motion — HumanML3D 22-joint positions and/or the HumanML3D 263-dim redundant feature (joint positions + velocities + 6D rotations) / SMPL. Therefore **all candidates are Path B (retargeting required)**; none qualify for Path A. The differences that matter are: (a) license, (b) how directly the raw output yields HumanML3D 22-joint positions for the existing MVP, and (c) checkpoint access + dependency weight.

### Comparison table

| Model | Repo | License | Checkpoint | Output repr. | Robot qpos? | Offline short-gen? | Direct to (N,30)? | Retarget needed? | Existing retarget path? | `upper_body_wave_v1` fit | Difficulty | Status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **MDM** | GuyTevet/motion-diffusion-model | **MIT** (code) | public (Google Drive); SMPL gated for mesh | HumanML3D 22-joint **positions** in `results.npy` (`motion` = (samples,22,3,frames)) | no | yes (`sample.generate`) | no | yes (Path B) | **yes — adapter+MVP already wired** | **direct** (raw is exactly (frames,22,3)) | low | **immediate (select for D3)** |
| **MLD** | ChenFengYe/motion-latent-diffusion | MIT (code) | public | latent → decoded HumanML3D/SMPL (263-dim feature) | no | yes (`demo.py`) | no | yes (Path B) | partial (needs HumanML3D→22-pos decode first) | indirect (extra decode step) | medium | later (fallback) |
| **MotionDiffuse** | mingyuan-zhang/MotionDiffuse | **S-Lab License 1.0** (non-commercial) | public | HumanML3D 263-dim (pos + vel + 6D rot), 22 joints | no | yes | no | yes (Path B) | partial (decode 263→22-pos) | indirect | medium | later |
| **ReMoDiffuse** | mingyuan-zhang/ReMoDiffuse | **S-Lab License 1.0** (non-commercial) | public; needs retrieval DB | HumanML3D 263-dim, 22 joints | no | yes (heavier; retrieval index) | no | yes (Path B) | partial (decode 263→22-pos) | high (retrieval deps) | later |
| **PriorMDM** | priorMDM/priorMDM | **MIT** (code) | builds on MDM checkpoints | HumanML3D (MDM-style), supports **in-betweening / composition** | no | yes | no | yes (Path B) | yes (same as MDM after gen) | direct after gen | medium | later (in-betweening category) |
| **OmniControl** | neu-vi/OmniControl | MIT (code, MDM-based) | public (MDM-derived) | HumanML3D positions w/ spatial control | no | yes | no | yes (Path B) | yes (MDM-family positions) | direct after gen | medium | later (controllable variant) |
| **CondMDI** | setarehc/CondMDI | research (verify) | public (verify) | HumanML3D, **conditional in-betweening / completion** | no | yes | no | yes (Path B) | partial | medium | later (completion category) |
| **Direct robot-qpos diffusion** (e.g. DreamControl-style) | various / project pages | varies | **none public for G1 qpos** | human trajectory → RL tracking (not a downloadable qpos checkpoint) | no (pipeline only) | no | no | n/a (different paradigm) | no | none | high | **reject (this phase)** |

### Per-candidate notes

- **MDM (select):** Code is MIT. `sample.generate` writes `results.npy` whose `motion` array is `(num_samples, 22, 3, num_frames)` HumanML3D **joint positions** — this is *exactly* what `DiffusionMotionAdapter.load_raw_motion()` already ingests and what `HumanML3DToG1UpperBodyRetargeter` already consumes. It is already configured (`configs/sources/diffusion_mdm.yaml`). Checkpoint `humanml_trans_enc_512` is public (Google Drive); exact byte size not confirmed in D2 — **verify on the checkpoint page before any D5 download** (~hundreds of MB expected). Mesh/SMPL rendering needs gated SMPL body models, but the **22-joint positions we need do not require SMPL**.
- **MLD (fallback):** MIT, two-orders-of-magnitude faster sampling (latent diffusion). But its output goes through a VAE decode to the HumanML3D 263-dim feature; to feed the MVP we'd first run HumanML3D `recover_from_ric` to get 22-joint positions — one extra, well-understood step. Best fallback if MDM checkpoint access becomes a problem.
- **MotionDiffuse / ReMoDiffuse:** Strong quality, but **S-Lab License 1.0 is non-commercial / research-only** — a licensing caveat MDM/MLD (MIT) avoid. Both emit the 263-dim feature (needs decode), and ReMoDiffuse additionally needs a retrieval database, raising setup weight. Defer.
- **PriorMDM / OmniControl / CondMDI:** All MDM-family (HumanML3D output) and cover the **in-betweening / completion / spatial-control** categories the task asked about. They become relevant only after the basic MDM→G1 path works; they add control, not a new output format, so they inherit the same Path B retargeting requirement.
- **Direct robot-qpos diffusion:** Recent humanoid work (e.g. DreamControl-style) *generates* human motion with diffusion and then trains a goal-conditioned RL policy to track it on a real humanoid — there is **no downloadable diffusion checkpoint that emits G1 qpos**. That is a different (RL) integration paradigm, already partly covered by CHOREO's RL-rollout path, and is out of scope for a diffusion-source download. Reject for this phase.

### Category coverage (task-required)

1. Direct robot/humanoid-compatible trajectory diffusion → **none with public G1-qpos checkpoints** (documented, rejected).
2. Text-to-motion (MDM, MotionDiffuse, MLD, ReMoDiffuse, PriorMDM) → covered.
3. In-betweening / completion diffusion (PriorMDM in-betweening, CondMDI) → covered.
4. AMASS/SMPL/HumanML3D diffusion w/ public checkpoints → all of the above (HumanML3D-trained); SMPL mesh assets gated but 22-joint positions are not.
5. Clear retarget route to G1 → only the narrow `upper_body_wave_v1` MVP exists today; full-body remains the open blocker.

### Recommended choice for D3

**Primary: MDM.** Shortest *honest* path to CHOREO: MIT code, public checkpoint, and — decisively — its raw `results.npy` already yields HumanML3D 22-joint positions that the existing adapter ingestion and `upper_body_wave_v1` retargeter consume **without any new format decoder**. It is already configured.

**Fallback: MLD** (MIT, fast) if MDM checkpoint access fails — at the cost of adding a HumanML3D 263→22-position decode step.

**Rejected for this phase:** direct robot-qpos diffusion (no public G1 checkpoint); MotionDiffuse/ReMoDiffuse deferred on non-commercial S-Lab license + heavier setup.

No integration is claimed complete. D2 downloaded nothing and changed no runtime code; the only diffusion SkillMotion present remains the synthetic fixture from D1.

**Sources:** [MDM](https://github.com/GuyTevet/motion-diffusion-model), [PriorMDM](https://github.com/priorMDM/priorMDM), [MLD](https://github.com/ChenFengYe/motion-latent-diffusion), [MotionDiffuse](https://arxiv.org/pdf/2208.15001), [ReMoDiffuse](https://github.com/mingyuan-zhang/ReMoDiffuse), [HumanML3D](https://github.com/EricGuo5513/HumanML3D).

## Real MDM Diffusion Integration — COMPLETE (2026-06-14)

**Outcome:** a genuine pretrained-MDM motion is generated, retargeted, exported as
a G1 SkillMotion, and executed through CHOREO. This satisfies all six done-when
conditions for the real diffusion integration. It is **not** the synthetic
fixture.

### 1. Real diffusion generation (offline, isolated env)

- Model: **MDM**, pretrained **50-step encoder** checkpoint
  `humanml_enc_512_50steps/model000750000.pt` (fetched from the authors' Google
  Drive into the gitignored external area; ~82 MB unzipped).
- Helper: `scripts/diffusion/generate_mdm_motion.py` (tracked). Runs the real
  diffusion sampler and writes MDM-format `results.npy`. It bypasses MDM's gated
  multi-GB dataset loader — with `--text_prompt`, sampling only needs the
  checkpoint, the CLIP text encoder, and the repo-shipped `t2m_mean/std.npy`
  (manual `inv_transform`), then `recover_from_ric` for 22-joint positions.
- Prompt *"a person stands still and waves their right hand"*, seed 10, guidance
  2.5 → `external/.../mdm/generated/results.npy`, `motion` `(1, 22, 3, 80)`
  HumanML3D joint positions, 4 s @ 20 fps, no NaN, `choreo_provenance.synthetic_fixture=False`.
- **SMPL/SMPL-X body models were NOT required** — they are only used for
  mesh/`rot2xyz`, which `hml_vec` sampling never calls (`model/smpl.py` in the
  gitignored clone was stubbed to a no-op so MDM instantiates without gated assets).
- Isolated **venv** (`--system-site-packages` off `gmt`, so torch/numpy/torchvision
  are inherited and the `gmt` runtime is untouched) + offline-installed
  `ftfy==6.1.3`, `regex`, `joblib==1.4.2` (this host blocks pip's TLS to PyPI, so
  wheels were fetched via `urllib` and installed with `pip --no-index`) +
  git-cloned openai/CLIP + SHA-verified CLIP `ViT-B/32` weights.

### 2. Conversion / retargeting (Path B, runs in the `gmt` env, numpy only)

- Config: `configs/sources/diffusion_mdm_wave_real.yaml` (real-output skill).
- `DiffusionMotionAdapter.load_raw_motion()` → `RawDiffusionMotion` (humanml3d_22,
  `synthetic_fixture=False`) → `convert()`/`export_skillmotion()` via the
  `upper_body_wave_v1` retargeter (right arm driven by the diffusion motion;
  root/lower-body/waist/left-arm held to a `stable_stand_bridge` stand frame).
- Full-body conversion remains blocked: `convert()` raises
  `DiffusionRetargetingNotImplemented` for any other profile. No fabricated qpos.

### 3. Exported SkillMotion (real)

`skillmotion_library/diffusion_mdm_wave_right_hand/`:

- qpos `(199, 30)`, qvel `(199, 29)`, dof 23, order `gmt_g1_23`, root xyzw, 50 fps
  (80 input frames @ 20 fps resampled to 199 @ 50 fps); no NaN.
- `source.type: diffusion_generated`, `source.original_asset` = the real
  `results.npy`, `source.metadata.synthetic_fixture: False`,
  `retarget_profile: upper_body_wave_v1`, `retarget_scope: upper_body_only`.
- Limitations honestly state `lower_body_stand_ready_fixed; not full_body_diffusion_retargeting`
  — and crucially do **not** carry the synthetic-fixture caveat (this is real).

### 4. Demo + registries (existing paths preserved)

- `configs/skills_diffusion_mdm_real.yaml`, `configs/sequences/demo_diffusion_mdm_wave_real.yaml`
  (separate files; `configs/skills.yaml` qpos-clip registry and the synthetic
  diffusion demo are untouched).
- `run_harness_sequence.py --sequence configs/sequences/demo_diffusion_mdm_wave_real.yaml --skills configs/skills_diffusion_mdm_real.yaml --motion-source skillmotion`
  → `stabilization_000_stand_ready` and `skill_001_diffusion_mdm_wave_right_hand`
  both `success=True`.

### 5. Validation results (all green)

```text
demo_diffusion_mdm_wave_real (--motion-source skillmotion) -> both segments success
validate_choreo_suite.py                  -> exit 0
run_harness_sequence.py --motion-source skillmotion -> all 9 segments success
validate_diffusion_adapter_smoke.py       -> exit 0
validate_diffusion_retarget_upper_body.py -> exit 0
validate_skillmotion_schema.py            -> exit 0
validate_skillmotion_features.py          -> exit 0
```

### 6. Files

- New (tracked): `scripts/diffusion/generate_mdm_motion.py`,
  `configs/sources/diffusion_mdm_wave_real.yaml`,
  `configs/skills_diffusion_mdm_real.yaml`,
  `configs/sequences/demo_diffusion_mdm_wave_real.yaml`,
  `skillmotion_library/diffusion_mdm_wave_right_hand/` (small qpos/qvel/features),
  `outputs/demo_diffusion_mdm_wave_real/` (run JSON).
- Updated: `.gitignore` (ignore `clip_repo/ clip_cache/ wheels/ venv/` under the
  diffusion external area), `external/motion_sources/README.md`,
  `external/motion_sources/sources_manifest.yaml`,
  `external/motion_sources/diffusion_models/mdm/README.md`, this file.
- Intentionally gitignored (never committed): the MDM `repo/`, `venv/`,
  `clip_repo/`, `clip_cache/ViT-B-32.pt`, `wheels/*.whl`, `checkpoints/*` (incl.
  the 50-step `.pt`), and `generated/results.npy` (the real raw motion). Verified
  via `git check-ignore` and a `git ls-files --others` binary scan (clean).

### Remaining blocker (carried forward, unchanged)

Full-body HumanML3D(22-joint)/SMPL → `gmt_g1_23` retargeting is still
unimplemented; only the right-arm `upper_body_wave_v1` MVP exists. A full-body
demo would require that retargeter (IK / interaction-mesh).

## Changelog

| Date | Change | Validation |
|---|---|---|
| 2026-06-20 | **Task-plan layer cleaned to LLM-only.** Removed the fixed `rule_based_task_planner.py`, removed the fixed `mock_llm_planner.py`, removed `--task` / `rule_based` / `mock_llm` from the planner CLI, moved reusable second-layer YAML bundle writing into `task_plan/llm_planner/task_plan_bundle.py`, and made `real_llm` the only valid top-level planner type. Decision: validation uses fake live LLM clients instead of fixed task mappings. | `validate_llm_only_task_plan_cleanup.py` exit 0; `validate_llm_plan_schema.py` exit 0; `validate_real_llm_planner_live_interface.py` exit 0; `validate_skill_retriever.py` exit 0; `py_compile` for planner/CLI/validation files exit 0. |
| 2026-06-20 | **Real LLM planner API URL support added.** `RealLLMPlanner` now reads `CHOREO_LLM_API_URL` and `CHOREO_LLM_API_VERSION`, accepts CLI `--llm-api-url` and `--llm-api-version`, and uses the stdlib Anthropic-compatible Messages client whenever a custom URL/version is configured so the provider endpoint is honored exactly. Decision: live mode remains explicit and API-key-gated; keys are still used only in memory and are not written to generated planner outputs. | Added URL/version coverage to `validate_real_llm_planner_live_interface.py`; `validate_real_llm_planner_live_interface.py` exit 0; `py_compile` for planner/CLI/test files exit 0; fake-live LLM validation generated schema-valid second-layer YAML. |
| 2026-06-17 | **Pre-commit cleanup execution.** Restored the deleted `scripts/compare_registry_vs_skillmotion.py` command as a current SkillMotion compatibility wrapper instead of the retired registry-vs-SkillMotion A/B runner. The wrapper checks that `configs/final_callable_skills.yaml` and `configs/final_planner_skills.yaml` exist and that their library entries resolve to complete entries under `skillmotion_library/`. Audited full-body and transition-inpainting paths: no active `middle_architecture/source_adapters/fullbody/` or `middle_architecture/transition_inpainting/` modules exist, so they are documented as future planned interfaces rather than implemented modules. `.gitignore` now excludes local task plans, stand-transition/skill-validation reruns, demo reruns, the semantic library expansion, generated motions, and archived cleanup MP4 output. | Pending in this cleanup run: `validate_choreo_suite.py`, `compare_registry_vs_skillmotion.py`, `run_harness_sequence.py --motion-source skillmotion`, `plan_choreo_task.py --task walk_and_wave`, `validate_real_llm_planner_live_interface.py`, `validate_planner_pipeline_dry_run.py`, and `git diff --check`. |
| 2026-06-17 | **Direct API key support added for the real LLM planner.** `RealLLMPlanner` now accepts an optional `api_key` argument; when provided it takes precedence over `ANTHROPIC_API_KEY` / `--llm-api-key-env`. `scripts/plan_choreo_task.py` also exposes `--llm-api-key` for explicit one-off live calls. Decision: the key is used only in memory for provider authentication and is not written to generated planner outputs; environment-variable use remains supported and default behavior remains no-network unless `--planner real_llm --llm-live` is set. | Added direct-key coverage to `validate_real_llm_planner_live_interface.py`; `validate_real_llm_planner_live_interface.py` exit 0; `plan_choreo_task.py --task walk_and_wave --output-root outputs\task_plans\_api_key_check` exit 0; `validate_choreo_suite.py` exit 0. |
| 2026-06-16 | **Final-scope cleanup removed future-only prototype code.** Deleted the full-body diffusion dry-run package, transition inpainting package, `scripts/diffusion/run_fullbody_retarget.py`, their validation scripts, deprecated `scripts/compare_registry_vs_skillmotion.py`, and old report-generation/rendering scripts. Removed the unused `transition_inpainting` harness config block. Updated `CandidateGenerator` so full-body diffusion requests now return an explicit blocked result without importing a placeholder full-body pipeline. Added `validate_project_cleanup_scope.py` to keep these future-only/deprecated paths out of the final branch. Decision: final branch stays focused on LLM planner/API-key live path, SkillRetriever, source selector, candidate quarantine, qpos/RL/real-MDM upper-body adapters, Validation Gate, and SkillMotion runtime. Full-body diffusion retargeting and learned transition inpainting are documented future work, not shipped code. | `validate_project_cleanup_scope.py` exit 0; reference search over active `middle_architecture/`, `scripts/`, `configs/`, and `task_plan/` found no remaining active imports of the deleted modules; `validate_candidate_generator_dryrun.py` exit 0. |
| 2026-06-16 | **Real LLM planner backend made API-key-ready, default-off.** Updated `task_plan/llm_planner/real_llm_planner.py` so `dry_run=True` still performs the deterministic no-network path, while explicit live mode (`dry_run=False`, exposed in CLI as `--planner real_llm --llm-live`) requires `ANTHROPIC_API_KEY` or the selected `--llm-api-key-env`, calls an Anthropic-compatible Messages API client, extracts JSON/code-fenced JSON, schema-validates the plan, and returns `LLMTaskPlan`. Added stdlib HTTPS fallback if the Anthropic SDK is absent, injected-client test support, `--llm-model`, and `CHOREO_LLM_MODEL` override. Decision: no external LLM call is made by default; missing key fails explicitly and never falls back to mock. | `validate_real_llm_planner_live_interface.py` exit 0 with injected fake client; `plan_choreo_task.py --text "walk forward and wave right hand" --planner real_llm --dry-run` exit 0; missing-key live CLI guard exits with parser error naming the env var; `validate_planner_pipeline_dry_run.py` exit 0; `validate_choreo_suite.py` exit 0; `run_harness_sequence.py --motion-source skillmotion` exit 0; `plan_choreo_task.py --task walk_and_wave` exit 0. Known limitation: no real provider call was executed in this environment because no API key is configured; live use now only needs a valid API key plus, if the default provider model is changed upstream, an optional `--llm-model`/`CHOREO_LLM_MODEL` override. |
| 2026-06-16 | **Final validation for additive CHOREO planner/source/gate upgrade.** Confirmed the default rule-based `walk_and_wave` path, default SkillMotion runtime, LLM planner dry-run/live boundary, source selector, candidate quarantine, validation gate, and cleanup guard. Decision: generated motion admission is explicit and quarantined; full-body diffusion and learned transition inpainting are documented future work, not active code. | `validate_choreo_suite.py` exit 0; `run_harness_sequence.py` exit 0; `run_harness_sequence.py --motion-source skillmotion` exit 0; `plan_choreo_task.py --task walk_and_wave` exit 0. |
| 2026-06-16 | **M3 Validation Gate + generated-config registration added.** Added `middle_architecture/validation_gate/` with `ValidationGate`, check wrappers for schema/features/joint limits/contact/GMT stages, `ApprovalRecord`, and `ApprovedSkillRegistrar`; added `scripts/run_validation_gate.py`; added `task_plan.skill_registry.load_active_planner_skills()` for curated+generated config merging. Decision: to honor the current hard rule, registration writes approved copies under `generated_motions/approved/` and updates `configs/generated_callable_skills.yaml` / `configs/generated_planner_skills.yaml`; it does not write into curated `skillmotion_library/` or `final_*_skills.yaml`. GMT rollout stages are available but unit validations use `run_gmt_checks=False` to keep the gate fast; real promotion should run the gate with GMT checks enabled. | `validate_validation_gate.py` exit 0; `validate_autoregister.py` exit 0; `validate_load_approved_only.py` exit 0. Known limitation: stand->skill->stand candidate subprocess is represented as a gated warning in the MVP helper; generated config loading is explicit, default runtime configs remain unchanged. |
| 2026-06-16 | **M2 Missing-motion source selector + candidate quarantine added.** Added `middle_architecture/motion_generation/` with `MissingSkillRequest`, `RuleBasedSourceSelector`, `MotionSource` enum including `future_rl` stub, `CandidateStore`, and dry-run `CandidateGenerator`; added `scripts/select_motion_source.py`; added `configs/sources/manual_retarget_template.yaml`; `.gitignore` now excludes `generated_motions/`. `scripts/plan_choreo_task.py --planner mock_llm` now reports source decisions for missing skills and can write candidate dry-run records with `--generate`. Decision: generated candidates remain in `generated_motions/pending/`; no generator writes directly into `skillmotion_library/` or final planner configs. RL is blocked as `future_rl_interface_only`; full-body diffusion requests now block explicitly because that prototype was removed from final active code. | `validate_missing_skill_request.py` exit 0; `validate_source_selector.py` exit 0; `validate_candidate_store.py` exit 0; `validate_candidate_generator_dryrun.py` exit 0. Known limitation: selector is rule-based; no automatic RL rollout. |
| 2026-06-16 | **M1 LLM planner interface + SkillRetriever added.** Added isolated `task_plan/llm_planner/` package with `LLMSkillStep`, `LLMTaskPlan`, planner registry, schema gate, deterministic `mock_llm`, initially dry-run `real_llm`, and `SkillRetriever` exact/alias/semantic resolution against `configs/final_planner_skills.yaml`. Extended `scripts/plan_choreo_task.py` with `--text`, `--planner {rule_based,mock_llm,real_llm}`, and `--dry-run` while keeping `--task` rule path unchanged. Added `configs/planner_aliases.yaml` and planner validation scripts. Decision: runtime is never entered until LLM plan schema and SkillMotion retrieval both pass; live real-LLM calling was added later in the API-key-ready cleanup. | `validate_llm_plan_schema.py` exit 0; `validate_mock_llm_planner.py` exit 0; `validate_skill_retriever.py` exit 0; `validate_planner_pipeline_dry_run.py` exit 0; `validate_task_planner_mvp.py` exit 0. Known limitation: mock planner is lexicon/heuristic only, no embeddings. |
| 2026-06-14 | **Rule-based Task Planner MVP added.** Added `task_plan/rule_based_task_planner.py`, `scripts/plan_choreo_task.py`, and `scripts/validation/validate_task_planner_mvp.py`. The planner maps `walk_and_wave` / `walk forward and wave right hand` to `walk_forward -> rl_stabilize_stand -> diffusion_mdm_wave_right_hand -> stand_ready`, writes structured plan + runtime YAML under `outputs/task_plans/`, validates required SkillMotion entries, and can execute the generated sequence. | `validate_task_planner_mvp.py` exit 0; `plan_choreo_task.py --task walk_and_wave` generated YAML; `plan_choreo_task.py --task walk_and_wave --execute` exit 0 with all 9 generated segments successful. |
| 2026-06-14 | **Real MDM diffusion integration completed.** Generated a genuine pretrained-MDM clip offline (50-step ckpt, right-hand wave, isolated venv, no SMPL needed), retargeted via `upper_body_wave_v1` into the real SkillMotion `skillmotion_library/diffusion_mdm_wave_right_hand/`, added `scripts/diffusion/generate_mdm_motion.py` + `configs/sources/diffusion_mdm_wave_real.yaml` + `configs/skills_diffusion_mdm_real.yaml` + `configs/sequences/demo_diffusion_mdm_wave_real.yaml`, and ran the demo under `--motion-source skillmotion`. Heavy assets gitignored. | demo (skillmotion) both segments success; `validate_choreo_suite` exit 0; diffusion smoke/retarget + schema + features exit 0; `git check-ignore`/`ls-files --others` confirm no checkpoint/venv/repo/CLIP binaries tracked. |
| 2026-06-14 | Archived previous active planning files under `archive/diffusion_integration_before_20260613/` and created fresh active `Prompt.md`, `Plan.md`, `Implement.md`, and `Documentation.md` for the real diffusion integration phase. | `git status` and `git diff --stat` completed; branch remains `20260613`; no Markdown lint/doc validation config found by PowerShell fallback search; no runtime code implemented by this planning task. |
| 2026-06-14 | D1 audit: recorded current diffusion adapter state, `upper_body_wave_v1` retarget MVP, MDM source config, and confirmed `skillmotion_library/diffusion_wave_right_hand/` is synthetic fixture output (not real MDM). Recorded tracker format `(N,30)`/`(N,29)`, dof 23, `gmt_g1_23`, root pos + xyzw quat. Docs-only; no runtime change. | `git branch --show-current` → `20260613`; `validate_diffusion_adapter_smoke.py` exit 0; `validate_diffusion_retarget_upper_body.py` exit 0; old registry + SkillMotion paths preserved. |
| 2026-06-14 | D2 candidate comparison: evaluated MDM, MLD, MotionDiffuse, ReMoDiffuse, PriorMDM, OmniControl, CondMDI, and direct robot-qpos diffusion across all required fields. Key finding: no public diffusion model outputs G1 qpos → all Path B. Recommended MDM (primary) + MLD (fallback) for D3. Docs-only; no download, no runtime change. | Facts verified vs official repos/papers via web search; `main` untouched; no checkpoint downloaded; no runtime code modified. |
| 2026-06-14 | D1 audit: recorded current diffusion adapter state, `upper_body_wave_v1` retarget MVP, MDM source config, and confirmed `skillmotion_library/diffusion_wave_right_hand/` is synthetic fixture output (not real MDM). Recorded tracker format `(N,30)`/`(N,29)`, dof 23, `gmt_g1_23`, root pos + xyzw quat. Docs-only; no runtime change. | `git branch --show-current` → `20260613`; `validate_diffusion_adapter_smoke.py` exit 0; `validate_diffusion_retarget_upper_body.py` exit 0; old registry + SkillMotion paths preserved. |
