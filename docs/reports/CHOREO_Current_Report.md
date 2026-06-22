# CHOREO Current Report

Generated: 2026-06-14  
Repository: `G:\Code\Python\HumaSkill`  
Branch inspected: `20260613`

## 1. Executive Summary

CHOREO is currently a SkillMotion-centered runtime upgrade for HumaSkill. The
active runtime does not execute legacy qpos registry assets directly. Instead,
qpos clips, RL rollouts, and diffusion outputs must be imported or generated
into tracker-compatible SkillMotion entries before GMT execution.

The latest project state includes a narrow rule-based top-level planner MVP,
frozen planner-to-runtime interface contracts, multi-source SkillMotion support,
TrackerAdapter/GMT execution, tracker-aware transitions, execution monitoring,
and recovery policy scaffolding. The `walk_and_wave` planner demo produces:

```text
walk_forward -> rl_stabilize_stand -> diffusion_mdm_wave_right_hand -> stand_ready
```

That sequence covers qpos clip, RL rollout, and real MDM diffusion SkillMotion
entries. The planner is not LLM-based, does not claim general language
understanding, and emits skill-level plans only.

## 2. Current Branch and Git State

Initial audit commands run for this report:

```bash
git status
git diff --stat
```

Observed state:

- Current branch: `20260613`.
- Branch relation: up to date with `origin/20260613`.
- The worktree is dirty with many existing CHOREO changes, deleted web/GitHub
  Pages files, generated output updates, and untracked CHOREO files.
- No commit or push was performed for this report.
- No `main` checkout or modification was performed.

Tracked diff summary from the initial audit:

```text
44 files changed, 1953 insertions(+), 3798 deletions(-)
```

Important untracked current artifacts include:

- `CHOREO_Interface_Contract.md`
- `CHOREO_Project_Summary.md`
- `CHOREO_Report.md`
- `configs/sources/`
- `middle_architecture/motion_resolver.py`
- `middle_architecture/source_adapters/diffusion_motion.py`
- `middle_architecture/source_adapters/diffusion_formats.py`
- `middle_architecture/source_adapters/diffusion_parsers.py`
- `middle_architecture/source_adapters/diffusion_retarget_registry.py`
- `middle_architecture/source_adapters/humanml3d_retarget.py`
- `middle_architecture/source_adapters/robot_motion_normalizer.py`
- `middle_architecture/source_adapters/rl_policy_rollout.py`
- `scripts/plan_choreo_task.py`
- `scripts/validation/validate_task_planner_mvp.py`
- `skillmotion_library/diffusion_mdm_wave_right_hand/`
- `skillmotion_library/diffusion_wave_right_hand/`
- `skillmotion_library/rl_stabilize_stand/`
- `outputs/task_plans/`
- `outputs/choreo_report/`

## 3. Overall Project Goal

The project goal is to upgrade HumaSkill from fixed qpos-clip sequence
execution into a motion-source-agnostic robot skill runtime for Unitree G1.
Every executable motion must converge into a validated SkillMotion entry with:

- robot: `g1`
- DOF: `23`
- DOF order: `gmt_g1_23`
- `qpos`: `(N, 30)` = root position `(3)` + root quaternion `xyzw` `(4)` + DOF positions `(23)`
- `qvel`: `(N, 29)` = root linear velocity `(3)` + root angular velocity `(3)` + DOF velocities `(23)`

The runtime then composes SkillMotion entries through matching, transitions,
TrackerAdapter/GMT execution, monitoring, recovery policy, and report outputs.

## 4. Current System Architecture

```mermaid
flowchart TD
    T["Task / instruction"] --> P["Rule-based Task Planner MVP"]
    P --> SPEC["Structured Skill Spec / StructuredTaskPlan"]
    SPEC --> YAML["Runtime YAML bundle: sequence, skills, transitions, harness"]
    YAML --> LOOKUP["SkillMotion lookup / resolver"]
    LOOKUP --> LIB["SkillMotion Library"]
    LIB --> EM["Entry Matching"]
    EM --> TP["Tracker-aware Transition Planning"]
    TP --> TA["TrackerAdapter"]
    TA --> GMT["GMTTrackingRunner"]
    GMT --> MJ["MuJoCo Execution"]

    MJ --> MON["Execution Monitor"]
    MON --> REC["Recovery Manager"]
    REC --> RE["Re-entry / Resume when explicitly enabled"]
    RE --> EM

    MJ --> LOG["Reports / Logs"]
    MON --> LOG
    REC --> LOG

    S1["qpos Clips"] --> A1["QposClipAdapter"]
    S2["RL Rollout"] --> A2["RLPolicyRolloutAdapter"]
    S3["Real MDM Diffusion Output"] --> A3["DiffusionMotionAdapter"]
    S3 --> R1["HumanML3D Retargeter upper_body_wave_v1"]
    S4["Synthetic HumanML3D Fixture"] --> A3
    S4 --> R1
    S5["Future Teleop / Future Sources"] --> A4["Future SourceAdapters"]

    A1 --> SM["SkillMotion Export"]
    A2 --> SM
    A3 --> SM
    R1 --> SM
    A4 --> SM
    SM --> LIB

    OLD["Deprecated Registry CLI Alias"] -. "resolves through SkillMotion" .-> LOOKUP
```

The same architecture is now reflected in `docs/choreo_architecture.mmd` and the
embedded diagram in `CHOREO_Project_Summary.md`.

## 5. Completed Modules

Current completed modules visible in the worktree:

- SkillMotion schema, loader, saver, feature arrays, metadata validation, and library adapter.
- Qpos clip offline import through `QposClipAdapter`.
- RL rollout export through `RLPolicyRolloutAdapter`.
- Diffusion source ingestion through `DiffusionMotionAdapter`.
- HumanML3D-to-G1 upper-body retargeting via `upper_body_wave_v1`.
- `SkillMotionResolver` preflight availability checks.
- Rule-based top-level task planner and generated runtime YAML bundle.
- `TrackerSpec` and `GMTTrackerAdapter` wrapper around GMT.
- Pose-search/static matching.
- Tracker-aware transition planner and transition builder.
- Execution monitor.
- Recovery manager with log-only default and gated executable recovery design.
- A/B compatibility comparison for deprecated `--motion-source registry` alias vs explicit SkillMotion path.
- Report generation outputs under `outputs/choreo_report/`.

## 6. Top-level Task Planner Status

Implementation files:

- `task_plan/rule_based_task_planner.py`
- `scripts/plan_choreo_task.py`
- `scripts/validation/validate_task_planner_mvp.py`

Supported inputs:

- `walk_and_wave`
- `walk forward and wave right hand`
- `wave_right_hand`
- `walk_then_stand`

For `walk_and_wave`, the planner emits:

```text
walk_forward -> rl_stabilize_stand -> diffusion_mdm_wave_right_hand -> stand_ready
```

Planner outputs are written under `outputs/task_plans/<task_id>/`:

- `structured_plan.yaml`
- `sequence.yaml`
- `skills.yaml`
- `transitions.yaml`
- `harness.yaml`

Current generated run evidence:

```json
{
  "task_id": "walk_and_wave",
  "success": true,
  "num_segments": 9,
  "failed_segments": []
}
```

Planner limitations:

- Rule-based only.
- No external LLM API.
- No arbitrary natural language planning.
- No qpos/qvel generation.
- Unsupported tasks fail instead of being guessed.

## 7. Structured Skill Spec and Interface Contract Status

`CHOREO_Interface_Contract.md` now freezes the current planner-to-runtime
contracts. The stable future LLM insertion boundary is:

```text
natural language -> Structured Skill Spec / StructuredTaskPlan only
```

Everything below that boundary must still flow through:

- runtime YAML converter
- SkillMotion resolver
- SkillMotion library loader
- TrackerAdapter
- execution monitor
- RecoveryManager policy
- pre-execution validation

The contract document distinguishes runtime-used fields from metadata-only
fields for planner output, skill specs, runtime YAML, SkillMotion metadata,
tracker adapter inputs/outputs, monitor/recovery policy, and validation.

## 8. Multi-source Motion Support

### qpos clip

Legacy qpos/GMT clips remain supported as offline source assets. They are
converted into SkillMotion through `configs/sources/qpos_clip_import.yaml` and
`scripts/convert_qpos_clips_to_skillmotion.py`. They are not directly executed
through the old in-runtime qpos registry path.

Current qpos-derived library entries include:

- `walk_forward`
- `kick_leg`
- `crouch_down`
- `stand_up`
- `stable_stand_bridge`
- `crouchwalk_bridge`

### RL rollout

RL rollout support is implemented as an offline SkillMotion source path.
`rl_stabilize_stand` is present as a SkillMotion entry from the GMT policy
rollout route and is also marked as a safe re-entry candidate:

```text
source=rl_rollout
role=stabilization
recovery_tag=safe_reentry
qpos=[199, 30]
qvel=[199, 29]
```

### Real MDM diffusion upper-body motion

The real MDM integration exports:

- `skillmotion_library/diffusion_mdm_wave_right_hand/`
- source type: `diffusion_generated`
- source model: MDM
- raw skeleton: `humanml3d_22`
- retarget profile: `upper_body_wave_v1`
- retarget scope: upper body only
- controlled joints:
  - `right_shoulder_pitch_joint`
  - `right_shoulder_roll_joint`
  - `right_shoulder_yaw_joint`
  - `right_elbow_joint`

The real demo sequence contains one skill:

```yaml
task_id: demo_diffusion_mdm_wave_real
sequence:
  - skill: diffusion_mdm_wave_right_hand
```

Recorded run summary:

```json
{
  "task_id": "demo_diffusion_mdm_wave_real",
  "success": true,
  "num_segments": 2,
  "failed_segments": []
}
```

### Synthetic diffusion fixture

`skillmotion_library/diffusion_wave_right_hand/` remains a synthetic HumanML3D
fixture for adapter and retargeter validation. It must not be described as real
MDM output. It validates the source-adapter and restricted retargeting path.

## 9. SkillMotion Library Status

Current library entries observed:

| Entry | Source | Role | Recovery tag | Frames | qpos | qvel |
| --- | --- | --- | --- | ---: | --- | --- |
| `walk_forward` | `qpos_clip` | `locomotion` | `normal` | 1173 | `[1173, 30]` | `[1173, 29]` |
| `kick_leg` | `qpos_clip` | `locomotion` | `dynamic` | 200 | `[200, 30]` | `[200, 29]` |
| `crouch_down` | `qpos_clip` | `locomotion` | `normal` | 304 | `[304, 30]` | `[304, 29]` |
| `stand_up` | `qpos_clip` | `stabilization` | `normal` | 222 | `[222, 30]` | `[222, 29]` |
| `stable_stand_bridge` | `qpos_clip` | `stabilization` | `safe_reentry` | 222 | `[222, 30]` | `[222, 29]` |
| `crouchwalk_bridge` | `qpos_clip` | `stabilization` | `normal` | 227 | `[227, 30]` | `[227, 29]` |
| `rl_stabilize_stand` | `rl_rollout` | `stabilization` | `safe_reentry` | 199 | `[199, 30]` | `[199, 29]` |
| `diffusion_wave_right_hand` | `diffusion_generated` | `upper_body_gesture` | `normal` | 149 | `[149, 30]` | `[149, 29]` |
| `diffusion_mdm_wave_right_hand` | `diffusion_generated` | `upper_body_gesture` | `normal` | 199 | `[199, 30]` | `[199, 29]` |

Each SkillMotion entry contains metadata, qpos, qvel, features, tracker audit,
and optional local body positions.

## 10. TrackerAdapter / GMT Execution Status

Execution still uses GMT as the first backend:

- tracker config: `configs/trackers/gmt_g1.yaml`
- adapter: `low_level_execution/tracker_adapter.py`
- runner: `low_level_execution/gmt_tracking_runner.py`

The tracker contract remains:

- robot: `g1`
- DOF: `23`
- control frequency: `50.0`
- reference type: `kinematic_reference_frames`
- action type: `joint_position_target`
- action dimension: `23`
- joint order: `gmt_g1_23`

`GMTTrackerAdapter` wraps the runner behind `CanonicalReference` and
`CanonicalRobotState` without modifying GMT internals.

## 11. Tracker-aware Transition Planning Status

Transition composition is implemented through:

- `middle_architecture/matcher.py`
- `middle_architecture/transition_registry.py`
- `middle_architecture/transition_planner.py`
- `middle_architecture/transition_builder.py`
- `middle_architecture/reference_ops.py`

Capabilities:

- static or pose-search skill entry matching;
- bridge transitions through `stable_stand_bridge`;
- short Hermite interpolation;
- live-state bridge skip decisions when stand-ready gates pass;
- root/dof reanchoring;
- transition metrics, including seam velocity, jerk, root jump, and phase compatibility.

The `walk_and_wave` generated task uses a bridge from walking into RL stand
stabilization and Hermite interpolation around the MDM wave.

## 12. Recovery-aware Execution Status

Execution monitoring is enabled in `configs/harness.yaml`. The monitor records:

- fall detection;
- low success margin warnings;
- excessive tilt warnings;
- high tracking error warnings;
- seam velocity warnings.

Recovery policy is conservative by default:

```yaml
execution_monitor:
  recovery:
    executable: false
```

With executable recovery disabled, `RecoveryManager` writes structured log-only
recommendations. Dedicated validation configs can test executable recovery, but
the default runtime path does not silently insert recovery skills.

Preferred safe re-entry candidates include:

- `rl_stabilize_stand`
- `stable_stand_bridge`

## 13. Evaluation and Visualization Status

Runtime outputs include:

- per-segment `result.json`
- `execution_log.json`
- `run_summary.json`
- `summary_metrics.json`
- `recovery_events.json`

Report outputs observed under `outputs/choreo_report/`:

- `summary.json`
- `segment_table.csv`
- `transition_table.csv`
- `recovery_events.json`
- contact-sheet images under `outputs/choreo_report/visuals/`

Recorded aggregate report status:

```json
{
  "task_id": "demo_walk_kick_crouch_stand",
  "skillmotion_runtime": {
    "success": true,
    "num_segments": 9
  },
  "rl_demo": {
    "available": true,
    "success": true
  }
}
```

Known report warning:

```text
skill_003_crouch_down low_success_margin = 0.28127901554107665
threshold = 0.3
```

The warning is recorded as a known baseline warning and does not indicate a
failed runtime segment.

## 14. Real MDM Diffusion Integration Status

Real MDM integration is partially complete in an honest, narrow form:

- MDM is selected as the first real diffusion source.
- A real pretrained MDM output was generated outside the main runtime.
- The raw output is HumanML3D 22-joint positions, not Unitree G1 qpos.
- `DiffusionMotionAdapter` ingests the output through format detection,
  parser selection, and a canonical motion object before conversion.
- `HumanML3DToG1UpperBodyRetargeter` maps only the upper-body right-hand wave
  profile to G1.
- The exported SkillMotion is `diffusion_mdm_wave_right_hand`.
- Runtime validation artifacts show the real MDM demo runs successfully through
  `--motion-source skillmotion`.

The adapter layer is now generalized beyond MDM:

- `DiffusionMotionFormatDetector` detects `human_joints`,
  `smpl_or_body_params`, `robot_qpos`, `robot_joint_targets`,
  `robot_actions_or_commands`, and `unknown`.
- `diffusion_parsers.py` converts supported raw files into
  `CanonicalHumanMotion` or `CanonicalRobotMotion`.
- `RetargeterRegistry` sends HumanML3D outputs only to supported retarget
  profiles; currently that is still `upper_body_wave_v1`.
- `RobotMotionNormalizer` can normalize direct G1 qpos diffusion output when
  qpos shape, fps, robot name, joint order, root quaternion, finite values,
  XML joint limits, and qvel/potential qvel derivation are valid.
- Blocked attempts write explicit `DiffusionConversionStatus` records such as
  `blocked_unknown_format`, `blocked_missing_required_fields`, and
  `blocked_retarget_not_implemented`.

This is not full-body diffusion-to-G1 support. Root, lower body, waist, and left
arm remain fixed to a stand-ready base pose. Unsupported profiles must remain
blocked with explicit errors until a real full-body retargeting path exists.
Direct robot-qpos diffusion support is adapter/normalizer-level support only;
new robot-qpos SkillMotions must still pass tracker-level validation before
planner exposure.

External MDM local artifacts currently exist under
`external/motion_sources/diffusion_models/mdm/`, including repo/checkpoint/CLIP
cache/venv/generated content. `.gitignore` covers these heavy folders, but
upload hygiene should be checked before staging.

## 15. Validation Results

Latest validation run for the general `DiffusionMotionAdapter` refactor
(2026-06-15, GMT environment Python):

```bash
G:\App\Miniconda\envs\gmt\python.exe -m py_compile middle_architecture\source_adapters\diffusion_formats.py middle_architecture\source_adapters\diffusion_parsers.py middle_architecture\source_adapters\diffusion_retarget_registry.py middle_architecture\source_adapters\robot_motion_normalizer.py middle_architecture\source_adapters\diffusion_motion.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_adapter_smoke.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_retarget_upper_body.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_schema.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_features.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_choreo_suite.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_task_planner_mvp.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_callable_skill_configs.py
G:\App\Miniconda\envs\gmt\python.exe scripts\plan_choreo_task.py --task walk_and_wave
G:\App\Miniconda\envs\gmt\python.exe scripts\generate_choreo_report.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --sequence configs\sequences\demo_diffusion_mdm_wave_real.yaml --skills configs\skills_diffusion_mdm_real.yaml --motion-source skillmotion
G:\App\Miniconda\envs\gmt\python.exe scripts\compare_registry_vs_skillmotion.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --motion-source skillmotion
G:\App\Miniconda\envs\gmt\python.exe scripts\plan_choreo_task.py --task walk_and_wave --execute
```

All commands exited 0.

Runtime validation highlights:

- default `demo_walk_kick_crouch_stand`: success true, 9 segments, no failed segments.
- synthetic diffusion demo: success true, 2 segments, no failed segments.
- real MDM diffusion demo: success true, 2 segments, no failed segments.
- `walk_and_wave --execute`: success true, 9 generated segments, no failed segments.
- registry compatibility alias versus explicit SkillMotion comparison: passed.

A/B compatibility status:

```json
{
  "mode": "registry_alias_vs_skillmotion",
  "registry_alias_resolves_through_skillmotion": true,
  "registry_alias_success": true,
  "skillmotion_success": true,
  "segment_ids_match": true,
  "all_rows_pass": true
}
```

Important interpretation: this validates the deprecated `--motion-source
registry` CLI alias, not a restored old qpos registry runtime.

## 16. Current Demo Commands

Planning only:

```bash
python scripts/plan_choreo_task.py --task walk_and_wave
```

Planning plus execution:

```bash
python scripts/plan_choreo_task.py --task walk_and_wave --execute
```

Default SkillMotion runtime:

```bash
python scripts/run_harness_sequence.py --motion-source skillmotion
```

Real MDM diffusion demo:

```bash
python scripts/run_harness_sequence.py --sequence configs/sequences/demo_diffusion_mdm_wave_real.yaml --skills configs/skills_diffusion_mdm_real.yaml --motion-source skillmotion
```

Validation:

```bash
python scripts/validation/validate_choreo_suite.py
python scripts/compare_registry_vs_skillmotion.py
python scripts/validation/validate_task_planner_mvp.py
```

On this Windows machine, the GMT conda environment Python has been the reliable
interpreter for runtime commands:

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_choreo_suite.py
```

## 17. Known Limitations

- The current planner is rule-based, not LLM-based.
- LLM planner integration is future work.
- The planner does not support arbitrary natural language tasks.
- Planner outputs are skill-level plans, not qpos, qvel, or tracker actions.
- Real MDM diffusion integration is upper-body right-hand wave only.
- Full-body HumanML3D/SMPL/AMASS/BVH-to-G1 retargeting is not complete.
- The synthetic diffusion fixture remains validation-only.
- `--motion-source registry` is a deprecated compatibility alias that resolves
  through SkillMotion.
- The old in-runtime qpos registry path is not restored.
- SkillMotion playability metadata can lag behind generated runtime artifacts.
- Recovery execution is disabled by default and remains conservative.
- External MDM repo/checkpoint/CLIP/venv/generated artifacts are local heavy
  dependencies and should stay out of git.

## 18. Remaining Risks

- The worktree is dirty and contains many untracked project files; upload
  boundaries must be reviewed before staging.
- Some historical planning files still contain older language about preserving
  the old registry path. Current runtime docs and code define that path as a
  deprecated alias only.
- External motion source docs have historical header text from the original
  discovery pass; the current file tree now includes downloaded MDM artifacts.
- Full-body diffusion retargeting is the largest technical gap.
- Real MDM output has no physics-feasibility guarantee beyond the validated
  upper-body wave demo.
- The GMT environment path is machine-specific.
- Report artifacts are generated outputs and may become stale unless regenerated
  after future runtime changes.

## 19. Recommended Next Steps

1. Stabilize documentation language around the current truth: SkillMotion-only
   runtime, deprecated registry CLI alias, qpos clips as offline import.
2. Before any GitHub upload, review untracked files and heavy external artifacts
   against `.gitignore`.
3. Keep `CHOREO_Interface_Contract.md` as the required boundary before adding an
   LLM planner.
4. Add an LLM planner only as a natural-language-to-Structured-Skill-Spec layer.
5. Implement automatic library-miss generation only at the resolver/generator
   boundary, not inside GMT execution.
6. Prioritize full-body G1 retargeting or a G1-native dataset import path, such
   as Unitree LAFAN1 retargeting, before claiming broader diffusion support.
7. Keep compatibility validation for `--motion-source registry` alias vs
   explicit SkillMotion after CLI changes.
8. Update tracker audit/playability metadata after successful demo validations
   if those fields are meant to be consumed by future planners.
