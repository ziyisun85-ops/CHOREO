# CHOREO Interface Contract

Status: frozen for the current `20260613` CHOREO runtime boundary.

This document records the exact planner-to-runtime contracts for the current
LLM-backed top-level planner. Every planner must plug in at the structured
skill-plan boundary only:

```text
natural language or task name
-> Structured Skill Spec / StructuredTaskPlan
-> generated runtime YAML
-> SkillMotion lookup
-> TrackerAdapter / GMT execution
```

An LLM must not generate qpos, qvel, tracker commands, MuJoCo actions, recovery
insertions, or arbitrary runtime configuration. It should produce a structured
skill-level plan that is validated by the existing converter and resolver.

## Contract Summary

| Boundary | Current artifact | Runtime-used fields | Metadata-only fields |
| --- | --- | --- | --- |
| Planner output | `StructuredTaskPlan`, `structured_plan.yaml` | none directly; converted before runtime | planner name, original task, normalized task, source family notes, limitations |
| Structured skill spec | `PlannedSkillSpec`, generated `skills.yaml` | `skill`, `library_entry`, `default_start_frame`, `default_end_frame`, `matching_mode` | `source_type`, `role`, `fps`, `description` |
| Spec to YAML converter | `write_task_plan_bundle()` | generated `sequence.yaml`, `skills.yaml`, `transitions.yaml`, `harness.yaml` | `structured_plan.yaml` |
| SkillMotion lookup | `SkillMotionResolver`, `SkillMotionLibraryAdapter` | `library_entry`, `metadata.yaml`, `qpos.npy`, `qvel.npy`, optional `local_body_pos.npy` | generator hints, source config hints |
| SkillMotion metadata | `skillmotion_library/<entry>/metadata.yaml` | schema, identity, source type, role, boundaries, trajectory layout, arrays | semantic notes, provenance detail, tracker audit notes |
| Runtime YAML | sequence, skills, transitions, harness config | sequence skills, skill specs, transition specs, SkillMotion library root, monitor/recovery config | descriptions, reasons |
| TrackerAdapter | `CanonicalReference`, `TrackerSpec`, `CanonicalRobotState` | reference arrays, tracker spec, runner kwargs | feature channels not currently consumed by GMT |
| Monitor/recovery | `ExecutionMonitor`, `RecoveryManager` | thresholds, recovery config, safe SkillMotion role metadata when executable recovery is enabled | log-only recommendations when executable recovery is disabled |
| Pre-execution validation | parser, registry, transition registry, resolver | non-empty sequence, known skills, available SkillMotion entries, loadable metadata/arrays | documentation-only source descriptions |

## 1. Top-Level Planner Output

### Purpose

The top-level planner converts a free-text instruction into a structured
skill-level plan. The only active top-level planner is `real_llm`; it is
explicit, API-key-gated, and must pass schema validation plus SkillMotion
retrieval before runtime.

### Current Implementation

- `task_plan/llm_planner/`
- `scripts/plan_choreo_task.py`
- validation: `scripts/validation/validate_llm_only_task_plan_cleanup.py`
- validation: `scripts/validation/validate_real_llm_planner_live_interface.py`

### Accepted Inputs

The live LLM path accepts free text through:

```powershell
python scripts/plan_choreo_task.py --text "walk forward and wave right hand" --planner real_llm --llm-live
```

The live planner requires an API key and an Anthropic-compatible Messages API
URL, supplied through `ANTHROPIC_API_KEY` / `CHOREO_LLM_API_URL` or the CLI
flags `--llm-api-key` / `--llm-api-url`.

### Output Fields

The planner returns a `StructuredTaskPlan` object and the converter writes
`structured_plan.yaml`.

Required `StructuredTaskPlan` fields:

| Field | Type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `task_id` | string | yes, after conversion in `sequence.yaml` and output directory naming | Must be stable and filesystem-safe. |
| `original_task` | string | no | Audit/provenance only. |
| `normalized_task` | string | no | Audit/provenance only. |
| `sequence` | list of `PlannedSkillStep` | yes, after conversion | Determines runtime skill order. |
| `skill_specs` | map of skill name to `PlannedSkillSpec` | yes, after conversion | Becomes generated `skills.yaml`. |
| `sources_required` | list of strings | no | Planning audit only. |
| `limitations` | list of strings | no | Planning audit only. |

Required `PlannedSkillStep` fields:

| Field | Type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `skill` | string | yes | Must exist in generated or selected `skills.yaml`. |
| `intent` | string | no | Planner audit only. |

Optional `PlannedSkillStep` fields:

| Field | Type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `duration` | float seconds | yes | If present, `MotionMatcher` truncates the matched clip to this duration. |

### Example Planner Output

```yaml
schema_version: 1
planner:
  name: real_llm
  kind: real_llm
  external_llm_api: true
task:
  task_id: walk_forward_and_wave_right_hand
  input: walk forward and wave right hand
  normalized: walk and wave
sources_required:
  - qpos_clip
  - diffusion_generated
sequence:
  - order: 1
    skill: walk_forward
    intent: walk forward
    library_entry: walk_forward
    source_type: qpos_clip
    role: planner_resolved
  - order: 2
    skill: diffusion_mdm_wave_right_hand
    intent: wave right hand
    library_entry: diffusion_mdm_wave_right_hand
    source_type: diffusion_generated
    role: planner_resolved
limitations:
  runtime_output: skill_level_sequence_not_qpos
```

### Limitations

- The planner is API-key-gated and calls only the configured external LLM API.
- It outputs skill names and metadata, not qpos or tracker actions.
- Unsupported or unmapped skills must be reported as structured missing-skill
  records before runtime.

### Validation Rule

`validate_llm_only_task_plan_cleanup.py` must prove that:

- fixed `rule_based` and `mock_llm` planners are absent from the active CLI and
  schema;
- a fake live LLM response lowers into `sequence.yaml`, `skills.yaml`,
  `transitions.yaml`, and `harness.yaml`;
- `SkillMotionResolver.ensure_available()` passes for all required entries.

## 2. Structured Skill Spec

### Purpose

The structured skill spec describes each logical skill that appears in a plan and
maps it to a concrete SkillMotion library entry.

### Current Implementation

- planner-side schema: `PlannedSkillSpec` in `task_plan/llm_planner/task_plan_bundle.py`
- runtime-side schema: `SkillSpec` in `task_plan/skill_registry.py`

### Input Fields

Required planner-side fields:

| Field | Type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `skill` | string | yes, indirectly | Logical skill name used in the sequence. |
| `library_entry` | string | yes | Directory name under `skillmotion_library/`. |
| `source_type` | enum string | no, planner metadata only | Expected values include `qpos_clip`, `rl_rollout`, `diffusion_generated`. |
| `role` | string | no, planner metadata only | Human-readable planner role. Runtime recovery uses SkillMotion metadata role instead. |
| `fps` | float | no for runtime tracking | Documentation/default registry metadata; SkillMotion metadata supplies actual motion fps. |
| `description` | string | no | Human-readable registry metadata. |

Optional planner-side fields:

| Field | Type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `matching_mode` | string | yes | Overrides global matching mode for this skill, e.g. `static`. |
| `default_start_frame` | int | yes | Used by `MotionMatcher` and transition/recovery frame selection. |
| `default_end_frame` | int or null | yes | Used by `MotionMatcher`; null means clip end. |

### Generated `skills.yaml` Example

```yaml
skills:
  walk_forward:
    library_entry: walk_forward
    default_start_frame: 0
    default_end_frame: null
    fps: 30.0
    description: Forward walking SkillMotion imported from the qpos clip source.
  diffusion_mdm_wave_right_hand:
    library_entry: diffusion_mdm_wave_right_hand
    default_start_frame: 0
    default_end_frame: null
    fps: 50.0
    matching_mode: static
    description: Real MDM diffusion upper-body right-hand wave retargeted to G1.
  stand_ready:
    library_entry: stable_stand_bridge
    default_start_frame: 0
    default_end_frame: null
    fps: 30.0
    description: Logical stand_ready skill mapped to stable_stand_bridge.
```

### Output Fields

When converted to runtime `skills.yaml`, each `PlannedSkillSpec` becomes a
`SkillSpec` with these output fields:

| Output field | Required by runtime? | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `name` | yes | yes | Comes from the `skills` mapping key. |
| `library_entry` | required by contract | yes | Defaults to `name` in the loader if omitted. |
| `motion_file` | no | no | Legacy compatibility field only. |
| `default_start_frame` | no | yes | Defaults to `0`. |
| `default_end_frame` | no | yes | Null means clip end. |
| `fps` | no | no for tracking | Metadata/default only. |
| `description` | no | no | Metadata only. |
| `matching_mode` | no | yes | Per-skill matcher override. |

### Limitations

- Runtime `SkillSpec` does not store `source_type` or `role`; those fields are
  planner metadata and must also be recorded in SkillMotion metadata if they are
  needed at execution time.
- `motion_file` remains in `SkillSpec` for compatibility with older config
  shapes, but the current runtime does not resolve qpos clips by `motion_file`.
  It resolves `library_entry` through SkillMotion.

### Validation Rule

`SkillRegistry.from_yaml()` requires a top-level `skills` mapping. Each skill
spec must be a mapping. `SkillRegistry.validate()` requires every sequence skill
to exist in the registry.

## 3. Structured Spec to Runtime YAML Converter

### Purpose

The converter freezes the boundary between planning and execution. A planner
produces a `StructuredTaskPlan`; the converter writes the exact YAML files that
the existing CHOREO runtime consumes.

### Current Implementation

- `write_task_plan_bundle()` in `task_plan/llm_planner/task_plan_bundle.py`
- CLI wrapper: `scripts/plan_choreo_task.py`

### Inputs

Required:

| Field | Type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `plan` | `StructuredTaskPlan` | yes, after conversion | Source object for all generated artifacts. |
| `output_dir` | path | no direct runtime meaning | Where bundle files are written. |

Optional:

| Field | Type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `repo_root` | path | yes for relative command paths | Defaults to repository root. |
| `python_executable` | path/string | no, except printed command and `--execute` | Defaults to current Python. |
| `base_config` | path | yes | Defaults to `configs/harness.yaml`. |

### Outputs

| Artifact | Used by runtime? | Purpose |
| --- | --- | --- |
| `structured_plan.yaml` | no | Auditable planner output. |
| `sequence.yaml` | yes | Runtime task sequence. |
| `skills.yaml` | yes | Runtime skill registry. |
| `transitions.yaml` | yes | Runtime transition registry. |
| `harness.yaml` | yes | Runtime harness config with output root and SkillMotion settings. |

### Generated Runtime Command

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts/run_harness_sequence.py --config outputs/llm_plans/walk_forward_and_wave_right_hand/harness.yaml --sequence outputs/llm_plans/walk_forward_and_wave_right_hand/sequence.yaml --skills outputs/llm_plans/walk_forward_and_wave_right_hand/skills.yaml --transitions outputs/llm_plans/walk_forward_and_wave_right_hand/transitions.yaml --motion-source skillmotion
```

### Limitations

- The converter has generic interpolation defaults plus a small bridge default
  for walk-to-stand-style transitions.
- It does not synthesize missing SkillMotion entries. Missing entries are
  reported by `SkillMotionResolver`.
- It does not alter GMT, tracker internals, or motion arrays.

### Validation Rule

The CLI must call `_validate_required_skillmotions()` after writing the bundle.
That validation parses all generated YAML and runs `SkillMotionResolver`.

## 4. SkillMotion Lookup and Library Interface

### Purpose

The SkillMotion lookup layer verifies that every requested skill resolves to a
loadable SkillMotion entry before GMT starts.

### Current Implementation

- `middle_architecture/motion_resolver.py`
- `SkillMotionLibraryAdapter` in `middle_architecture/skill_motion.py`
- runtime caller: `scripts/run_harness_sequence.py`
- orchestrator caller: `middle_architecture/harness_orchestrator.py`

### Input Fields

| Field | Source | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `skill_name` | sequence item | yes | Logical skill requested by sequence. |
| `library_entry` | `SkillSpec` | yes | Concrete SkillMotion directory. Defaults to skill name if omitted. |
| `library_root` | harness `skillmotion.library_root` | yes | Defaults to `skillmotion_library`. |
| `transition_registry` | transitions YAML | yes for required bridge skills | Bridge skills are added to the required set. |
| `config` | harness YAML | yes for initial stabilization, transition planner, recovery | Adds `stable_stand_bridge` and recovery candidates when configured. |

Required fields:

```yaml
skill_name: walk_forward
library_entry: walk_forward
library_root: skillmotion_library
```

Optional lookup context:

```yaml
transition_registry: configs/transitions.yaml
config:
  initial_stabilization:
    enabled: true
  execution_monitor:
    recovery:
      executable: false
```

### Output Fields

`SkillMotionResolver.ensure_available()` returns `MotionResolveRecord` rows:

| Field | Used by runtime? | Notes |
| --- | --- | --- |
| `skill_name` | no after validation | Diagnostic row. |
| `library_entry` | no after validation | Diagnostic row. |
| `status` | yes for validation | Must be `available`. |
| `source_type` | no | Diagnostic provenance from SkillMotion metadata. |
| `source_asset` | no | Diagnostic provenance from SkillMotion metadata. |
| `source_config` | no | Missing-entry hint. |
| `generator_hint` | no | Missing-entry hint. |
| `message` | no | Error detail when missing. |

At execution time, `SkillMotionLibraryAdapter.load_for_skill(skill_name)` returns
a `GMTMotion` with:

| Field | Used by runtime? | Notes |
| --- | --- | --- |
| `name` | yes | Motion label. |
| `path` | yes for diagnostics | Uses `skillmotion:<entry>`. |
| `fps` | yes | Reference frame rate. |
| `root_pos` | yes | `(N, 3)` world-frame meters. |
| `root_rot` | yes | `(N, 4)` xyzw quaternion. |
| `dof_pos` | yes | `(N, 23)` G1 joint positions. |
| `local_body_pos` | optional | Passed through in reference frames; not required by the current GMT observations. |
| `num_frames` | yes | Matcher and slicing. |

Example resolver record:

```json
{
  "skill_name": "diffusion_mdm_wave_right_hand",
  "library_entry": "diffusion_mdm_wave_right_hand",
  "status": "available",
  "source_type": "diffusion_generated",
  "source_asset": "external/motion_sources/diffusion_models/mdm/generated/results.npy"
}
```

### Limitations

- The active runtime consumes SkillMotion only.
- `--motion-source registry` is a deprecated CLI alias and resolves through the
  same SkillMotion library path.
- The old in-runtime qpos registry execution path is not restored.
- Offline generators/importers may create library entries, but runtime lookup
  does not generate missing entries automatically.

### Validation Rule

Before execution:

- `SkillMotionResolver.required_skill_names()` must include sequence skills,
  initial stabilization skill, transition planner stand-ready skill, bridge
  skills, and executable recovery candidates.
- `load_skillmotion()` must succeed for every required library entry.
- Missing entries must raise `MissingSkillMotionError` before GMT starts.

## 5. SkillMotion Metadata Schema

### Purpose

SkillMotion is the normalized, tracker-compatible motion format. It stores array
data separately from metadata and records provenance honestly.

### Current Implementation

- schema classes and loader/saver: `middle_architecture/skill_motion.py`
- validation: `scripts/validation/validate_skillmotion_schema.py`
- feature validation: `scripts/validation/validate_skillmotion_features.py`

### Directory Layout

```text
skillmotion_library/<entry>/
  metadata.yaml
  qpos.npy
  qvel.npy
  features.npz
  tracker_audit.json
  local_body_pos.npy        # optional
```

### Required Metadata Fields

| Field | Type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `schema_version` | int | yes | Must equal `1`. |
| `identity.name` | string | yes | SkillMotion object name. |
| `identity.robot` | string | yes for metadata/logging | Current robot is `g1`. |
| `identity.fps` | float | yes | Reference fps. |
| `identity.num_frames` | int | yes | Must match array frame count. |
| `identity.dof` | int | yes | Current G1 value is `23`. |
| `source.type` | enum | yes for validation/logging | Allowed: `qpos_clip`, `rl_rollout`, `diffusion_generated`, `teleop_demo`, `manual_clip`, `optimized_motion`. |
| `source.original_asset` | string | yes for logging | Provenance path or asset ID. |
| `role.skill_type` | enum | yes for validation/recovery | Allowed: `locomotion`, `upper_body_gesture`, `stabilization`, `recovery`, `transition`, `full_body`. |
| `boundaries` | mapping | yes | Default and entry/exit windows. |
| `trajectory.root_quat_order` | string | yes | Must be `xyzw`. |
| `trajectory.dof_order` | string | yes | Current value is `gmt_g1_23`. |
| `trajectory.units` | string | yes for contract | Current value is `meters_radians`. |
| `arrays.qpos` | relative path | yes | Must point to existing `.npy`. |
| `arrays.qvel` | relative path | yes | Must point to existing `.npy`. |
| `arrays.features` | relative path | yes for loading/validation | Must point to existing `.npz`. |
| `arrays.tracker_audit` | relative path | yes for loading/logging | Must point to existing `.json`. |

Optional metadata fields:

| Field | Used by runtime? | Notes |
| --- | --- | --- |
| `source.adapter` | no | Provenance only. |
| `source.metadata` | sometimes | Recovery rejects `placeholder: true`; otherwise provenance. |
| `role.recovery_tag` | yes for recovery validation | Defaults to `normal`; allowed: `normal`, `dynamic`, `high_risk`, `safe_reentry`. |
| `role.target_safe_state` | yes for executable recovery | Required for accepted recovery candidates. |
| `semantics` | no for tracking | Human-readable description, source notes, limitations. |
| `tracking.primary_tracker` | no direct control | Metadata. |
| `tracking.tracker_spec` | no direct control | Harness config chooses tracker spec. |
| `tracking.playability` | no direct control | Audit status only. |
| `recovery` | no direct control | Metadata; executable recovery uses `role` and source placeholder gate. |
| `trajectory.local_body_pos_shape` | validation/logging | Present when `local_body_pos.npy` exists. |
| `arrays.local_body_pos` | optional | Loaded and passed through when present. |

### Array Contract

| Array | Shape | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `qpos.npy` | `(N, 30)` | yes | root position `(3)`, root quaternion `xyzw` `(4)`, DOF positions `(23)`. |
| `qvel.npy` | `(N, 29)` | loaded; mainly validation/features | root linear velocity `(3)`, root angular velocity `(3)`, DOF velocities `(23)`. |
| `features.npz` | named arrays | loaded; validation/reporting | Required feature keys are enforced by feature validation. |
| `tracker_audit.json` | JSON mapping | loaded/logged | May remain `not_run` even when separate runtime validation has passed. |
| `local_body_pos.npy` | `(N, bodies, 3)` | optional | Passed through if available. |

### Example

```yaml
schema_version: 1
identity:
  name: diffusion_mdm_wave_right_hand
  robot: g1
  fps: 50.0
  num_frames: 199
  dof: 23
source:
  type: diffusion_generated
  original_asset: external/motion_sources/diffusion_models/mdm/generated/results.npy
  adapter: DiffusionMotionAdapter+HumanML3DToG1UpperBodyRetargeter
  metadata:
    model: mdm
    raw_skeleton: humanml3d_22
    retarget_profile: upper_body_wave_v1
    retarget_scope: upper_body_only
role:
  skill_type: upper_body_gesture
  recovery_tag: normal
  target_safe_state: null
boundaries:
  default_start_frame: 0
  default_end_frame: 199
trajectory:
  root_quat_order: xyzw
  dof_order: gmt_g1_23
  units: meters_radians
  qpos_shape: [199, 30]
  qvel_shape: [199, 29]
arrays:
  qpos: qpos.npy
  qvel: qvel.npy
  features: features.npz
  tracker_audit: tracker_audit.json
```

### Limitations

- Metadata must not contain full array payloads.
- `qpos` and `qvel` frame counts must match and contain at least one frame.
- Non-`xyzw` root quaternions are rejected.
- SkillMotion metadata provenance is not a substitute for runtime validation.

### Validation Rule

`load_skillmotion()` and `_validate_motion_object()` enforce schema version,
required mappings, enum values, shape consistency, array existence, and boundary
frame ranges.

## 6. Runtime Sequence, Skills, Transitions, and Harness YAML

### Purpose

These YAML files are the executable CHOREO runtime input. The planner may
generate them, or users may maintain them manually.

### Current Implementation

- sequence parser: `task_plan/skill_plan.py`
- skill registry: `task_plan/skill_registry.py`
- transition registry: `middle_architecture/transition_registry.py`
- runner entrypoint: `scripts/run_harness_sequence.py`
- orchestrator: `middle_architecture/harness_orchestrator.py`

### `sequence.yaml`

Required fields:

| Field | Type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `task_id` | string | yes | Output directory and summaries. |
| `sequence` | non-empty list | yes | Ordered skill items. |
| `sequence[].skill` | string | yes | Must exist in `skills.yaml`. |

Optional fields:

| Field | Type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `sequence[].duration` | float seconds | yes | Truncates matched motion span. |

Example:

```yaml
task_id: walk_forward_and_wave_right_hand
sequence:
  - skill: walk_forward
  - skill: diffusion_mdm_wave_right_hand
```

### `skills.yaml`

Required fields:

| Field | Type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `skills` | mapping | yes | Top-level registry. |
| `skills.<name>` | mapping | yes | `name` is the logical sequence skill. |

Effective runtime fields inside each skill mapping:

| Field | Required? | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `library_entry` | optional but required by contract | yes | Defaults to skill name if omitted. |
| `default_start_frame` | optional | yes | Defaults to `0`. |
| `default_end_frame` | optional | yes | Null means clip end. |
| `matching_mode` | optional | yes | Overrides harness matching mode. |
| `motion_file` | optional legacy | no in current runtime | Preserved only by `SkillSpec`; not used by SkillMotion runtime. |
| `fps` | optional | no for tracking | Metadata/default only. |
| `description` | optional | no | Human-readable only. |

### `transitions.yaml`

Required fields:

| Field | Type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `transitions` | list | yes | Must include adjacent sequence pairs. |
| `from_skill` | string | yes | Previous sequence skill. |
| `to_skill` | string | yes | Next sequence skill. |
| `mode` | string | yes | Currently `bridge` or `interpolation`. |

Mode-specific fields:

| Field | Required? | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `bridge_skill` | required for `bridge` | yes | Must resolve to SkillMotion. |
| `pre_bridge_interp_frames` | optional for `bridge` | yes | Defaults to `0` if omitted. |
| `post_bridge_interp_frames` | optional for `bridge` | yes | Defaults to `0` if omitted. |
| `num_frames` | optional for `interpolation` | yes | Defaults to builder fallback when omitted. |
| `interpolation_mode` | optional | yes | `linear` or `hermite`; defaults to `linear` in registry. |
| `hermite_tension` | optional | yes for Hermite | Defaults to `1.0`. |
| `reason` | optional | no | Logged in segment metadata. |

Example:

```yaml
transitions:
  - from_skill: walk_forward
    to_skill: rl_stabilize_stand
    mode: bridge
    bridge_skill: stable_stand_bridge
    pre_bridge_interp_frames: 20
    post_bridge_interp_frames: 24
    reason: walk_forward_to_rl_stabilize_stand_uses_stable_stand_bridge
  - from_skill: rl_stabilize_stand
    to_skill: diffusion_mdm_wave_right_hand
    mode: interpolation
    num_frames: 24
    interpolation_mode: hermite
    hermite_tension: 1.0
```

### `harness.yaml`

Runtime-used top-level blocks:

| Block | Used by runtime? | Purpose |
| --- | --- | --- |
| `gmt` | yes | GMT root, robot, model path, policy path, device. |
| `runtime` | yes | Output root and failure policy. |
| `skillmotion` | yes | Enable flag, library root, tracker spec path. |
| `sequence` | yes | Default sequence path when CLI `--sequence` is omitted. |
| `reference_contract` | yes | Reanchor behavior. |
| `fall_detection` | yes | Runner fall thresholds. |
| `execution_monitor` | yes | Monitor thresholds and recovery policy. |
| `initial_stabilization` | yes | Optional stand-ready startup segment. |
| `transition_planner` | yes | Runtime bridge-skip decisions and thresholds. |
| `matching` | yes | Static or pose-search matching config. |

Metadata or low-level reference blocks:

| Block | Used by runtime? | Notes |
| --- | --- | --- |
| `runner_timing` | partially by runner/config conventions | Documents timing contract. |
| `platform` | no | Environment notes. |

### Runtime Output Fields

The orchestrator writes output files under `runtime.output_root/<task_id>/`.

| Output field/file | Used by runtime later? | Notes |
| --- | --- | --- |
| `result.json` per segment | yes for summaries/reporting | Includes success, metrics, diagnostics, transition plan, motion source, and recovery block. |
| `execution_log.json` | no direct control | Per-segment execution audit. |
| `run_summary.json` | no direct control | Task-level pass/fail summary. |
| `summary_metrics.json` | no direct control | Aggregated tracking and transition metrics. |
| `recovery_events.json` | yes when executable recovery is enabled | Recovery event audit and insertion records. |

### Limitations

- Every adjacent sequence pair must have a transition spec, unless code is
  changed to synthesize it.
- The transition planner may replace a configured bridge with a short
  interpolation when live state gates pass.
- Planner-generated YAML must not depend on old qpos `motion_file` execution.

### Validation Rule

`run_harness_sequence.py` validates:

1. sequence parses;
2. sequence skills exist in `skills.yaml`;
3. transition YAML parses;
4. `SkillMotionResolver.ensure_available()` succeeds;
5. GMT starts only after the above checks pass.

## 7. TrackerAdapter Input and Output

### Purpose

The tracker adapter isolates CHOREO from GMT internals. Runtime code passes
canonical reference frames into `GMTTrackerAdapter`, which forwards them to the
existing GMT runner.

### Current Implementation

- `low_level_execution/tracker_adapter.py`
- `middle_architecture/canonical.py`
- `low_level_execution/gmt_tracking_runner.py`

### TrackerSpec Input

`configs/trackers/gmt_g1.yaml` loads into `TrackerSpec`.

Required fields:

| Field | Used by runtime? | Notes |
| --- | --- | --- |
| `name` | yes | Tracker ID. |
| `tracker_type` | yes | Current value `general_motion_tracking`. |
| `robot` | yes | Current value `g1`. |
| `dof` | yes | Must be positive; current value `23`. |
| `control_frequency_hz` | yes | Current value `50.0`. |
| `reference_type` | yes | Must be `kinematic_reference_frames`. |
| `observation_type` | yes | Tracker contract metadata. |
| `action_type` | yes | Must be `joint_position_target`. |
| `action_dimension` | yes | Must equal `dof`. |
| `action_scale` | yes | Tracker action scaling metadata. |
| `joint_order` | yes | Current value `gmt_g1_23`. |
| `pd_gains.stiffness` | yes | Length must equal `dof`. |
| `pd_gains.damping` | yes | Length must equal `dof`. |
| `normalization.ang_vel_scale` | yes | Required by validator. |
| `normalization.dof_pos_scale` | yes | Required by validator. |
| `normalization.dof_vel_scale` | yes | Required by validator. |
| `entry_conditions` | yes as contract metadata | Not all fields are actively gated before each track call. |
| `exit_conditions` | yes as contract metadata | Fall detection is also configured in harness. |

Optional:

| Field | Used by runtime? | Notes |
| --- | --- | --- |
| `fallback.tracker` | no direct fallback execution | Metadata. |
| `fallback.skill` | no direct fallback execution | Metadata; recovery policy is separate. |

### CanonicalReference Input

`GMTTrackerAdapter.track()` accepts a `CanonicalReference`.

Required fields:

| Field | Shape/type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `fps` | float | yes | Reference frame rate. |
| `root_pos` | `(N, 3)` float array | yes | World-frame meters. |
| `root_rot` | `(N, 4)` float array | yes | xyzw quaternion. |
| `dof_pos` | `(N, 23)` float array | yes | G1 joint positions. |

Optional:

| Field | Used by runtime? | Notes |
| --- | --- | --- |
| `local_body_pos` | optional pass-through | Preserved if available. |
| `root_quat_order` | yes validation | Must be `xyzw` for conversion. |
| `dof_order` | contract metadata | Current value `gmt_g1_23`. |
| `units` | contract metadata | Current value `meters_radians`. |
| `feature_channels` | no | Future tracker support only. |

Example canonical reference contract:

```yaml
fps: 50.0
root_quat_order: xyzw
dof_order: gmt_g1_23
units: meters_radians
root_pos_shape: [199, 3]
root_rot_shape: [199, 4]
dof_pos_shape: [199, 23]
local_body_pos_shape: null
```

### CanonicalRobotState Output

`GMTTrackerAdapter.get_state()` returns:

| Field | Shape/type | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `root_pos` | `(3,)` | yes | Live base position. |
| `root_quat` | `(4,)` | yes | wxyz quaternion. |
| `dof_pos` | `(23,)` | yes | Live joint positions. |
| `root_lin_vel` | `(3,)` | yes | Matching, transition planning, recovery gates. |
| `root_ang_vel` | `(3,)` | yes | Hermite transition construction. |
| `dof_vel` | `(23,)` | yes | Matching, transition planning, recovery gates. |

### Track Result Output

The GMT runner returns a track result consumed by `HarnessOrchestrator`:

| Field | Used by runtime? | Notes |
| --- | --- | --- |
| `success` | yes | Segment pass/fail. |
| `num_frames` | yes | Result summary. |
| `failed_reason` | yes | Monitor/recovery and process exit. |
| `final_state` | no direct, state re-read from runner | Orchestrator calls `get_state()` after tracking. |
| `metrics` | yes | Result JSON, summaries, monitor events. |
| `diagnostics` | yes | Result JSON. |
| `video_path` | optional | Result object only. |

Example track result summary:

```json
{
  "success": true,
  "num_frames": 199,
  "failed_reason": null,
  "metrics": {
    "maje": 0.04,
    "success_margin": 0.31
  }
}
```

### Limitations

- `GMTTrackerAdapter` does not modify GMT internals.
- Only GMT G1 is implemented now.
- Canonical actions exist for future trackers but are not currently a planner
  output contract.

### Validation Rule

`load_tracker_spec()` and `validate_tracker_spec()` enforce required tracker
fields, DOF/action dimension consistency, gain vector lengths, supported
reference type, supported action type, and required normalization keys.

## 8. Execution Monitor and RecoveryManager Policy

### Purpose

The monitor turns execution metrics and final robot state into structured
events. The recovery manager turns events into recommendations by default, and
only inserts executable recovery when explicitly enabled and all gates pass.

### Current Implementation

- `middle_architecture/execution_monitor.py`
- `middle_architecture/recovery_manager.py`
- integration: `middle_architecture/harness_orchestrator.py`
- config: `configs/harness.yaml` `execution_monitor`

### Monitor Input Fields

| Input | Used by runtime? | Notes |
| --- | --- | --- |
| `segment` | yes | Supplies `segment_id`. |
| `track_result.success` | yes | Fall event when false with `failed_reason == "fell"`. |
| `track_result.failed_reason` | yes | Fall event detection. |
| `track_result.metrics.success_margin` | yes | Low success margin warning. |
| `track_result.metrics.max_abs_roll` | yes | Tilt warning. |
| `track_result.metrics.max_abs_pitch` | yes | Tilt warning. |
| `track_result.metrics.maje` | yes | Tracking error warning. |
| `transition_metrics.seam_vel_delta` | yes | Seam velocity warning. |
| `final_state.root_pos` | yes | Non-finite error detection. |

Monitor config fields:

| Field | Used by runtime? | Default |
| --- | --- | --- |
| `enabled` | yes | false if omitted in orchestrator setup. |
| `low_success_margin` | yes | `0.30`. |
| `max_seam_velocity` | yes | `0.10`. |
| `max_abs_tilt` | yes | `1.0`. |
| `max_tracking_maje` | yes | `0.20`. |

### Monitor Output

Each `ExecutionEvent` contains:

| Field | Used by runtime? | Notes |
| --- | --- | --- |
| `event_type` | yes | Recovery policy switch. |
| `severity` | yes for logs | `warning` or `error`. |
| `segment_id` | yes for logs | Trigger segment. |
| `message` | no direct control | Human-readable. |
| `metric` | no direct control | Metric name. |
| `value` | no direct control | Observed value. |
| `threshold` | no direct control | Config threshold. |

Supported event types:

```yaml
- fall_detected
- low_success_margin
- tilt_exceeded
- tracking_error_high
- seam_velocity_exceeded
```

### Recovery Input and Policy Fields

`execution_monitor.recovery` fields:

| Field | Used by runtime? | Notes |
| --- | --- | --- |
| `default_reentry_skill` | yes | Default recommendation and required skill when executable recovery is enabled. |
| `executable` | yes | `false` keeps log-only behavior. |
| `trigger_events` | yes | Events allowed to request executable recovery. |
| `candidate_roles.skill_types` | yes | Recovery SkillMotion role gate. |
| `candidate_roles.recovery_tag` | yes | Recovery SkillMotion role gate. |
| `preferred_skills` | yes | Ordered recovery candidates. |
| `state_gate.max_roll_pitch` | yes | Live-state recovery gate. |
| `state_gate.min_root_height` | yes | Live-state recovery gate. |
| `state_gate.max_root_lin_vel` | yes | Live-state recovery gate. |
| `limits.max_attempts_per_segment` | yes | Loop-prevention budget. |
| `limits.max_attempts_per_sequence` | yes | Loop-prevention budget. |
| `resume.rematch_next_skill` | yes | Resume policy metadata and behavior after successful insertion. |

Required recovery fields are intentionally minimal because defaults are
conservative:

```yaml
execution_monitor:
  enabled: true
  recovery:
    executable: false
```

Optional recovery fields become runtime-used only when `executable: true`:

```yaml
execution_monitor:
  recovery:
    trigger_events: [fall_detected]
    preferred_skills: [rl_stabilize_stand, stable_stand_bridge]
    state_gate:
      max_roll_pitch: 0.6
      min_root_height: 0.35
      max_root_lin_vel: 1.5
```

### Recovery Output

Log-only recommendation example:

```json
{
  "event_type": "low_success_margin",
  "action": "monitor_only",
  "execute": false,
  "skill": null,
  "reason": "warning event logged; no recovery action executed in phase 1"
}
```

Executable recovery decision example when gates pass:

```json
{
  "event_type": "fall_detected",
  "action": "insert_recovery_segment",
  "execute": true,
  "skill": "rl_stabilize_stand",
  "target_safe_state": "stand_ready",
  "rematch_next_skill": true,
  "reason": "all executable-recovery gates passed"
}
```

### Limitations

- Default config keeps recovery log-only: `execution_monitor.recovery.executable: false`.
- A planner must not directly insert recovery steps to bypass monitor policy.
- Executable recovery requires a loadable SkillMotion whose role metadata
  passes recovery gates and whose source metadata is not `placeholder: true`.
- Recovery attempt budgets are intentionally small to prevent loops.

### Validation Rule

Before executable recovery can be trusted:

- the recovery candidate must be present in `SkillMotionResolver.required_skill_names()`;
- SkillMotion `role.skill_type` must be in configured candidate skill types;
- SkillMotion `role.recovery_tag` must equal the configured recovery tag;
- SkillMotion `role.target_safe_state` must be set;
- source metadata must not mark the entry as a placeholder;
- live robot state and attempt-budget gates must pass.

## 9. Validation Rules Before Execution

### Purpose

Pre-execution validation ensures generated or hand-written plans fail before GMT
starts when they reference unknown skills, unsupported transitions, missing
SkillMotion entries, invalid metadata, or incompatible tracker specs.

### Current Implementation

- `scripts/run_harness_sequence.py`
- `scripts/plan_choreo_task.py`
- `scripts/validation/validate_choreo_suite.py`
- focused validators under `scripts/validation/`

### Required Validation Flow

`run_harness_sequence.py` performs this flow:

```text
load harness config
-> force SkillMotion runtime enabled
-> parse sequence YAML
-> load skill registry YAML
-> validate sequence skills against registry
-> load transition registry YAML
-> resolve all required SkillMotion entries
-> load tracker spec
-> initialize GMT runner
-> execute orchestrated sequence
```

### Validation Input and Output Fields

Required validation inputs:

| Input | Required? | Used by runtime? | Notes |
| --- | --- | --- | --- |
| `--config` harness path | optional CLI, required effective config | yes | Defaults to `configs/harness.yaml`. |
| `--sequence` sequence path | optional CLI, required effective sequence | yes | Defaults to `config.sequence.default_task`. |
| `--skills` skills path | optional CLI, required effective registry | yes | Defaults to `configs/skills.yaml`. |
| `--transitions` transitions path | optional CLI, required effective registry | yes | Defaults to `configs/transitions.yaml`. |
| `--motion-source` | optional | compatibility only | `registry` is accepted but resolves through SkillMotion. |

Validation outputs:

| Output | Used by runtime? | Notes |
| --- | --- | --- |
| process exit code `0` | yes for automation | All segments and preflight checks passed. |
| process exit code `1` | yes for automation | At least one segment failed after execution. |
| Python exception | yes for automation | Preflight validation failed before GMT or an internal error occurred. |
| printed segment rows | no direct control | Human-readable execution summary. |

Example preflight failure shape:

```text
Missing SkillMotion entries:
- wave_unknown -> wave_unknown: skillmotion_library/wave_unknown/metadata.yaml: metadata.yaml does not exist
  generator: source config available at configs/sources/...
```

Required checks:

| Check | Current implementation | Failure behavior |
| --- | --- | --- |
| Non-empty sequence | `parse_task_sequence()` | `ValueError` |
| Every sequence item has `skill` | `parse_task_sequence()` | `ValueError` |
| Every sequence skill exists in registry | `SkillRegistry.validate()` | `KeyError` |
| Transition YAML has list | `TransitionRegistry.from_yaml()` | `ValueError` |
| Adjacent transitions exist | `TransitionRegistry.get()` during runtime planning | `KeyError` |
| Required SkillMotion entries exist | `SkillMotionResolver.ensure_available()` | `MissingSkillMotionError` |
| SkillMotion metadata is valid | `load_skillmotion()` | `ValueError` |
| Tracker spec is valid | `load_tracker_spec()` | `ValueError` |
| Runtime segment failures fail the command | `run_harness_sequence.py` | process exit code `1` |

### Required Validation Commands

The standard suite for this branch is:

```powershell
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_choreo_suite.py
G:\App\Miniconda\envs\gmt\python.exe scripts\compare_registry_vs_skillmotion.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py
G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --motion-source skillmotion
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_llm_only_task_plan_cleanup.py
G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_real_llm_planner_live_interface.py
```

For contract changes, this document should also be manually reviewed against:

```powershell
git status
git diff --stat
```

### Limitations

- There is no dedicated markdown lint script in the repository at this time.
- The validation suite proves current supported plans and demos, not arbitrary
  natural language planning.
- Planner-generated `structured_plan.yaml` is audit material; runtime proof is
  the generated YAML bundle and execution results.

## LLM Planner Plug-In Rule

Any LLM planner must obey this narrow insertion contract:

1. Accept natural language and emit only a structured skill-level plan.
2. Use the same skill spec fields documented above.
3. Select only skills that exist in an approved skill registry or in an explicit
   generator request that remains outside the runtime loop.
4. Pass through the existing converter to produce `sequence.yaml`,
   `skills.yaml`, `transitions.yaml`, and `harness.yaml`.
5. Pass `SkillMotionResolver.ensure_available()` before GMT starts.
6. Never produce qpos, qvel, MuJoCo actions, tracker commands, recovery
   decisions, or unchecked runtime configuration directly.
7. Never claim arbitrary language understanding unless a separate validated
   language layer exists.

The stable boundary for future work is therefore:

```text
LLM planner output == Structured Skill Spec / StructuredTaskPlan
```

Everything below that boundary remains owned by the existing CHOREO converter,
SkillMotion resolver, TrackerAdapter, monitor/recovery policy, and validation
suite.
