# CHOREO Project Summary and Architecture

> Current status note (2026-06-16): the active branch has been cleaned to the
> final current scope. The old Registry runtime path is removed; qpos clips are
> offline import sources only. The historical `--motion-source registry` CLI
> argument has also been removed. Future-only
> prototype code for full-body diffusion retargeting, learned transition
> inpainting, registry A/B reports, and report rendering has been removed from
> active code. Use `Documentation.md` and `PROJECT_STRUCTURE.md` for the current
> validation state.

## Project Goal

CHOREO upgrades HumaSkill from a fixed qpos-clip execution workflow into a motion-source-agnostic runtime for composing, tracking, validating, and reporting robot skills on Unitree G1. The target runtime contract is conservative: every executable motion must become a tracker-compatible SkillMotion entry before it is used by GMT / MuJoCo.

The current branch is `20260613`. The active runtime consumes SkillMotion
entries. The old qpos Registry runtime and its command-line alias are no longer
active.

## Current Baseline

The original framework already had a YAML skill registry, qpos clips under `assets/motions/`, a sequence runner, transition configuration, and a GMT-based low-level tracker for Unitree G1. The CHOREO work now uses qpos clips as offline import sources, then executes through a structured SkillMotion library plus adapters for additional motion sources.

The GMT tracker contract remains:

- Robot: Unitree G1.
- DOF: `23`.
- DOF order: `gmt_g1_23`.
- Runtime control: 50 Hz.
- `qpos`: `(N, 30)` = root position `(3)` + root quaternion `xyzw` `(4)` + DOF positions `(23)`.
- `qvel`: `(N, 29)` = root linear velocity `(3)` + root angular velocity `(3)` + DOF velocities `(23)`.

## Completed Modules

CHOREO has implemented the core runtime upgrade:

- SkillMotion schema, loader, saver, validation, and library adapter.
- qpos-clip conversion through `QposClipAdapter`.
- RL rollout conversion through `RLPolicyRolloutAdapter`.
- diffusion source ingestion through `DiffusionMotionAdapter`.
- HumanML3D-to-G1 upper-body retargeting through `upper_body_wave_v1`.
- `TrackerSpec` and `GMTTrackerAdapter` wrapper around the existing GMT runner.
- flag-gated SkillMotion runtime path via `--motion-source skillmotion`.
- tracker-aware entry matching and transition planning.
- execution monitor and recovery manager with log-only default behavior plus conservative executable-recovery design.
- rule-based top-level task planner MVP that maps supported task names/simple
  instructions into structured skill plans and executable CHOREO YAML bundles.
- LLM planner interface with deterministic mock mode and explicit API-key-gated
  real LLM mode. Live LLM use only requires a valid API key and the
  `--planner real_llm --llm-live` flag.
- frozen planner-to-runtime interface contracts in
  `CHOREO_Interface_Contract.md`; future LLM planners must stop at the
  Structured Skill Spec / `StructuredTaskPlan` boundary and reuse the existing
  converter, resolver, TrackerAdapter, monitor/recovery policy, and validation
  gates.
- validation gate and generated-config registration interfaces for candidate
  SkillMotion admission.

## Multi-source Motion Support

Current source categories converge into SkillMotion:

- `qpos_clip`: legacy GMT qpos clips from `assets/motions/`, converted by `QposClipAdapter`.
- `rl_rollout`: offline policy rollouts, including `rl_stabilize_stand`, converted by `RLPolicyRolloutAdapter`.
- `diffusion_generated`: raw diffusion outputs ingested by `DiffusionMotionAdapter`
  through format detection and parser selection. Current supported paths are
  HumanML3D/MDM 22-joint output via `upper_body_wave_v1`, and direct G1 robot
  qpos via `RobotMotionNormalizer` when complete metadata is present.
- synthetic HumanML3D fixture: kept only for retargeter and adapter validation.
- future source types: teleop demos, optimized motion, datasets such as G1-retargeted LAFAN1, and additional adapters.

The important boundary is that source adapters are responsible for producing honest SkillMotion data. The runtime should not infer or fabricate G1 qpos from an unsupported source format.

## SkillMotion Interface

A SkillMotion entry is a directory under `skillmotion_library/` containing:

- `metadata.yaml`
- `qpos.npy`
- `qvel.npy`
- `features.npz`
- `tracker_audit.json`
- optional `local_body_pos.npy`

The metadata records identity, source provenance, role, entry/exit windows, semantic notes, tracking metadata, recovery metadata, trajectory layout, and array file names. Source and role are separate: a motion can come from qpos clips, RL rollout, or diffusion while still being a locomotion, stabilization, recovery, upper-body gesture, transition, or full-body skill.

The library currently includes legacy qpos-derived entries such as `walk_forward`, `kick_leg`, `crouch_down`, `stand_up`, and `stable_stand_bridge`; an RL rollout entry `rl_stabilize_stand`; the synthetic diffusion fixture `diffusion_wave_right_hand`; and the real MDM upper-body demo `diffusion_mdm_wave_right_hand`.

## TrackerAdapter Interface

`configs/trackers/gmt_g1.yaml` defines a `TrackerSpec` for GMT G1: tracker type, robot, DOF, action dimension, PD gains, normalization, entry conditions, exit conditions, and fallback metadata. `GMTTrackerAdapter` wraps `GMTTrackingRunner` and exposes canonical state/reference/action boundaries without modifying GMT internals.

This wrapper keeps the low-level tracker stable while allowing CHOREO to route
SkillMotion library entries into the same execution surface.

## Tracker-aware Motion Composition

CHOREO composes skills through:

- pose-search or static entry matching.
- transition planning with diagnostics.
- bridge transitions such as `stable_stand_bridge`.
- Hermite interpolation for configured short transitions.
- reference re-anchoring to the current robot state.
- future-reference windows for tracker continuity.

The transition layer records diagnostics such as contact compatibility, velocity continuity, root jumps, phase compatibility, peak jerk, and accumulated jerk. The current compatibility output shows the deprecated registry CLI alias and the explicit SkillMotion path both pass on the tested walk-kick-crouch-stand sequence.

## Recovery-aware Execution

The execution monitor checks fall detection, low success margin, excessive tilt, high tracking error, and transition velocity warnings. The recovery manager defaults to log-only recommendations, so the validated behavior is conservative.

The newer recovery design can gate executable recovery only when enabled and only when all safety gates pass: event type, safe recovery SkillMotion metadata, live robot state thresholds, and attempt budgets. Preferred recovery candidates include `rl_stabilize_stand` and `stable_stand_bridge`, both targeting a stand-ready safe state. This is intentionally separate from normal skill tracking so recovery does not silently alter validated old-path behavior.

## Evaluation and Logs

The evaluation layer writes per-segment `result.json`, `execution_log.json`,
`run_summary.json`, `summary_metrics.json`, and `recovery_events.json`.

The old registry A/B report generator and visual report renderer have been
removed from active code to keep the final branch focused. Historical report
artifacts may remain under `outputs/`, but they are not part of the current
runtime or validation surface.

## Rule-Based Task Planner MVP

The top-level planner is deliberately small and rule-based. It supports:

- `walk_and_wave`
- `walk forward and wave right hand`
- `wave_right_hand`
- `walk_then_stand`

For `walk_and_wave`, it emits:

```text
walk_forward -> rl_stabilize_stand -> diffusion_mdm_wave_right_hand -> stand_ready
```

The sequence covers the three current motion-source families after export into
SkillMotion: qpos clip (`walk_forward`), RL rollout (`rl_stabilize_stand`), and
real MDM diffusion (`diffusion_mdm_wave_right_hand`). `stand_ready` is a logical
skill name mapped to the `stable_stand_bridge` SkillMotion entry.

The CLI is:

```bash
python scripts/plan_choreo_task.py --task walk_and_wave
python scripts/plan_choreo_task.py --task walk_and_wave --execute
```

It writes `structured_plan.yaml`, `sequence.yaml`, `skills.yaml`,
`transitions.yaml`, and `harness.yaml` under `outputs/task_plans/<task_id>/`.

## Real Diffusion Integration Status

The diffusion status has two distinct entries:

- `skillmotion_library/diffusion_wave_right_hand/` is a synthetic HumanML3D fixture. Its metadata explicitly sets `synthetic_fixture: true` and says it is for retargeter validation only.
- `skillmotion_library/diffusion_mdm_wave_right_hand/` is a real pretrained-MDM upper-body right-hand wave demo. It was generated from the 50-step MDM checkpoint, loaded as HumanML3D 22-joint positions, retargeted through `upper_body_wave_v1`, and exported as G1 SkillMotion.

The real MDM entry is still narrow. It is upper-body-only: root, lower body, waist, and left arm remain fixed to `stable_stand_bridge`; only right shoulder pitch/roll/yaw and right elbow are driven by the diffusion output. This is not full-body diffusion-to-G1 support.

Unsupported diffusion profiles still raise `DiffusionRetargetingNotImplemented`. That is correct behavior until full HumanML3D/SMPL/AMASS/BVH-to-G1 retargeting exists.

## Semantic Library And Skill Promotion (2026-06-15)

Two later passes extended the LAFAN1 material handling on branch `20260613`:

- **Semantic segmentation** (`middle_architecture/motion_segmentation/`,
  `scripts/segment_motion_semantic.py`): replaced the fixed 8-second LAFAN1
  windows with 2446 variable-length heuristic segments in
  `skillmotion_library_semantic/`, cut at stable/low-activity moments. The 952
  fixed `lafan1_g1_seg_*` entries were archived (moved) to
  `archive/fixed_8s_lafan1_segments_before_semantic/`. See
  `CHOREO_Semantic_Segmentation_Report.md`.
- **Semantic skill promotion** (`scripts/promote_semantic_skills.py`): curated a
  small representative set of 53 skills from those segments (22 planner-ready,
  15 retrieval-only, 16 runtime-review-needed) into
  `configs/semantic_planner_skills.yaml` and
  `outputs/semantic_skill_promotion/`. See
  `CHOREO_Semantic_Skill_Promotion_Report.md`.

Both passes are heuristic (no full semantic recognition) and are NOT MuJoCo
tracking-validated. The curated YAML uses lightweight references (no qpos/qvel
duplication), is optional, and is not auto-loaded by the runtime, so existing
demos and `walk_and_wave` are unchanged. LAFAN1 remains CC BY-NC-ND 4.0; review
before redistribution. An LLM planner consuming the curated retrieval set is
future work.

## Current Architecture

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
    A3 --> D1["Format Detector + Parser"]
    D1 --> R1["HumanML3D Retargeter upper_body_wave_v1"]
    S4["Synthetic HumanML3D Fixture"] --> A3
    S6["Robot qpos Diffusion Output"] --> A3
    D1 --> R2["RobotMotionNormalizer"]
    S5["Future Teleop / Future Sources"] --> A4["Future SourceAdapters"]

    A1 --> SM["SkillMotion Export"]
    A2 --> SM
    R1 --> SM
    R2 --> SM
    A4 --> SM
    SM --> LIB

    MISS["Missing Library Skill"] -. "resolver returns generator/import hint" .-> S1
    MISS -. "resolver returns generator/import hint" .-> S2
    MISS -. "resolver returns generator/import hint" .-> S3
```

## Architecture Layers

### 1. Task / Sequence Layer

Sequences are YAML files under `configs/sequences/`. A sequence names skills, and `task_plan.skill_plan` loads them into a structured plan. Today this is predefined YAML. The architecture leaves room for a future language planner that emits the same structured skill specification instead of directly controlling the tracker.

### 2. Motion Source Layer

Motion can come from qpos clips, offline RL rollouts, real MDM diffusion outputs, synthetic fixtures for tests, and future teleop or external dataset sources. Sources do not directly enter GMT unless they already match the tracker contract; otherwise an adapter must convert or retarget them.

### 3. SourceAdapter Layer

`QposClipAdapter` converts existing GMT qpos clips. `RLPolicyRolloutAdapter` converts offline policy recordings. `DiffusionMotionAdapter` ingests raw diffusion outputs and only exports SkillMotion for supported retarget profiles. `HumanML3DToG1UpperBodyRetargeter` implements the current `upper_body_wave_v1` right-arm-only retargeting MVP. Future adapters should follow the same pattern and avoid invasive runtime rewrites.

### 4. SkillMotion Layer

SkillMotion is the normalized storage and metadata boundary. It stores qpos, qvel, extracted features, optional local body positions, tracker audit, provenance, role, entry/exit windows, tracking metadata, and recovery metadata. This layer is where source truth is recorded: real diffusion output, synthetic fixture, RL rollout, or qpos clip.

### 5. Motion Library / Lookup Layer

`SkillMotionLibraryAdapter` resolves skill names to library entries and exposes them as GMT-compatible motion objects. The active runtime uses this adapter for execution. The deprecated `--motion-source registry` CLI option has been removed.

### 6. Tracker-aware Composition Layer

The matcher selects entry frames from the current robot state. The transition planner decides whether to keep a configured transition, use a bridge, or use short interpolation. The transition builder emits reference frames and diagnostics for contact, velocity, heading, root, and joint continuity.

### 7. Execution Layer

`GMTTrackingRunner` owns MuJoCo simulation, policy inference, PD target generation, observation construction, fall checks, and segment metrics. `TrackerAdapter` and `GMTTrackerAdapter` wrap that runner behind canonical CHOREO types: `CanonicalRobotState`, `CanonicalReference`, and canonical actions.

### 8. Monitoring and Recovery Layer

`ExecutionMonitor` turns metrics and final state into structured events. `RecoveryManager` turns those events into log-only recommendations by default, or gated executable recovery decisions when explicitly enabled. Recovery SkillMotion entries must be role-gated and target a safe state, and resumed execution is re-matched from the recovered state.

### 9. Evaluation / Log Layer

The validation layer runs schema, feature, planner, source-selector, candidate,
validation-gate, tracker-adapter, monitor, and runtime checks. Per-segment logs
and summaries remain under `outputs/`; report generation/rendering scripts are
not part of the final active code.

## Validation Results

The latest recorded validations in `Documentation.md` and generated outputs report:

- `scripts/validation/validate_choreo_suite.py`: passed.
- `scripts/run_harness_sequence.py`: default SkillMotion runtime all tested segments successful.
- `scripts/run_harness_sequence.py --motion-source skillmotion`: SkillMotion path all tested segments successful.
- `scripts/validation/validate_diffusion_adapter_smoke.py`: passed.
- `scripts/validation/validate_diffusion_retarget_upper_body.py`: passed.
- `scripts/validation/validate_skillmotion_schema.py`: passed.
- `scripts/validation/validate_skillmotion_features.py`: passed.
- real MDM demo `demo_diffusion_mdm_wave_real` under `--motion-source skillmotion`: 2 segments successful, no failed segments.
- `scripts/validation/validate_task_planner_mvp.py`: passed.
- `scripts/plan_choreo_task.py --task walk_and_wave --execute`: generated YAML executed successfully, covering qpos, RL rollout, and real MDM diffusion SkillMotion.
- `scripts/validation/validate_project_cleanup_scope.py`: passed, confirming
  future-only full-body/transition-inpainting prototypes and deprecated report
  scripts are absent from active code.

Known validation warning: the default SkillMotion run can warn that `skill_003_crouch_down` has low success margin `0.2813` against the conservative warning threshold `0.3000`. It remains above the success criterion and is documented as a known baseline warning.

## Known Limitations

- Full-body HumanML3D/SMPL/AMASS/BVH-to-Unitree-G1 retargeting is not implemented.
- Current diffusion execution is a real MDM upper-body right-hand wave only, not general text-to-G1 skill generation.
- The lower body, waist, root, and left arm are fixed to a stand-ready base pose during `upper_body_wave_v1`.
- Real MDM repo, checkpoint, CLIP cache, venv, wheels, and raw `results.npy` are local external artifacts and should stay gitignored.
- SkillMotion playability metadata may still say `not_run` even when separate runtime validation outputs prove a demo run passed.
- Recovery execution remains conservative and disabled by default in the main harness config.

## Next Steps

The next technical work should focus on capability expansion without weakening the proven compatibility path:

- Implement a full-body G1 retargeting route for HumanML3D/SMPL/AMASS/BVH in a
  future branch only when it can honestly export valid G1 SkillMotion.
- Add a new source adapter for a G1-native dataset such as Unitree LAFAN1 retargeting, including a documented full-G1-to-`gmt_g1_23` mapping.
- Promote tracker audit updates so validated demo runs can write playability status back into SkillMotion metadata when appropriate.
- Keep unsupported diffusion profiles blocked until they can honestly produce `(N,30)` qpos and `(N,29)` qvel in `gmt_g1_23` order.
