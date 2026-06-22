# 03_FULL_BODY_DIFFUSION_TO_G1_RETARGETING_PLAN.md

Engineering plan for the full-body diffusion -> Unitree G1 SkillMotion pipeline on
branch `20260613`. Grounded in the current repository. Planning only. High risk,
so it is split into a **dry-run interface**, an **MVP** (in-place full body), and a
later full implementation.

---

## 1. Target capability

Generate human skeleton motion from text via a diffusion model, retarget the full
body to the G1 `gmt_g1_23` qpos/qvel SkillMotion format, with proper root
trajectory, foot contact, joint limits, self-collision avoidance, and dynamics
feasibility, and export a candidate SkillMotion that can pass the Validation Gate
(File 4). The existing **upper-body wave** demo is the reusable nucleus; this plan
extends it to the full body in staged, validated increments.

---

## 2. Reusable parts in the current codebase (the right-hand wave demo)

- `middle_architecture/source_adapters/humanml3d_retarget.py`
  - `HumanML3DToG1UpperBodyRetargeter` — the working retarget kernel.
  - `HUMANML3D_22_JOINTS` (pelvis, spine, chest, neck, shoulders, elbows, wrists)
    and `G1_DOF_INDICES` (the full 23-DOF name->index map) — **reuse the joint
    maps directly**; the full-body retargeter extends them to legs/waist/left arm.
  - `load_joint_limits(xml_path, joint_names)` — reads G1 joint `range` from
    `assets/robots/g1/g1.xml`. **This is the JointLimitProjector data source.**
  - `UpperBodyWaveRetargetConfig`, `RetargetDiagnostics`, `_resample_frames`,
    `_smooth`, `_angle_between`, `_qvel_from_qpos` (uses
    `low_level_execution.gmt_tracking_runner._ReferenceSampler` to derive qvel
    consistently with the runner) — all reusable utilities.
- `middle_architecture/source_adapters/diffusion_motion.py`
  - `DiffusionMotionAdapter` (`generate`, `load_canonical_motion`,
    `load_raw_motion`, `convert`, `convert_file`, `export_raw`,
    `export_skillmotion`), `DiffusionSourceConfig.from_yaml`, `RawDiffusionMotion`,
    `SkillMotionExporter`. `export_raw` already blocks full-body export and prints
    the exact TODO this plan fulfills.
  - `RobotMotionNormalizer` path for diffusion that already emits robot qpos.
- `middle_architecture/source_adapters/diffusion_formats.py` /
  `diffusion_parsers.py` / `diffusion_retarget_registry.py`
  (`CanonicalHumanMotion`, `CanonicalRobotMotion`, `DiffusionMotionType`,
  `RetargeterRegistry`, `DiffusionRetargetingNotImplemented`). The full-body
  retargeter registers as a **new profile** in `RetargeterRegistry`.
- `scripts/diffusion/generate_mdm_motion.py` — the offline MDM generation entry.
- `configs/sources/diffusion_mdm.yaml`, `diffusion_mdm_wave_real.yaml`,
  `diffusion_unsupported_full_body.yaml` — config templates; the last one is the
  full-body slot to be enabled stage by stage.
- `middle_architecture/feature_extraction.py::populate_skillmotion_features`
  (foot contacts, boundary windows — reused for export + validation features).
- `middle_architecture/skill_motion.py` — `SkillMotion`, `save_skillmotion`,
  `SOURCE_TYPES` (`diffusion_generated`), `SKILL_TYPES` (`full_body`).
- Existing validation: `scripts/validation/validate_diffusion_retarget_upper_body.py`,
  `validate_diffusion_adapter_smoke.py`.

---

## 3. Target flow

```text
natural language motion description
  -> DiffusionMotionGenerator       (wraps scripts/diffusion/generate_mdm_motion.py)
  -> human skeleton motion          (CanonicalHumanMotion, humanml3d_22 / smpl_24)
  -> HumanMotionParser              (normalize/validate skeleton, units, fps)
  -> G1Retargeter                   (skeleton -> 23-DOF qpos targets)
  -> ContactAwareFootPlanner        (foot contact + sliding reduction)
  -> RootTrajectoryAdapter          (root xy/yaw/height/velocity adaptation)
  -> JointLimitProjector            (clip to g1.xml ranges, smooth)
  -> DynamicsFeasibilityChecker     (accel/jerk/torque-proxy + tracker followability)
  -> SkillMotionExporter            (qpos/qvel/features/tracker_audit)
  -> candidate SkillMotion (generated_motions/pending/<id>/)
  -> Validation Gate (File 4)
  -> approved SkillMotion
```

---

## 4. New modules to add

New package `middle_architecture/source_adapters/fullbody/`.

### 4.1 `DiffusionMotionGenerator` — `fullbody/diffusion_generator.py`
- Thin orchestration around `DiffusionMotionAdapter.generate()` +
  `load_canonical_motion()`. `generate(prompt, execute=False) -> GenerationResult`.
- Dry-run returns the argv + `model_availability` (never fabricates motion — same
  contract as the existing adapter `generate`).
- Exception: model absent -> `status="blocked"` with reason; raises nothing.

### 4.2 `HumanMotionParser` — `fullbody/human_motion_parser.py`
- `parse(canonical: CanonicalHumanMotion) -> ParsedHumanMotion` with validated
  `joints (N,J,3)`, `skeleton` ∈ {`humanml3d_22`,`smpl_24`}, `fps`, `root_traj`.
- Resamples to target fps via reused `_resample_frames`; validates joint count
  (>=22) and finiteness.
- Exception: wrong skeleton/shape -> `ValueError` (mirrors retargeter checks).

### 4.3 `G1Retargeter` — `fullbody/g1_retargeter.py`
- `class FullBodyG1Retargeter`, profile `full_body_v1`.
- `FullBodyRetargetConfig` (extends the upper-body config): controlled joints =
  all 23; per-joint gain + delta clamps; `base_pose_skill="stable_stand_bridge"`.
- `retarget(parsed, name, source_asset, source_metadata) -> (SkillMotion, RetargetDiagnostics)`
  — maps HumanML3D/SMPL limb vectors to G1 joint angles for legs, waist, both
  arms (extends `RIGHT_ARM_JOINTS` logic to all chains). Hands off root + feet to
  the planners below.
- Exception: unmapped skeleton joint -> `ValueError`; never silently zero-fills.

### 4.4 `ContactAwareFootPlanner` — `fullbody/foot_planner.py`
- `plan(parsed, qpos) -> FootPlan` detecting stance/swing per foot from human
  ankle height/velocity; pins stance-foot world position to remove sliding;
  outputs per-frame contact flags reused by `feature_extraction._foot_contacts`.
- Exception: degenerate (no detectable stance) -> warning + `low_confidence` flag,
  not a crash.

### 4.5 `RootTrajectoryAdapter` — `fullbody/root_adapter.py`
- `adapt(qpos, foot_plan) -> qpos` adjusting root xy/yaw/height so the supporting
  foot stays grounded and root height matches a feasible G1 stand band; smooths
  root velocity to the runner's derivation convention.

### 4.6 `JointLimitProjector` — `fullbody/joint_limit_projector.py`
- `project(qpos) -> qpos` clipping every DOF to `load_joint_limits(g1.xml, all 23)`
  then `_smooth`. Records per-joint clip counts in diagnostics.

### 4.7 `DynamicsFeasibilityChecker` — `fullbody/dynamics_checker.py`
- `check(skillmotion) -> FeasibilityReport` computing accel/jerk norms, max joint
  velocity, root velocity jumps (reusing the metric definitions already in
  `harness_orchestrator._write_metrics_summary` / `evaluation.py`), and a
  tracker-followability proxy. Soft thresholds -> `warnings`; hard -> `errors`.
- This is a *pre-tracker* gate; the real GMT rollout still happens in File 4.

### 4.8 `SkillMotionExporter` (full-body) — reuse `diffusion_motion.SkillMotionExporter`
- Calls `populate_skillmotion_features` then `save_skillmotion` into the candidate
  root. Sets `role.skill_type="full_body"`, `source.type="diffusion_generated"`,
  `tracker_audit.gmt_g1.status="not_run"` (Validation Gate fills it).

### 4.9 `FullBodyDiffusionPipeline` — `fullbody/pipeline.py`
- `class FullBodyDiffusionPipeline` orchestrating 4.1–4.8.
- `run_dryrun(prompt, source_config) -> PipelineDecision` (no generation) and
  `run(prompt, source_config, candidate_dir) -> CandidateResult` (MVP).
- Registers `full_body_v1` into `RetargeterRegistry` so
  `DiffusionMotionAdapter.convert` can route to it once enabled.

### 4.10 `scripts/diffusion/run_fullbody_retarget.py` (new CLI) — see §7.

---

## 5. Data conversion flow (human skeleton -> G1 qpos)

1. Diffusion -> `CanonicalHumanMotion.joint_positions (N,22,3)` world joints
   (HumanML3D) at source fps.
2. `HumanMotionParser` -> resample to `output_fps`, validate, extract root traj.
3. `G1Retargeter` -> per-chain limb vectors -> 23 joint angles; root quat/pos
   seeded from `stable_stand_bridge` base frame (as the upper-body kernel does).
4. `ContactAwareFootPlanner` + `RootTrajectoryAdapter` -> grounded root + feet.
5. `JointLimitProjector` -> clip + smooth to `g1.xml` ranges.
6. `_qvel_from_qpos` -> qvel `(N, 6+23)` consistent with the runner.
7. `DynamicsFeasibilityChecker` -> report.
8. `SkillMotionExporter` -> candidate SkillMotion (qpos `(N,30)`, qvel `(N,29)`,
   features.npz, tracker_audit.json, metadata.yaml).

---

## 6. Handling the hard parts

- **Human skeleton -> G1 joints**: reuse `HUMANML3D_22_JOINTS`/`G1_DOF_INDICES`;
  extend per-chain (hips/knees/ankles/waist/both shoulders+elbows) with gain +
  clamp constants validated stage by stage. Unmapped joints raise, never zero-fill.
- **Root position/yaw/height/velocity**: `RootTrajectoryAdapter`; height clamped
  to a feasible stand band; velocity derived with the runner's smoothing so it
  matches tracker expectations.
- **Foot contact consistency**: `ContactAwareFootPlanner` + reuse
  `feature_extraction._foot_contacts`; contact flags stored in features.
- **Foot sliding reduction**: pin stance-foot world xy across its contact span;
  diagnostic `foot_sliding` (already computed in metrics) used as acceptance gate.
- **Joint limit projection**: `JointLimitProjector` over all 23 DOF from
  `g1.xml`.
- **Self-collision**: `dynamics_checker` runs a coarse capsule/proximity check on
  body positions (from `local_body_pos` when available) as a warning-level gate in
  MVP; full mesh collision deferred.
- **Dynamics feasibility + tracker followability**: pre-tracker proxy here; the
  authoritative check is the real GMT rollout in File 4's Validation Gate.
- **Stand -> skill -> stand compatibility**: base pose seeded from
  `stable_stand_bridge`; the candidate must later pass File 4's
  `stable_stand_bridge -> skill -> stable_stand_bridge` (reusing
  `scripts/validate_stand_transitions.py`).

---

## 7. CLI design

```bash
# Stage interface dry-run: produce a pipeline decision + candidate plan, no gen:
python scripts/diffusion/run_fullbody_retarget.py \
  --source configs/sources/diffusion_unsupported_full_body.yaml \
  --prompt "a person turns in place and crouches" --dry-run

# MVP: retarget an already-generated raw human-joint file into a candidate:
python scripts/diffusion/run_fullbody_retarget.py \
  --source configs/sources/diffusion_unsupported_full_body.yaml \
  --raw generated_motions/raw/turn_crouch_raw_joints.npy \
  --candidate-root generated_motions/pending --profile full_body_v1
```

Prints: model availability, parsed skeleton stats, retarget diagnostics
(per-chain ranges, scale), foot/root/joint-limit/dynamics reports, and the
candidate path. Writes nothing into `skillmotion_library/`.

---

## 8. Test plan

- `scripts/validation/validate_fullbody_retarget_dryrun.py` — pipeline dry-run on
  `diffusion_unsupported_full_body.yaml` returns a `PipelineDecision` and never
  exports.
- `scripts/validation/validate_fullbody_retarget_mvp.py` — synthetic in-place
  HumanML3D fixture (extend `_synthetic_humanml3d_wave` from the existing upper-
  body validator) -> candidate SkillMotion with valid schema
  (`load_skillmotion`), 23 DOF, finite qpos/qvel, joint limits respected.
- `scripts/validation/validate_joint_limit_projector.py` — out-of-range input is
  clipped to `g1.xml` ranges.
- `scripts/validation/validate_foot_contact_planner.py` — sliding reduced vs
  unplanned baseline (lower `foot_sliding` metric).
- Reuse `validate_diffusion_retarget_upper_body.py` to prove the upper-body path
  still works (no regression).

---

## 9. Staged implementation roadmap

For each stage: Input / Output / Required modules / Reusable code / New files /
Validation / Failure conditions / Acceptance.

### Stage A: standing upper-body motion expansion
- **Input**: HumanML3D upper-body clips (wave, point, salute), no locomotion.
- **Output**: SkillMotion with arms/waist moving, legs/root fixed to stand.
- **Modules**: `HumanMotionParser`, extended `G1Retargeter` (both arms + waist).
- **Reusable**: `HumanML3DToG1UpperBodyRetargeter` almost verbatim; joint maps.
- **New files**: `fullbody/human_motion_parser.py`, `fullbody/g1_retargeter.py`.
- **Validation**: `validate_diffusion_retarget_upper_body.py` style + new wave/point.
- **Failure**: arm self-intersection; out-of-range shoulder.
- **Acceptance**: candidate passes schema + single-skill GMT rollout (File 4).

### Stage B: in-place full-body (turning, crouching, simple dance)
- **Input**: in-place HumanML3D clips, `requires_locomotion=False`.
- **Output**: full 23-DOF SkillMotion, root yaw/height varying, feet planted.
- **Modules**: + `ContactAwareFootPlanner`, `RootTrajectoryAdapter`,
  `JointLimitProjector`, `DynamicsFeasibilityChecker`.
- **Reusable**: `load_joint_limits`, `_qvel_from_qpos`, foot-contact features.
- **New files**: `fullbody/foot_planner.py`, `root_adapter.py`,
  `joint_limit_projector.py`, `dynamics_checker.py`, `pipeline.py`.
- **Validation**: `validate_fullbody_retarget_mvp.py` + stand->skill->stand.
- **Failure**: root drift, foot sliding above threshold, fall in rollout.
- **Acceptance**: in-place motions convert and pass File 4 Validation Gate.

### Stage C: locomotion (walking, side-stepping, circling)
- **Input**: locomotion HumanML3D clips.
- **Output**: SkillMotion with travelling root + alternating foot contacts.
- **Modules**: enhanced `RootTrajectoryAdapter` (travel) + gait-phase contact.
- **Reusable**: `walk_forward` SkillMotion as a reference profile/comparator.
- **New files**: `fullbody/gait_planner.py`.
- **Validation**: new `validate_fullbody_locomotion.py` (root path + contacts).
- **Failure**: foot skating, root velocity jumps, tracker loses contact.
- **Acceptance**: a generated walk passes single-skill rollout and is comparable
  to `walk_forward` metrics.

### Stage D: complex contact (kicking, jumping, fast dance)
- **Input**: high-dynamics clips.
- **Output**: candidate SkillMotion flagged high-risk.
- **Modules**: + self-collision + torque-proxy feasibility, flight-phase handling.
- **Reusable**: `kick_leg` SkillMotion as a contact reference.
- **New files**: `fullbody/contact_dynamics.py`.
- **Validation**: strict dynamics gate; most candidates expected to fail -> route
  to `manual_retarget`.
- **Failure**: infeasible dynamics, fall, self-collision.
- **Acceptance**: the pipeline correctly *rejects* infeasible motion with
  structured errors (no fabricated/unsafe SkillMotion reaches the planner).

---

## 10. Codex implementation tasks

1. Create `middle_architecture/source_adapters/fullbody/` package with the modules
   in §4; register `full_body_v1` in `RetargeterRegistry`.
2. Implement the **dry-run interface** first (`DiffusionMotionGenerator`,
   `FullBodyDiffusionPipeline.run_dryrun`, CLI `--dry-run`) — Milestone 4.
3. Implement the **Stage A + Stage B MVP** retarget (in-place full body) with
   `JointLimitProjector` + foot/root planners — Milestone 5.
4. Reuse `load_joint_limits`, `_resample_frames`, `_qvel_from_qpos`,
   `populate_skillmotion_features`, `save_skillmotion`; do not rewrite the
   upper-body kernel — extend it.
5. Add `scripts/diffusion/run_fullbody_retarget.py` writing only into
   `generated_motions/`.
6. Add the §8 validation scripts; keep the existing upper-body validation green.
7. Ensure every exported candidate has `tracker_audit.status="not_run"` so File 4
   owns the authoritative GMT rollout; never set a candidate as validated here.

**Codex handoff:** For full-body diffusion, implement **interfaces, schemas,
dry-run behavior, and tests first** (Milestone 4), then the in-place MVP
(Milestone 5). Keep RL as `future_rl` only (not in this pipeline). Every generated
SkillMotion must go to `generated_motions/pending/` and pass File 4's Validation
Gate before any planner registration — never write into `skillmotion_library/` or
mark a motion usable here. Preserve the upper-body wave demo and all default
behavior. After implementation, output: changed files, test results, known
limitations (Stages C/D incomplete; coarse self-collision; pre-tracker dynamics
proxy only), and recommended next steps.
