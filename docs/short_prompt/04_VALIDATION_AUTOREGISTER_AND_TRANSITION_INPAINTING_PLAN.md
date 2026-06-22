# 04_VALIDATION_AUTOREGISTER_AND_TRANSITION_INPAINTING_PLAN.md

Engineering plan for the unified Validation Gate, automatic skill registration,
and learning-based transition inpainting on branch `20260613`. Grounded in the
current repository. Planning only.

---

## 1. Target capability

A single entry that takes a candidate SkillMotion (from File 2/File 3) through the
full check stack — schema, features, joint limits, contact, single-skill rollout,
`stand -> skill -> stand`, tracker audit — emits an approval record, and on
approval writes the skill into `skillmotion_library/`, updates the skill registry,
and updates the planner skill config. Plus a transition generator that inpaints a
short bridging SkillMotion between two skills when the existing bridge/interp is
poor, validated through the same gate. Rollback on any failed step; the old bridge
stays the default fallback.

---

## 2. Current validation scripts (real locations, inputs, outputs, reusable parts)

- `scripts/validation/validate_skillmotion_schema.py` — validates every entry's
  metadata.yaml/qpos/qvel via `load_skillmotion` over `skillmotion_library/`.
  **Reuse as the schema stage.**
- `scripts/validation/validate_skillmotion_features.py` — `LIBRARY =
  skillmotion_library`; asserts entries exist and features are valid. **Reuse as
  the feature stage.**
- `scripts/validate_callable_skills.py` — `validate_single(skill_id, library_root,
  library_entry, gmt_config_path)`: `load_skillmotion` -> finite check -> slice +
  reanchor -> stand-ready stabilization reset -> **real GMT/MuJoCo single-skill
  rollout** -> `planner_safe = success and not fell`. Subprocess-isolated with
  timeout. **This is the single-skill rollout + tracker-audit stage, already
  written.**
- `scripts/validate_stand_transitions.py` — per skill, generates temp
  skills/sequence/transitions + harness and runs
  `scripts/run_harness_sequence.py` for `[stand_ready] -> skill ->
  stable_stand_bridge`; `_classify` -> `pass | single_skill_fail |
  stand_exit_fail`. **This is the stand->skill->stand stage, already written.**
- `scripts/validation/validate_callable_skill_configs.py` — validates final
  configs load, no failed skill leaks into planner, `walk_and_wave` primitives
  present. **Reuse as the post-registration config audit.**
- `scripts/build_final_skill_configs.py` / `build_validated_skill_configs.py` /
  `merge_skill_library.py` — existing config writers + library mover (shutil.move,
  manifests). **Reuse the writer logic for auto-registration.**
- `middle_architecture/feature_extraction.py::populate_skillmotion_features`,
  `middle_architecture/skill_motion.py::save_skillmotion` / `load_skillmotion`,
  `_validate_motion_object` (joint-limit-adjacent shape checks).
- Transition reuse: `middle_architecture/transition_registry.py`
  (`TransitionRegistry`, `TransitionSpec`), `transition_planner.py`
  (`TransitionPlanner`, `TransitionPlan`, skip-bridge criteria),
  `transition_builder.py` (`TransitionBuilder.build_interpolation_transition`,
  `build_bridge_body`, `build_bridge_post`, hermite/linear interp,
  `compute_transition_metrics`), `reference_ops.py`
  (`hermite_interpolate_reference_frames`, `interpolate_reference_frames`,
  `slice_motion_to_reference_frames`, `reanchor_*`).
- Transition metrics already computed in
  `harness_orchestrator._write_metrics_summary` (`seam_vel_delta`, `peak_jerk`,
  `auj`, `root_position_jump`, `phase_compatibility_score`, etc.) and
  `evaluation.py` — reuse as transition continuity checks.

---

## 3. New modules to add

New package `middle_architecture/validation_gate/` and
`middle_architecture/transition_inpainting/`.

### 3.1 `validation_gate/gate.py`
- `class ValidationGate`:
  - `__init__(self, gmt_config="configs/harness.yaml",
    library_root="skillmotion_library",
    pending_root="generated_motions/pending",
    quarantine_root="generated_motions/rejected", timeout=600)`.
  - `admit(self, candidate_dir: str) -> ApprovalRecord` — runs the staged checks
    in order, short-circuiting on hard failure, recording every stage.
  - Stage order (matches the target flow):
    `schema -> features -> joint_limits -> contact -> single_skill_rollout ->
    stand_skill_stand -> tracker_audit`.
  - Wraps existing scripts as library calls (preferred) or subprocess
    (`validate_callable_skills.validate_single`,
    `validate_stand_transitions._run_one`) for the GMT stages so isolation/timeout
    behavior is preserved.
- `class ValidationStageError(RuntimeError)`.
- Exception behavior: never raises out of `admit`; a stage crash becomes a
  `fail`/`error` entry in the record and routes the candidate to quarantine.

### 3.2 `validation_gate/checks.py`
- `check_schema(candidate_dir) -> CheckResult` (via `load_skillmotion`).
- `check_features(motion) -> CheckResult` (finite + required feature keys).
- `check_joint_limits(motion) -> CheckResult` (compare `motion.dof_pos` against
  `load_joint_limits("assets/robots/g1/g1.xml", all 23 joints)`; out-of-range ->
  fail with the offending joints).
- `check_contact(motion) -> CheckResult` (foot-contact consistency from features;
  excessive switches -> `warning`).
- `check_single_skill(...) -> CheckResult` (delegates to
  `validate_callable_skills.validate_single`).
- `check_stand_skill_stand(...) -> CheckResult` (delegates to
  `validate_stand_transitions._run_one` / `_classify`).
- Each returns `CheckResult(name, status ∈ {pass,warning,fail,error}, detail)`.

### 3.3 `validation_gate/registry_writer.py`
- `class ApprovedSkillRegistrar`:
  - `write_to_library(motion_or_dir) -> Path` — `shutil.move`/`save_skillmotion`
    into `skillmotion_library/generated/<skill_id>/` (a dedicated `generated/`
    namespace so curated vs generated stay separable).
  - `update_skill_registry()` — appends the approved entry to a generated skills
    table `configs/generated_callable_skills.yaml` (kept separate from the curated
    `final_callable_skills.yaml` to avoid clobbering hand-authored config).
  - `update_planner_config()` — only if the candidate passed
    `stand_skill_stand`; appends to `configs/generated_planner_skills.yaml`.
  - `rollback(token)` — reverses library write + config edits using a
    pre-edit snapshot.
- All writes are transactional: snapshot -> write library -> write registry ->
  write planner config; any failure triggers `rollback`.

### 3.4 `validation_gate/approval_record.py`
- `@dataclass ApprovalRecord` (serialized to JSON, see §4).
- `@dataclass ValidationResult` (the per-candidate check bundle).

### 3.5 `transition_inpainting/request.py`
- `@dataclass TransitionInpaintingRequest` (see §14).
- `from_runtime(from_skill, to_skill, from_state, to_state, duration_frames,
  method)`.

### 3.6 `transition_inpainting/generator.py`
- `class TransitionGenerator(Protocol)`: `generate(req) -> TransitionCandidate`.
- `class BaselineTransitionGenerator` — constrained interpolation reusing
  `TransitionBuilder._build_interp_frames` / `hermite_interpolate_reference_frames`
  with boundary velocity matching. Produces a `transition` SkillMotion
  (`role.skill_type="transition"`).
- `class DiffusionTransitionInpainter` — **interface stub** (raises
  `NotImplementedError`) with the same signature; documented extension point.

### 3.7 `transition_inpainting/exporter.py`
- `transition_candidate_to_skillmotion(candidate) -> SkillMotion` -> features ->
  `save_skillmotion` into `generated_motions/pending/transitions/<id>/`.

### 3.8 `transition_inpainting/cache.py`
- `class TransitionCache` keyed by `(from_skill, to_skill, duration_frames,
  method, state_hash)`; stores approved transition SkillMotion paths under
  `generated_motions/transitions/` with an index json.

### 3.9 Scripts
- `scripts/run_validation_gate.py` (CLI, see §7).
- `scripts/run_transition_inpainting.py` (CLI).

---

## 4. Core data structures

Approval record (matches the prompt example):

```json
{
  "skill_id": "generated_dance_001",
  "candidate_path": "generated_motions/pending/generated_dance_001",
  "checks": {
    "schema": "pass", "features": "pass", "joint_limits": "pass",
    "contact": "warning", "stand_skill_stand": "pass", "tracker_audit": "pass"
  },
  "approved": true,
  "approved_library_path": "skillmotion_library/generated/generated_dance_001",
  "planner_config_updated": true
}
```

`ValidationResult`: `{skill_id, candidate_path, checks: List[CheckResult],
single_skill_ok: bool, stand_transition_ok: bool, overall: pass|fail,
gmt_config, elapsed_sec}`.

`CheckResult`: `{name, status, detail, metrics?}`.

Transition request (matches the prompt example):

```json
{
  "from_skill": "walk_forward",
  "to_skill": "wave_right_hand",
  "from_state": {"qpos_last_frame": "...", "qvel_last_frame": "...", "contact": "left_stance"},
  "to_state": {"qpos_first_frame": "...", "qvel_first_frame": "...", "contact": "double_support"},
  "duration_frames": 30,
  "method": "baseline_or_diffusion_inpainting"
}
```

---

## 5. Candidate SkillMotion admission flow

```text
candidate SkillMotion (generated_motions/pending/<id>/)
  -> schema validation          (load_skillmotion)
  -> feature validation         (finite + required keys)
  -> joint limit validation     (g1.xml ranges)
  -> contact validation         (foot-contact consistency; warning-tolerant)
  -> single skill rollout       (validate_callable_skills.validate_single)
  -> stand skill stand          (validate_stand_transitions._run_one/_classify)
  -> tracker audit              (write tracker_audit.json into the entry)
  -> ApprovalRecord
       approved == (no hard fail) and single_skill_ok
  -> write to skillmotion_library/generated/<id>/
  -> update skill registry      (configs/generated_callable_skills.yaml)
  -> update planner config       (configs/generated_planner_skills.yaml, iff stand_skill_stand pass)
```

A candidate may be **callable-only** (passes single-skill, fails
stand->skill->stand) — registered in the callable config but withheld from the
planner config, exactly as `sem_fall_05` is handled today.

---

## 6. Failed candidate quarantine

`ValidationGate.admit` moves any candidate with a hard `fail`/`error` to
`generated_motions/rejected/<id>/` (`shutil.move`) and writes
`rejection_record.json` with the failing stage(s) and reasons. Nothing is deleted;
raw inputs are preserved (consistent with the project's no-delete-raw policy).

---

## 7. Rules for writing approved skills + auto-register + planner update + load-approved-only + rollback + report

- **Library write** (requirement 7): only after `approved==true`; target
  `skillmotion_library/generated/<skill_id>/`; entry keeps
  metadata/qpos/qvel/features/tracker_audit; `tracker_audit.gmt_g1.status`
  set to the real rollout result.
- **Auto registry update** (8): append to `configs/generated_callable_skills.yaml`
  with `single_skill_validated: true`, source traceability, and the approval
  record path.
- **Auto planner config update** (9): append to
  `configs/generated_planner_skills.yaml` only when `stand_skill_stand` passed.
- **Runtime loads approved only** (10): `SkillMotionResolver` /
  `SkillRegistry.from_yaml` read curated `final_*` + generated `generated_*`
  configs; never read from `generated_motions/pending` or `rejected`. A loader
  helper `load_active_planner_skills()` merges curated + generated, curated wins
  on name clash.
- **Rollback** (11): `ApprovedSkillRegistrar.rollback(token)` restores the
  pre-write snapshot of both config files and removes the
  `skillmotion_library/generated/<id>/` dir if it was newly created.
- **Validation report** (12): `outputs/validation_gate/<id>/approval_record.json`
  + a human-readable `report.md`; a roll-up
  `outputs/validation_gate/summary.{csv,json}`.

CLI:

```bash
python scripts/run_validation_gate.py \
  --candidate generated_motions/pending/generated_dance_001 \
  --gmt-config configs/harness.yaml --register

python scripts/run_validation_gate.py --candidate <dir> --dry-run   # checks only, no writes
```

---

## 8. Transition inpainting

- **Reusable** (13): `TransitionBuilder` interp/bridge builders,
  `TransitionPlanner` skip-bridge criteria, `compute_transition_metrics`,
  `reference_ops` interpolation. The baseline generator is essentially the
  existing interpolation path packaged as a standalone, cacheable SkillMotion.
- **Request schema** (14): §4 / `TransitionInpaintingRequest`.
- **TransitionGenerator interface** (15): §3.6 Protocol.
- **Baseline generator** (16): `BaselineTransitionGenerator` — constrained
  hermite interpolation between `from_state.qpos_last_frame` and
  `to_state.qpos_first_frame` with boundary velocity matching; outputs a
  `transition`-role SkillMotion of `duration_frames`.
- **Diffusion inpainting extension** (17): `DiffusionTransitionInpainter` stub
  (same signature, `NotImplementedError`), ready for a learned backend.
- **Export flow** (18): `transition_candidate_to_skillmotion` ->
  `populate_skillmotion_features` -> `save_skillmotion` into pending.
- **Transition validation** (19): joint continuity, velocity continuity, contact
  continuity, tracker audit — reuse `compute_transition_metrics` thresholds
  (`seam_vel_delta`, `peak_jerk`, `root_position_jump`,
  `phase_compatibility_score`) + a real GMT rollout of `from -> transition -> to`
  through the same Validation Gate.
- **Transition cache** (20): `TransitionCache` keyed as §3.8; approved transitions
  reused across runs.
- **Runtime selection policy** (21): a new `transition_inpainting` config block in
  `configs/harness.yaml` (default `enabled: false`). When enabled,
  `HarnessOrchestrator` consults `TransitionCache` for the
  `(previous_skill, item.skill)` pair; uses a cached approved transition if its
  measured continuity beats the configured bridge/interp, else falls back to the
  existing `TransitionRegistry` + `TransitionPlanner` path. **Default behavior is
  unchanged** because the block defaults to disabled.

Transition inpainting flow:

```text
skill A end state -> TransitionInpaintingRequest -> TransitionGenerator
  -> candidate transition SkillMotion -> Validation Gate
  -> runtime transition execution -> skill B start state
```

---

## 9. Files to modify

| File | Why | Preserve behavior |
| --- | --- | --- |
| `middle_architecture/harness_orchestrator.py` | Optional `TransitionCache` lookup before the existing transition build. | Gated by `config["transition_inpainting"]["enabled"]` (default false). When disabled, the current `transition_registry.get` + `transition_planner.plan` + `transition_builder` path runs byte-for-byte. |
| `middle_architecture/motion_resolver.py` | Teach `required_skill_names`/resolution to also accept `configs/generated_planner_skills.yaml`. | Additive; default configs unchanged. |
| `scripts/run_harness_sequence.py` | Optionally load merged curated+generated skills. | Default `--skills configs/skills.yaml` unchanged. |
| `scripts/validation/validate_choreo_suite.py` | Add gate + transition checks. | Append-only to COMMANDS. |
| `.gitignore` | Ignore `generated_motions/`. | Additive. |

No changes to `skill_motion.py` schema, `matcher.py`, or the tracker.

---

## 10. Call flow (end-to-end with File 2/3)

```text
missing skill -> source selector -> candidate generator (File 2/3)
  -> generated_motions/pending/<id>/
  -> ValidationGate.admit -> ApprovalRecord
       approved -> ApprovedSkillRegistrar (library + registry + planner config)
       rejected -> generated_motions/rejected/<id>/
  -> SkillRetriever now resolves the new skill -> original task continues
```

---

## 11. Test plan

- `scripts/validation/validate_validation_gate.py` — feed a known-good candidate
  (copy of an existing `skillmotion_library/` entry into a temp pending dir) ->
  `approved=true`, all stages pass; feed a corrupted-qpos candidate -> quarantined
  with the failing stage recorded.
- `scripts/validation/validate_autoregister.py` — approval writes
  `skillmotion_library/generated/<id>/`, appends to
  `generated_callable_skills.yaml` and (for a stand-passing skill)
  `generated_planner_skills.yaml`; `rollback` fully reverts both.
- `scripts/validation/validate_load_approved_only.py` — runtime loader merges
  curated + generated and never reads `pending`/`rejected`.
- `scripts/validation/validate_transition_inpainting.py` — `BaselineTransitionGenerator`
  on a `walk_forward -> wave_right_hand` request yields a transition SkillMotion
  passing continuity checks; `DiffusionTransitionInpainter` raises
  `NotImplementedError`.
- `scripts/validation/validate_transition_cache.py` — cache hit reuses an approved
  transition; orchestrator falls back to the old bridge when disabled.
- Regression: existing `validate_callable_skill_configs.py`,
  `validate_stand_transitions.py`, `validate_choreo_suite.py`,
  `plan_choreo_task.py --task walk_and_wave` stay green.

---

## 12. Acceptance criteria

1. A candidate SkillMotion is validated through one unified entry
   (`ValidationGate.admit`) producing an `ApprovalRecord` with all seven stages.
2. Approved skills are written into `skillmotion_library/generated/` and appended
   to the generated registry; planner config updates only on `stand_skill_stand`
   pass.
3. Failed candidates are quarantined to `generated_motions/rejected/` with reasons;
   nothing is deleted.
4. Rollback fully reverts a failed/partial registration (library dir + both
   config files).
5. Runtime loads approved skills only; `pending`/`rejected` are never runtime
   inputs.
6. `BaselineTransitionGenerator` produces a continuity-passing transition;
   diffusion inpainting is interface-only; the old bridge remains the default
   fallback and current runs are unchanged.

---

## 13. Codex implementation tasks

1. Create `middle_architecture/validation_gate/` (`gate.py`, `checks.py`,
   `registry_writer.py`, `approval_record.py`) wrapping the existing
   `validate_callable_skills.validate_single` and
   `validate_stand_transitions._run_one/_classify` for the GMT stages.
2. Implement transactional `ApprovedSkillRegistrar` (snapshot -> write -> rollback)
   targeting `skillmotion_library/generated/`, `configs/generated_callable_skills.yaml`,
   `configs/generated_planner_skills.yaml`.
3. Add `scripts/run_validation_gate.py` (`--candidate`, `--gmt-config`,
   `--register`, `--dry-run`) and the validation report writer under
   `outputs/validation_gate/`.
4. Create `middle_architecture/transition_inpainting/` (`request.py`,
   `generator.py` with `BaselineTransitionGenerator` + `DiffusionTransitionInpainter`
   stub, `exporter.py`, `cache.py`) reusing `TransitionBuilder` /
   `reference_ops` / `compute_transition_metrics`.
5. Add a default-disabled `transition_inpainting` block to `configs/harness.yaml`
   and the gated `TransitionCache` lookup in `HarnessOrchestrator`.
6. Add a `load_active_planner_skills()` merge helper and teach
   `SkillMotionResolver` to read generated configs.
7. Add the §11 validation scripts; wire into `validate_choreo_suite.py`; add
   `generated_motions/` to `.gitignore`.

**Codex handoff:** Implement Milestone 3 (Validation Gate + Auto Register) right
after Milestones 1–2, then Milestone 6 (transition inpainting MVP). Implement the
diffusion transition inpainter as interface + stub + tests only. Keep RL out
(`future_rl` lives in File 2). Validate every candidate before any planner
registration — the gate is the only path into `skillmotion_library/` and the
planner configs. Preserve current default behavior: the transition cache and
generated-config loading are opt-in and off by default, so existing runs and
`walk_and_wave` are unchanged. After implementation, output: changed files, test
results, known limitations (baseline transition only; coarse contact check;
diffusion inpainting stubbed), and recommended next steps (learned inpainting;
richer feasibility gating; promote generated skills into curated `final_*` after
human review).
