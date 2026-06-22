# 02_MISSING_MOTION_GENERATION_AND_SOURCE_SELECTION_PLAN.md

Engineering plan for the missing-motion generation loop and the Motion Source
Selector on branch `20260613`. Grounded in the current repository. Planning only.

---

## 1. Target capability

When the Skill Retriever (File 1) reports a skill as **missing**, choose an
appropriate motion source, drive a candidate-generation pipeline, export a
candidate SkillMotion to a quarantine directory, and (after the Validation Gate
in File 4 approves it) register it so the original task can continue. This file
owns the **decision + candidate-export** half; the admission/registration half is
File 4. RL is interface-only (`future_rl`).

---

## 2. Reusable parts in the current codebase

- `middle_architecture/motion_resolver.py`
  - `MotionResolveRecord` already carries `source_type`, `source_config`,
    `generator_hint`, `message` — this **is** the missing-skill result format.
  - `SkillMotionResolver._build_source_index()` / `_source_hints()` already scan
    `configs/sources/*.yaml` and emit a per-skill `generator_hint` command. The
    selector reuses this index to know which generator a source maps to.
- `configs/sources/` (existing source descriptors the selector reads):
  `qpos_clip_import.yaml`, `diffusion_mdm.yaml`, `diffusion_mdm_wave_real.yaml`,
  `diffusion_humanml3d_fixture.yaml`, `diffusion_robot_qpos_example.yaml`,
  `diffusion_unsupported_full_body.yaml`, `rl_rollout_example.yaml`,
  `rl_rollout_gmt_stand.yaml`.
- Candidate generators that already exist (wrap, don't rewrite):
  - `scripts/convert_qpos_clips_to_skillmotion.py` (qpos_clip source ->
    SkillMotion).
  - `middle_architecture/source_adapters/diffusion_motion.py`
    `DiffusionMotionAdapter` with `DiffusionSourceConfig.from_yaml`,
    `.generate(execute=)` (returns `dry_run`/`blocked`/`ran`/`failed`),
    `.convert_file(...)` (returns `converted`/`blocked_*`), `SkillMotionExporter`.
    Source enum already includes `output_representation`
    (`human_joints`/`robot_qpos`/`unknown`) and supported retarget profile
    `upper_body_wave_v1`.
  - `scripts/rollout_rl_policy_to_skillmotion.py` (RL — kept behind `future_rl`).
- `middle_architecture/skill_motion.py`
  - `SOURCE_TYPES = {qpos_clip, rl_rollout, diffusion_generated, teleop_demo,
    manual_clip, optimized_motion}` (the SkillMotion-level source-type enum the
    selector must map onto).
  - `save_skillmotion` / `load_skillmotion` for candidate export + reload.
- `middle_architecture/feature_extraction.py::populate_skillmotion_features`
  (every candidate must be feature-populated before export, as the existing
  retargeter does).

---

## 3. New modules to add

Isolated under `middle_architecture/motion_generation/`.

### 3.1 `middle_architecture/motion_generation/missing_skill.py`
- `@dataclass MissingSkillRequest`:
  `intent: str`, `canonical_skill: str`, `params: Dict[str, Any]`,
  `task_context: TaskContext`, `constraints: GenerationConstraints`,
  `library_matches: List[str]`.
- `@dataclass TaskContext`: `previous_skill: Optional[str]`,
  `next_skill: Optional[str]`, `requires_locomotion: bool`,
  `requires_contact_change: bool`.
- `@dataclass GenerationConstraints`: `robot="Unitree G1"`, `runtime="CHOREO"`,
  `must_return_to_stand: bool`.
- `from_retrieval_record(record, step, task_context)` classmethod — builds a
  request directly from File 1's `SkillRetrievalRecord` + `LLMSkillStep`.

### 3.2 `middle_architecture/motion_generation/source_selector.py`
- `class MotionSource(str, Enum)`: `existing_library`, `qpos_clip`,
  `diffusion_upper_body`, `diffusion_full_body`, `manual_retarget`, `future_rl`,
  `unsupported`.
- `@dataclass SourceDecision`: `source_type: MotionSource`, `confidence: float`,
  `risk_level: str` (`low|medium|high`), `reason: str`,
  `required_pipeline: List[str]`, `fallback_source: MotionSource`.
- `class RuleBasedSourceSelector`:
  - `__init__(self, source_config_dir="configs/sources", planner_skills_config="configs/final_planner_skills.yaml")`
    — builds the same source index as `SkillMotionResolver`.
  - `select(self, request: MissingSkillRequest) -> SourceDecision`.
  - Decision logic (requirement 3), evaluated in order:
    - `library_matches` non-empty -> `existing_library` (confidence high, risk
      low). Defensive: retriever should have caught this.
    - a `configs/sources/*.yaml` qpos clip provides the intent ->
      `qpos_clip` (risk low/medium).
    - upper-body-only gesture, `requires_locomotion=False`,
      `requires_contact_change=False` (wave/point/salute) ->
      `diffusion_upper_body` (reuses `upper_body_wave_v1`; risk medium).
    - in-place or locomotion full-body, expressive, no library match ->
      `diffusion_full_body` (risk high), `fallback_source=manual_retarget`.
    - high-dynamics contact (jump/flip) currently unsupported ->
      `unsupported` with `fallback_source=manual_retarget`.
  - `future_rl` is **never auto-selected** in this round; only reachable when a
    caller explicitly forces it, and even then routes to the interface stub.
  - Exception behavior: never raises; an unmappable intent returns
    `MotionSource.unsupported` with a populated `reason`.
- `class LearnedSourceSelector` (interface stub): same `.select` signature,
  `__init__(model_path=None)`, raises `NotImplementedError` until a learned
  policy exists. Documented extension point (requirement: future learned
  selector).

### 3.3 `middle_architecture/motion_generation/candidate_generator.py`
- `class CandidateGenerator` — dispatches a `SourceDecision` to a concrete
  backend and writes a **candidate** SkillMotion into a temp dir (never directly
  into `skillmotion_library/`).
- `@dataclass CandidateResult`: `status` (`generated|dry_run|blocked|failed`),
  `candidate_path: Optional[str]`, `source_type: MotionSource`,
  `metadata: Dict[str, Any]`, `errors: List[str]`.
- Backends (thin wrappers, no rewrites):
  - `qpos_clip` -> shell out to `scripts/convert_qpos_clips_to_skillmotion.py`
    with `--output <temp_candidate_root>`.
  - `diffusion_upper_body` -> `DiffusionMotionAdapter(...).convert_file(...)` /
    `export_skillmotion(...)` into the temp root.
  - `diffusion_full_body` -> calls File 3's `FullBodyDiffusionPipeline`
    (dry-run/MVP); when unavailable returns `status="blocked"`.
  - `manual_retarget` -> writes a TODO manifest (human-in-the-loop), no qpos
    fabricated.
  - `future_rl` -> returns `status="blocked"`, `reason="future_rl_interface_only"`.
- Exception behavior: backend failure -> `CandidateResult(status="failed", errors=[...])`;
  never partially writes into the live library.

### 3.4 `middle_architecture/motion_generation/candidate_store.py`
- Temp/quarantine directory management (requirement 5):
  - `pending_root = "generated_motions/pending"`,
    `rejected_root = "generated_motions/rejected"`.
  - `new_candidate_dir(skill_id) -> Path` (e.g.
    `generated_motions/pending/<skill_id>/`).
  - `write_generation_record(dir, record)` -> `generation_record.json`
    (requirement 9: stores `prompt`, `model_name`, `source_type`,
    `retarget_method`, `validation_result` placeholder, `created_at`).
- `generated_motions/` is added to `.gitignore` (large, regenerable).

### 3.5 `scripts/select_motion_source.py` (new CLI)
- Dry-run source decision tool (see §7).

---

## 4. Files to modify

| File | Why | Preserve behavior |
| --- | --- | --- |
| `scripts/plan_choreo_task.py` | When the retriever returns missing skills, call `RuleBasedSourceSelector.select` and print/record the decision (dry-run only by default). | Only triggered when there are missing skills; fully-resolved tasks behave exactly as today. No generation runs unless `--generate` is passed. |
| `middle_architecture/motion_resolver.py` | Optionally enrich `MotionResolveRecord` with the selected `MotionSource` for reporting. | Add an optional field with a default; existing callers unaffected. |
| `.gitignore` | Ignore `generated_motions/`. | Additive. |
| `configs/sources/` | Add a `manual_retarget_template.yaml` describing the manual path. | New optional descriptor. |

No tracker/orchestrator changes.

---

## 5. Core data structures

Selector input (matches the prompt example):

```json
{
  "intent": "dance",
  "task_context": {
    "previous_skill": "stand_ready",
    "next_skill": "stand_ready",
    "requires_locomotion": false,
    "requires_contact_change": true
  },
  "constraints": {"robot": "Unitree G1", "runtime": "CHOREO", "must_return_to_stand": true},
  "library_matches": []
}
```

Selector output:

```json
{
  "source_type": "diffusion_full_body",
  "confidence": 0.62,
  "risk_level": "high",
  "reason": "expressive full-body motion with no exact library match",
  "required_pipeline": ["text_to_human_motion", "full_body_retarget", "validation_gate"],
  "fallback_source": "manual_retarget"
}
```

Generation record (`generation_record.json`, requirement 6/9):

```json
{
  "skill_id": "generated_dance_001",
  "source_type": "diffusion_full_body",
  "prompt": "a person dances in place",
  "model_name": "mdm",
  "retarget_method": "full_body_v1_dryrun",
  "candidate_path": "generated_motions/pending/generated_dance_001",
  "validation_result": null,
  "dry_run": true,
  "created_at": "2026-06-16T00:00:00Z"
}
```

Candidate SkillMotion on disk reuses the existing schema written by
`save_skillmotion` (metadata.yaml, qpos.npy, qvel.npy, features.npz,
tracker_audit.json) with `source.type` mapped from `MotionSource`:
`diffusion_* -> diffusion_generated`, `qpos_clip -> qpos_clip`,
`manual_retarget -> manual_clip`.

---

## 6. Call flow (six distinguished levels)

```text
planner skill intent (LLMSkillStep)
  -> SkillRetriever.resolve -> status="missing"          [File 1]
  -> MissingSkillRequest.from_retrieval_record
  -> (1) RuleBasedSourceSelector.select -> SourceDecision   # DRY-RUN source decision
  -> (2) CandidateGenerator.generate(decision)              # candidate generation interface
  -> (3) candidate SkillMotion written to                   # candidate export
         generated_motions/pending/<skill_id>/
  -> (4) ValidationGate.admit(candidate)                    # File 4 admission
  -> (5) approved -> write to skillmotion_library/generated/ # File 4 library write
  -> (6) planner config update (final_*_skills.yaml)        # File 4 registry/config update
  -> continue original task execution
```

Levels (1)–(3) are owned here; (4)–(6) are owned by File 4. The boundary is the
candidate directory in `generated_motions/pending/`.

---

## 7. CLI design

```bash
# Dry-run source decision only (no generation):
python scripts/select_motion_source.py \
  --intent dance --previous-skill stand_ready --next-skill stand_ready \
  --requires-contact-change --must-return-to-stand --dry-run

# Generate a candidate into quarantine (no library write, no planner change):
python scripts/select_motion_source.py --intent wave_right_hand --generate --candidate-only
```

Prints: the `MissingSkillRequest`, the `SourceDecision`, and (with `--generate`)
the `CandidateResult` + candidate path. Never writes into `skillmotion_library/`
or touches planner configs (that is the Validation Gate's job).

---

## 8. Test plan

New `scripts/validation/` tests:
- `validate_source_selector.py` — table of intents -> expected `MotionSource`:
  `wave_right_hand`->`diffusion_upper_body`; a known qpos clip->`qpos_clip`;
  `dance`->`diffusion_full_body`; `backflip`->`unsupported`; a library-present
  skill->`existing_library`. Asserts `future_rl` is never auto-selected.
- `validate_missing_skill_request.py` — `from_retrieval_record` builds a valid
  request from a File 1 missing record.
- `validate_candidate_store.py` — `new_candidate_dir` + `write_generation_record`
  round-trip; rejects writing under `skillmotion_library/`.
- `validate_candidate_generator_dryrun.py` — `diffusion_upper_body` dry-run on the
  existing `diffusion_mdm_wave_real.yaml` source returns `dry_run`/`generated`
  into a temp root and never into the live library; `future_rl` returns
  `blocked`.

Reuse: `validate_diffusion_adapter_smoke.py`,
`validate_diffusion_retarget_upper_body.py` (existing) for the diffusion backend.

---

## 9. Acceptance criteria

1. Existing/known skills produce `existing_library`/`qpos_clip` decisions; a
   missing expressive skill produces `diffusion_full_body` with a `manual_retarget`
   fallback (matches the example output).
2. Missing skills return structured `MissingSkillRequest` and trigger source
   selection instead of failing silently (requirement from Milestone 2).
3. `future_rl` exists only as an enum + interface stub and is never auto-selected.
4. Candidate generation writes only into `generated_motions/pending/` with a
   `generation_record.json`; the live library and planner configs are untouched
   until File 4 approves.
5. Dry-run mode produces a decision and (optionally) a candidate plan without
   running any heavy generator.
6. `validate_choreo_suite.py` and `plan_choreo_task.py --task walk_and_wave` still
   pass unchanged.

---

## 10. Codex implementation tasks

1. Create `middle_architecture/motion_generation/` package with
   `missing_skill.py`, `source_selector.py` (`MotionSource` enum,
   `RuleBasedSourceSelector`, `LearnedSourceSelector` stub),
   `candidate_store.py`, `candidate_generator.py`.
2. Reuse `SkillMotionResolver`'s source index logic for the selector's config
   scan (factor a shared helper or import it).
3. Wire `diffusion_upper_body` to `DiffusionMotionAdapter`, `qpos_clip` to
   `scripts/convert_qpos_clips_to_skillmotion.py`, both writing to a temp
   candidate root.
4. Implement `scripts/select_motion_source.py` (dry-run + `--generate --candidate-only`).
5. Add the four validation scripts; add `generated_motions/` to `.gitignore`.
6. Map `MotionSource` -> SkillMotion `source.type` and ensure every candidate is
   feature-populated (`populate_skillmotion_features`) before `save_skillmotion`.
7. Keep `diffusion_full_body` calling File 3's pipeline interface (dry-run) and
   return `blocked` when the backend is absent.

**Codex handoff:** Implement Milestone 2 (selector + candidate generation
interface) after File 1. Implement interfaces, schemas, dry-run behavior, and
tests first; do not enable real full-body generation here (that is File 3 MVP).
Keep RL as `future_rl` enum + stub only. Every candidate must pass File 4's
Validation Gate before it can reach the planner skill list — never write a
candidate straight into `skillmotion_library/` or `final_planner_skills.yaml`.
Preserve default project behavior (no generation unless explicitly requested).
After implementation, output: changed files, test results, known limitations
(rule-based heuristics only, full-body backend stubbed), and recommended next
steps (learned selector; richer contact/risk features).
