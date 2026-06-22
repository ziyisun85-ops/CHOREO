# 01_LLM_PLANNER_AND_SKILL_RETRIEVER_PLAN.md

Engineering plan for the top-level LLM Task Planner and Skill Retriever on branch
`20260613`. Every path, class, and function below is grounded in the current
repository. This is a planning document for Codex; it does not change runtime
behavior by itself.

---

## 1. Target capability

Turn a free-form natural-language task ("Walk over there, wave, then crouch down.")
into a **schema-validated structured skill sequence**, then resolve each skill
against the SkillMotion library, reporting any missing skills as structured
results instead of crashing. The existing deterministic `walk_and_wave` /
`wave_right_hand` / `walk_then_stand` rule planner must keep working unchanged.

Two planners coexist behind one interface:
- `rule_based` — the current `RuleBasedTaskPlanner` (kept as-is, default).
- `mock_llm` — new, template/heuristic planner producing the richer skill-object
  schema with `intent`, `canonical_skill`, `params`, `constraints`, `fallback`.
- `real_llm` — future, wraps an actual Claude API call behind the same interface.

---

## 2. Reusable parts in the current codebase

Current rule-based planner (real locations):

- `task_plan/rule_based_task_planner.py`
  - `class RuleBasedTaskPlanner` with `kind="rule_based"`, `name=...`, `.plan(task) -> StructuredTaskPlan`.
  - `TASK_RULES`, `TASK_ALIASES`, `SKILL_SPECS: Dict[str, PlannedSkillSpec]`.
  - `normalize_task(task)` (lowercase, strip, collapse whitespace, `_`/`-` -> space).
  - `@dataclass PlannedSkillSpec` (skill, library_entry, source_type, role, fps,
    description, matching_mode, default_start_frame, default_end_frame) with
    `.to_registry_yaml()`.
  - `@dataclass PlannedSkillStep` (skill, intent, duration).
  - `@dataclass StructuredTaskPlan` (task_id, original_task, normalized_task,
    sequence, skill_specs, sources_required, limitations).
  - `write_task_plan_bundle(plan, output_dir, repo_root, python_executable, base_config) -> TaskPlanBundle`
    — already serializes `structured_plan.yaml`, `sequence.yaml`, `skills.yaml`,
    `transitions.yaml`, `harness.yaml` and a runnable `run_harness_sequence.py`
    command. **Reuse verbatim** as the bridge from planner output to runtime.
- `task_plan/skill_plan.py` — `parse_task_sequence(yaml) -> SkillPlan` /
  `SkillPlanItem(skill, duration)`. The runtime contract for an executable
  sequence. The LLM planner must ultimately emit something that lowers to this.
- `task_plan/skill_registry.py` — `SkillRegistry.from_yaml`, `SkillSpec`
  (`library_entry`, `default_start_frame`, `default_end_frame`, `fps`,
  `matching_mode`), `.has`, `.get`, `.validate(skill_plan)`. **This is the exact
  matcher already in the repo.**
- `middle_architecture/motion_resolver.py` — `SkillMotionResolver.resolve_skill`,
  `.ensure_available`, `.required_skill_names`, `MotionResolveRecord`,
  `MissingSkillMotionError`. **This is the existing "skill present / missing"
  retrieval boundary** and already produces a structured missing record with a
  `generator_hint`. The Skill Retriever wraps and extends this rather than
  replacing it.

Current entry point / integration:
- `scripts/plan_choreo_task.py` — CLI: `--task`, `--output-root`, `--execute`.
  Calls `RuleBasedTaskPlanner().plan`, `write_task_plan_bundle`,
  `_validate_required_skillmotions(bundle)` (which builds a `SkillRegistry` +
  `TransitionRegistry` + `SkillMotionResolver` and calls `ensure_available`).
- `scripts/run_harness_sequence.py` — runtime entry consuming
  `sequence.yaml` + `skills.yaml` + `transitions.yaml` + `harness.yaml`.

Reusable validation:
- `scripts/validation/validate_task_planner_mvp.py` (rule-based planner test).
- `middle_architecture/skill_motion.py::load_skillmotion` (schema source of truth).

---

## 3. New modules to add

All new code is **additive** and isolated under a new `task_plan/llm_planner/`
package so the rule planner is untouched.

### 3.1 `task_plan/llm_planner/planner_interface.py`
- `class TaskPlanner(Protocol)` (or ABC): method
  `plan_structured(self, task_text: str) -> LLMTaskPlan`.
- `@dataclass LLMSkillStep`: `intent: str`, `canonical_skill: str`,
  `params: Dict[str, Any]`, `constraints: Dict[str, str]`,
  `fallback: Dict[str, str]`.
- `@dataclass LLMTaskPlan`: `task_text`, `planner_type`, `skills: List[LLMSkillStep]`,
  `warnings: List[str]`.
- `class PlannerError(ValueError)` — mirrors existing `TaskPlannerError`.
- Function `register_planner(name, factory)` + `get_planner(name) -> TaskPlanner`
  with a registry dict `{"rule_based", "mock_llm", "real_llm"}`.
- Exception behavior: empty/blank `task_text` -> `PlannerError`; never raise on a
  recognized-but-unmappable intent — emit the step with `canonical_skill=""` and a
  warning so the retriever/source-selector handle it downstream.

### 3.2 `task_plan/llm_planner/mock_llm_planner.py`
- `class MockLLMPlanner(TaskPlanner)`, `planner_type="mock_llm"`.
- Splits task text on connective tokens (`then`, `,`, `and`, `after that`) using a
  small intent lexicon -> `INTENT_LEXICON: Dict[str, str]` mapping phrases to
  canonical skills (seeded from `RuleBasedTaskPlanner.TASK_ALIASES` +
  `SKILL_SPECS` keys + semantic labels read from
  `configs/final_planner_skills.yaml`).
- Outputs `LLMTaskPlan`. Inputs: `task_text`. Output: `LLMTaskPlan`.
- Exception: unknown phrase -> step with `canonical_skill=""`,
  `fallback.on_missing="invoke_motion_source_selector"`, and a warning. Never
  crashes on unknown language (this is the key difference from the rule planner).

### 3.3 `task_plan/llm_planner/real_llm_planner.py` (interface + dry-run only)
- `class RealLLMPlanner(TaskPlanner)`, `planner_type="real_llm"`.
- `__init__(model="claude-opus-4-8", api_key_env="ANTHROPIC_API_KEY", dry_run=True)`.
- `plan_structured`: in `dry_run` returns the rendered prompt + a deterministic
  stub plan and a warning `real_llm_dry_run_no_api_call`. When `dry_run=False` and
  the SDK/key are present, calls the API and parses JSON into `LLMTaskPlan`.
- Exception: missing key/SDK -> `PlannerError("real_llm_unavailable: ...")`. It
  never silently degrades to the mock — the caller chooses the fallback.
- Prompt template stored at `task_plan/llm_planner/prompts/skill_sequence_v1.txt`.

### 3.4 `task_plan/llm_planner/plan_schema.py`
- `PLAN_SCHEMA_VERSION = 1`.
- `validate_llm_plan(plan_dict: dict) -> List[str]` returns a list of error
  strings (empty == valid). Checks: top-level keys (`task_text`, `planner_type`,
  `skills`); each skill has `intent`, `canonical_skill`, `params` (dict),
  `constraints` (dict), `fallback` (dict); `fallback.on_missing` ∈
  {`invoke_motion_source_selector`, `fail`}; `fallback.on_failure` ∈
  {`recover_to_stand`, `abort`}.
- `class PlanSchemaError(ValueError)`.
- `assert_valid(plan_dict)` raises `PlanSchemaError` joining all errors.
- Reuses the existing enum style from `skill_motion._validate_enum`.

### 3.5 `task_plan/llm_planner/skill_retriever.py`
- `class SkillRetriever`:
  - `__init__(self, planner_skills_config="configs/final_planner_skills.yaml",
    library_root="skillmotion_library", aliases=None)`.
  - Loads the authoritative planner skills (core + semantic) from
    `final_planner_skills.yaml` into an in-memory index keyed by canonical name
    and by alias (`stand_ready -> stable_stand_bridge` already present there).
  - `resolve(self, step: LLMSkillStep) -> SkillRetrievalRecord` — staged match:
    1. **exact**: `canonical_skill` is a key in the planner index.
    2. **alias**: lookup in `ALIASES` (seeded from
       `RuleBasedTaskPlanner.TASK_ALIASES` and config alias fields).
    3. **semantic tag**: match `intent`/`canonical_skill` against
       `semantic_label` fields (substring/token-overlap MVP; a pluggable
       `scorer` hook for future embeddings).
    For a hit it confirms the asset really loads via
    `SkillMotionResolver.resolve_skill` (so retrieval never claims a skill that
    fails `load_skillmotion`).
  - `@dataclass SkillRetrievalRecord`: `intent`, `canonical_skill`,
    `matched_skill: Optional[str]`, `library_entry: Optional[str]`,
    `match_stage: str` (`exact|alias|semantic|missing`), `status`
    (`available|missing`), `score: float`, `message: str`.
- Exception behavior: never raises for a miss; returns `status="missing"` with the
  structured missing payload (consumed by File 2's Motion Source Selector).

---

## 4. Files to modify

| File | Why | How to preserve current behavior |
| --- | --- | --- |
| `scripts/plan_choreo_task.py` | Add `--text`, `--planner {rule_based,mock_llm,real_llm}`, `--dry-run` while keeping `--task`. | Default `--planner rule_based` and the `--task` path call exactly today's code. New flags only activate the new package. Keep `_validate_required_skillmotions` for the executable path. |
| `task_plan/rule_based_task_planner.py` | Optionally register `RuleBasedTaskPlanner` into the new planner registry; add a thin `plan_structured` adapter that lifts `StructuredTaskPlan` into `LLMTaskPlan`. | Pure addition — `plan()` and all dataclasses stay byte-for-byte. The adapter is a new method/function, not a rewrite. |
| `configs/` (new file `configs/planner_aliases.yaml`) | Externalize intent->canonical aliases and semantic tags so planners share one table. | New optional file; loaders fall back to in-code defaults when absent. |
| `scripts/validation/` (new tests, see §8) | Add planner/retriever tests to the suite. | New files only; `validate_choreo_suite.py` COMMANDS list optionally extended. |

No changes to `harness_orchestrator.py`, `matcher.py`, `skill_motion.py`, or any
runtime tracker code in this file's scope.

---

## 5. Core data structures

```python
# task_plan/llm_planner/planner_interface.py
@dataclass
class LLMSkillStep:
    intent: str
    canonical_skill: str
    params: Dict[str, Any]
    constraints: Dict[str, str]   # start_state, end_state
    fallback: Dict[str, str]      # on_missing, on_failure

@dataclass
class LLMTaskPlan:
    task_text: str
    planner_type: str             # "rule_based" | "mock_llm" | "real_llm"
    skills: List[LLMSkillStep]
    warnings: List[str] = field(default_factory=list)
```

Planner output JSON (schema_version 1):

```json
{
  "task_text": "Walk over there, wave, then crouch down.",
  "planner_type": "mock_llm",
  "skills": [
    {
      "intent": "walk_forward",
      "canonical_skill": "walk_forward",
      "params": {"distance": "short"},
      "constraints": {"start_state": "stand_ready", "end_state": "stand_ready_or_moving"},
      "fallback": {"on_missing": "invoke_motion_source_selector", "on_failure": "recover_to_stand"}
    }
  ]
}
```

Skill sequence schema (the **executable** lowering, already consumed by
`parse_task_sequence`): `{"task_id": str, "sequence": [{"skill": str, "duration"?: float}]}`.
The retriever maps each `LLMSkillStep.matched_skill` to a `sequence[i].skill`.

`SkillRetrievalRecord` as in §3.5.

---

## 6. Call flow

```text
task_text
  -> get_planner(name).plan_structured(task_text)      # mock_llm / rule_based / real_llm
  -> LLMTaskPlan
  -> plan_schema.assert_valid(plan.to_dict())          # schema gate (blocks runtime on failure)
  -> for step in plan.skills: SkillRetriever.resolve(step)
        exact -> alias -> semantic_tag -> missing
  -> partition into {available, missing}
        available -> lower to sequence.yaml + skills.yaml (reuse write_task_plan_bundle shapes)
        missing   -> emit missing_skill records (handed to File 2 selector)
  -> SkillMotionResolver.ensure_available(...)          # final hard gate before runtime
  -> run_harness_sequence.py (only when fully resolved and --execute)
```

The schema gate (requirement 7) sits between planner output and any runtime use:
runtime is never entered unless `validate_llm_plan` returns no errors **and**
`SkillMotionResolver.ensure_available` passes.

---

## 7. CLI design

```bash
# New LLM/mock path (dry-run prints plan + schema + retrieval, runs nothing):
python scripts/plan_choreo_task.py \
  --text "Walk over there, wave, then crouch down." \
  --planner mock_llm --dry-run

# Existing rule path is unchanged:
python scripts/plan_choreo_task.py --task walk_and_wave
```

Dry-run prints, in order (requirement from the prompt):
1. Original task text.
2. Planner output (pretty JSON of `LLMTaskPlan`).
3. Schema validation result (`PASS` or the list of errors).
4. Skill retrieval result (per step: stage + matched skill + status).
5. Missing-skill result (structured records, if any).
6. Final executable or dry-run skill sequence (the lowered `sequence.yaml`
   preview, or "NOT EXECUTABLE: N missing skills" when some are missing).

Output artifacts written under `outputs/llm_plans/<task_slug>/`:
`llm_plan.json`, `schema_report.json`, `retrieval_report.json`,
`missing_skills.json`, and (when fully resolved) the reused bundle from
`write_task_plan_bundle`.

---

## 8. Test plan

New tests under `scripts/validation/`:
- `validate_llm_plan_schema.py` — feeds valid + 6 malformed plans to
  `validate_llm_plan`; asserts the malformed ones each produce the expected error
  string and the valid one returns `[]`.
- `validate_mock_llm_planner.py` — "Walk over there, wave, then crouch down."
  yields 3 steps with canonical skills `walk_forward`, a wave skill, a crouch
  skill; an unknown phrase yields a `canonical_skill=""` step + warning, not an
  exception.
- `validate_skill_retriever.py` — exact (`walk_forward`), alias
  (`stand_ready`->`stable_stand_bridge`), semantic (`"dance"` -> a `sem_*` label),
  and a genuine miss (`"backflip"`) returning `status="missing"`.
- `validate_planner_pipeline_dry_run.py` — end-to-end dry-run on the example text:
  asserts the 6 print sections exist and the rule path still runs via
  `validate_task_planner_mvp.py`.

Integration: extend `scripts/validation/validate_choreo_suite.py` COMMANDS with
the four checks above (guarded so they run even without an LLM key, using
`mock_llm`).

---

## 9. Acceptance criteria (V1)

1. `--text ... --planner mock_llm --dry-run` converts the example task into a
   structured skill sequence and prints all six sections.
2. Every planner output passes `validate_llm_plan` before any retrieval/runtime
   step; malformed plans are rejected with explicit errors.
3. `SkillRetriever` resolves exact + alias + at least one semantic match and
   returns a structured missing record for an unknown skill (never crashes).
4. `python scripts/plan_choreo_task.py --task walk_and_wave` and
   `validate_task_planner_mvp.py` behave exactly as today (rule planner intact).
5. `validate_choreo_suite.py` still passes with the new checks added.
6. No runtime/orchestrator/tracker file changed; default `--planner` is
   `rule_based`.

---

## 10. Codex implementation tasks

1. Create `task_plan/llm_planner/` package: `planner_interface.py` (registry +
   dataclasses + `PlannerError`), `plan_schema.py` (`validate_llm_plan`,
   `assert_valid`, `PlanSchemaError`).
2. Implement `mock_llm_planner.py` with `INTENT_LEXICON` seeded from
   `TASK_ALIASES`, `SKILL_SPECS`, and `configs/final_planner_skills.yaml`
   `semantic_label`s.
3. Implement `skill_retriever.py` staged matcher (exact -> alias -> semantic),
   confirming hits through `SkillMotionResolver.resolve_skill`.
4. Add a `plan_structured` adapter on `RuleBasedTaskPlanner` and register all
   three planners; do not modify `plan()`.
5. Extend `scripts/plan_choreo_task.py` with `--text/--planner/--dry-run`, keeping
   `--task` default behavior; print the six dry-run sections; write
   `outputs/llm_plans/...`.
6. Add `real_llm_planner.py` as **interface + dry-run** only (prompt template,
   `claude-opus-4-8` default, `PlannerError` when unavailable). No live API call
   in V1.
7. Add the four validation scripts and wire them into `validate_choreo_suite.py`.
8. Run and report: `validate_llm_plan_schema.py`, `validate_mock_llm_planner.py`,
   `validate_skill_retriever.py`, `validate_planner_pipeline_dry_run.py`,
   `validate_task_planner_mvp.py`, `plan_choreo_task.py --task walk_and_wave`.

**Codex handoff:** Implement Milestones 1–3 first (this file covers M1 planner +
the retriever half of M2). For `real_llm`, implement interface + schema +
dry-run + tests only. Keep RL out (no RL here). Validate every planner output
with `validate_llm_plan` before runtime, and resolve every skill through the
SkillMotion library before execution. Preserve the default rule-based path. Add
all new code as the isolated `task_plan/llm_planner/` package plus new CLI flags.
After implementation, output: changed files, test results, known limitations
(mock parsing coverage, no embeddings yet), and recommended next steps (wire the
`real_llm` backend; add embedding-based semantic match).
