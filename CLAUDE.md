# CLAUDE.md — HumaSkill / CHOREO working agreement

Instructions for Claude when working in this repo. These encode the owner's
stable workflow. Follow them unless the user explicitly overrides in-session.

## 1. Branch & git discipline
- Active work happens on the dated working branch (e.g. `20260613`). **Never
  modify `main`.**
- **Never commit or push** unless the user explicitly asks. Leaving changes
  uncommitted in the working tree is the default expected state.
- Do not skip hooks, force-push, or amend without an explicit request.

## 2. Never destroy source / raw data
- **Do not delete raw data**: LAFAN1 CSVs in `external/`, real MDM/diffusion
  assets, source code, validation scripts, reports, manifests, and the
  `archive/.../before_*` snapshots are off-limits for deletion.
- Generated/invalid assets may be **archived, not deleted** — move into
  `archive/<descriptive_name>/` with an `ARCHIVE_MANIFEST.txt`. All cleanup must
  be reversible.
- Regenerable artifacts only (e.g. `__pycache__/`) may be deleted.

## 3. Validation-gated, no fabrication
- A skill/motion is "usable" **only** after it passes **real GMT/MuJoCo
  tracking** (not heuristic scores). Pass = success AND not fell AND finite
  arrays.
- Planner-facing skills must also pass `stable_stand_bridge -> skill ->
  stable_stand_bridge`.
- **Never fabricate qpos/motion.** If a generator can't produce a real motion,
  return a structured `blocked`/`failed` status — don't invent data.
- Never expose a failed/unvalidated skill to the planner; never leave planner
  configs pointing to unusable skills.

## 4. Single source of truth for skills
- `skillmotion_library/` is the **single active usable library**. Semantic
  retrieval data lives in `skillmotion_library_semantic/`.
- Authoritative configs: `configs/final_callable_skills.yaml` (callable) and
  `configs/final_planner_skills.yaml` (planner-facing). Older `validated_*` /
  `semantic_planner_skills.yaml` are **superseded**.
- Keep **curated vs generated separate**: auto-generated skills go to
  `skillmotion_library/generated/` + `configs/generated_*_skills.yaml`, never
  clobbering the curated `final_*` files.
- Candidate motions stay quarantined in `generated_motions/pending|rejected/`
  until a Validation Gate approves them.

## 5. Additive, default-stable changes
- New capabilities are **additive**: new isolated modules, new CLI commands, or
  **default-off feature flags**. Don't rewrite working modules in place — extend
  them.
- The default project behavior must stay stable.
- **Primary must-stay-green gate** (offline, reproducible, no network — runs the
  full SkillMotion suite ending in a real MuJoCo harness run):
  - `python scripts/validation/validate_choreo_suite.py`
- **Other offline checks** (fast, MuJoCo-free structural validation):
  - `python scripts/validation/validate_callable_skill_configs.py`
  - `python scripts/validation/validate_project_cleanup_scope.py`
- **Live integration commands** (need an external LLM API key and/or do real
  MuJoCo — NOT part of the offline gate):
  - Language planning: `python scripts/plan_choreo_task.py --text "<task text>" --llm-live --dry-run`
    (`--llm-live` is required; there is no `--task` flag and no mock planner.
    Add `--execute` to run the resolved sequence through the harness.)
  - Runtime execution: `python scripts/run_harness_sequence.py`
- Validate planner output against schema before runtime; validate every generated
  SkillMotion through the Validation Gate before planner registration.
- RL is out of scope this round: keep only a `future_rl` enum + interface stub.

## 6. Plan before building; ground in real code
- Before proposing file paths/classes/functions, **read the real repository** so
  every reference exists. No invented APIs.
- Planning vs implementation are separate roles: Claude writes detailed,
  file-level plans; **Codex implements** from them. Plans live in
  `docs/short_prompt/` and end with a concrete Codex task list.
- For high-risk features, split into: dry-run interface → MVP → full
  implementation.

## 7. Documentation & memory hygiene
- Keep these current when state changes:
  - `PROJECT_STRUCTURE.md` (the repo map),
  - `docs/reports/CHOREO_*.md` (validation/merge/library reports),
  - `docs/context/Claude_Context_Summary.md` and `Codex_Context_Summary.md`.
- Reports → `docs/reports/`; contracts → `docs/contracts/`; summaries →
  `docs/summaries/`; context → `docs/context/`. Core specs stay at root
  (`README.md`, `Documentation.md`, `Plan.md`, `Implement.md`, `Prompt.md`,
  `PROJECT_STRUCTURE.md`).
- Update the file-based memory (`memory/MEMORY.md` index + one fact per file) when
  a non-obvious, durable fact changes. Don't duplicate what the repo already
  records.
- Preserve license notes (LAFAN1 = CC BY-NC-ND 4.0) and source traceability in
  metadata/manifests.

## 8. Environment
- Windows 11, PowerShell (`$null`, `$env:VAR`, backtick continuation). Bash is
  available for POSIX scripts.
- pip cannot reach PyPI here (TLS blocked) — use offline wheels / conda when
  packages are needed.
- Real MuJoCo + GMT execution works locally; per-skill validation runs in
  isolated subprocesses with a wall-clock timeout (Windows-safe).

## 9. Reporting style
- Report outcomes faithfully: if a validation failed, say so with the output; if
  a step was skipped, say that. State "done and verified" plainly only when it
  actually passed.
- When work spans multiple explicit tasks, track and confirm each one; don't
  silently drop constraints from the request.
