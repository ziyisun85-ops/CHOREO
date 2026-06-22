# CHOREO Callable Skill Validation Report

Last updated: 2026-06-15
Branch: `20260613`

## Objective

Make the active callable skill library fully usable: every skill exposed to the
planner/runtime must be directly callable and validated by **real GMT/MuJoCo
tracking**. Skills that cannot be executed are removed from the active callable
set; their unusable promotion is archived (with traceability). No raw data is
deleted; `main` is untouched; nothing was committed or pushed.

## Headline Numbers

| Metric | Count |
| --- | --- |
| Candidate active callable skills | **65** |
| Passed real GMT/MuJoCo validation | **51** |
| Failed (removed from active use) | **14** |
| Removed from planner-facing config | **14** |
| Permanently deleted assets | **0** |
| Archived (traceability record) | **14** |
| Final validated **callable** skills | **51** |
| Final validated **planner** skills | **44** (5 core + 39 semantic) |

All 14 failures are semantic snippets; **all 12 core/runtime/demo skills passed**.
Every `walk_and_wave` primitive passed, so existing behavior is unchanged.

## Task 1 — Active Callable Skill Set

The active callable set was enumerated (de-duplicated by
`(library_root, library_entry)`) from every place a skill is exposed:

- `configs/skills.yaml`, `configs/skills_rl_demo.yaml`,
  `configs/skills_diffusion_demo.yaml`, `configs/skills_diffusion_mdm_real.yaml`
  → 12 unique core/runtime/demo skills.
- `task_plan/rule_based_task_planner.py` `SKILL_SPECS` (planner primitives;
  `stand_ready` aliases `stable_stand_bridge`) → already within the core 12.
- `configs/semantic_planner_skills.yaml` → 53 curated semantic planner skills.

Total: **65** candidates (12 core + 53 semantic). Written to:

- `outputs/skill_validation/active_skill_candidates.csv`
- `outputs/skill_validation/active_skill_candidates.json`

## Task 2 — Validation Method

Driver: `scripts/validate_callable_skills.py`. Each skill is validated in an
**isolated subprocess with a wall-clock timeout** (so one bad skill cannot block
the run). Per skill:

1. metadata/schema load via `load_skillmotion` (Task: metadata/schema/features).
2. qpos/qvel/feature finiteness — reject any NaN/inf.
3. runtime-sequence build: slice + `absolute_root` yaw-only reanchor, exactly as
   the orchestrator prepares a skill segment.
4. real GMT/MuJoCo tracking from a `stand_ready` stabilization reset (the same
   pretrained G1 policy + MuJoCo model used by the runtime).
5. pass criteria: tracking `success == True` **and** not fallen **and** no crash
   **and** finite arrays. Diagnostics (first-second stability, success margin,
   MAJE, root-height error, roll/pitch) are recorded per skill.

Result tables:

- `outputs/skill_validation/validated_callable_skills.csv` / `.json`
- `outputs/skill_validation/failed_skills.csv`
- `outputs/skill_validation/skill_validation_summary.json`
- `outputs/skill_validation/all_skill_results.json`
- per-skill logs under `outputs/skill_validation/runtime_logs/`

### Results by group

| Group | Total | Passed | Failed |
| --- | --- | --- | --- |
| core (runtime/demo/planner primitives) | 12 | 12 | 0 |
| semantic (curated promotions) | 53 | 39 | 14 |

### Semantic results by label (passed / total)

| Label | Passed/Total | Notes |
| --- | --- | --- |
| dance | 8/8 | all callable |
| fight | 5/5 | all callable |
| jump | 6/6 | all callable |
| run | 7/7 | all callable |
| stand | 7/8 | `sem_stand_04` fell |
| walk | 5/8 | `sem_walk_02/05/06` fell |
| fall | 1/5 | only `sem_fall_05` trackable from stand |
| get_up | 0/6 | none trackable from a standing reset |

`planner-ready` tier: 18 of 22 passed (the 4 failures are `sem_walk_02/05/06`
and `sem_stand_04`). This is the key finding: heuristic "planner-ready" labels
are **not** a substitute for real tracking — 18% of them were not executable.

## Task 3 — Removal of Unusable Skills

All 14 failures came in via `configs/semantic_planner_skills.yaml`. Exact
failure reasons (all fell during tracking; none were NaN/inf or load failures):

| Skill | Library entry | Tier | Reason |
| --- | --- | --- | --- |
| sem_walk_02 | lafan1_g1_sem_2312_walk3_subject4_006034_006093 | planner-ready | fell |
| sem_walk_05 | lafan1_g1_sem_2314_walk3_subject4_006221_006368 | planner-ready | fell |
| sem_walk_06 | lafan1_g1_sem_2099_walk3_subject1_005929_006055 | planner-ready | fell |
| sem_stand_04 | lafan1_g1_sem_2313_walk3_subject4_006093_006221 | planner-ready | fell |
| sem_fall_01 | lafan1_g1_sem_0659_fallandgetup3_subject1_001020_001176 | runtime-review-needed | fell |
| sem_fall_02 | lafan1_g1_sem_0662_fallandgetup3_subject1_001435_001583 | runtime-review-needed | fell |
| sem_fall_03 | lafan1_g1_sem_0576_fallandgetup2_subject2_001641_001766 | runtime-review-needed | fell |
| sem_fall_04 | lafan1_g1_sem_0614_fallandgetup2_subject3_001030_001169 | runtime-review-needed | fell |
| sem_get_up_01 | lafan1_g1_sem_0615_fallandgetup2_subject3_001169_001303 | retrieval-only | fell |
| sem_get_up_02 | lafan1_g1_sem_0638_fallandgetup2_subject3_003681_003762 | retrieval-only | fell |
| sem_get_up_03 | lafan1_g1_sem_0515_fallandgetup1_subject4_004827_004979 | retrieval-only | fell |
| sem_get_up_04 | lafan1_g1_sem_0495_fallandgetup1_subject4_002672_002775 | retrieval-only | fell |
| sem_get_up_05 | lafan1_g1_sem_0539_fallandgetup1_subject5_002514_002622 | retrieval-only | fell |
| sem_get_up_06 | lafan1_g1_sem_0575_fallandgetup2_subject2_001494_001641 | retrieval-only | fell |

The `fall`/`get_up` failures are expected: those motions begin or end off-feet
and cannot be tracked from a standing reset by the stand-oriented GMT policy.

Actions taken:

- Removed all 14 from the planner-facing set (they are absent from both new
  validated configs).
- `configs/semantic_planner_skills.yaml` repurposed as a **historical record**
  (no longer a planner input). Each of its 53 entries now carries a real
  `runtime_validation` block; failed entries are marked
  `validated_callable: false` and point to the authoritative validated config.
- Archived a traceability record to
  `archive/unusable_skillmotions_after_validation/`
  (`ARCHIVE_MANIFEST.txt`, `failed_skills.csv`, and per-skill JSON records).

**No assets deleted or moved.** The 14 failed entries are lightweight references
into the 2446-entry semantic retrieval library. Their underlying segments load
cleanly with finite data and remain valid LAFAN1-derived retrieval/data assets;
they were intentionally **not** moved out of `skillmotion_library_semantic/`
(doing so would corrupt the documented semantic index and violate the
data-preservation constraint). Only their promotion to the directly-callable /
planner-facing set is revoked. No file matched the "clearly generated + invalid"
bar for permanent deletion, so nothing was deleted.

## Task 4 — Clean Callable Skill Configs

- `configs/validated_callable_skills.yaml` — **51** skills, all
  `validated_callable: true` / `tracker_validated: true`, each with
  library root/entry, fps, validation frame count and tracking diagnostics.
- `configs/validated_planner_skills.yaml` — authoritative planner-facing set:
  **5 core planner primitives** (`walk_forward`, `rl_stabilize_stand`,
  `diffusion_mdm_wave_right_hand`, `stable_stand_bridge`, `stand_ready`) plus
  **39 validated semantic skills** (with tier/label/scores for retrieval).

Planner preference: `configs/semantic_planner_skills.yaml` now declares
`authoritative_validated_planner_config: configs/validated_planner_skills.yaml`
and is marked "not a planner input". The rule-based `walk_and_wave` planner uses
only the core primitives (all validated) and was **not** modified, so existing
behavior is preserved.

Generator: `scripts/build_validated_skill_configs.py` (deterministic, re-runnable
from `outputs/skill_validation/`).

## Task 5 — Final Validation

All six CHOREO validations plus the new callable-config validation pass:

```
validate_skillmotion_schema.py          PASS
validate_skillmotion_features.py        PASS
validate_choreo_suite.py                PASS
validate_task_planner_mvp.py            PASS
plan_choreo_task.py --task walk_and_wave  PASS
generate_choreo_report.py               PASS  (segments=16, transitions=7, warnings=1)
validate_callable_skill_configs.py      PASS  (new; 51 callable, 5+39 planner, no leak)
```

The new `scripts/validation/validate_callable_skill_configs.py` confirms every
listed skill loads with finite arrays, no failed skill leaked into either
config, and the `walk_and_wave` primitives are present and validated.

## What Is Directly Usable

- **51 directly-callable skills** (`configs/validated_callable_skills.yaml`):
  all 12 core/runtime/demo skills + 39 semantic snippets, each proven to track
  in real GMT/MuJoCo without falling or crashing.
- **44 planner-facing skills** (`configs/validated_planner_skills.yaml`):
  5 core planner primitives + 39 validated semantic skills.
- `walk_and_wave` and all other runtime demos remain fully usable and unchanged.

Not callable (excluded, recorded): 14 semantic snippets (3 walk, 1 stand,
4 fall, 6 get_up) that fell during real tracking.

## How To Restore Archived Skills

The failed segments still exist in `skillmotion_library_semantic/`. If a
recovery-capable tracker later validates one, re-promote it by re-running:

```bash
python scripts/validate_callable_skills.py --only <alias>
python scripts/build_validated_skill_configs.py
```

This re-validates the skill and, if it passes, re-adds it to both validated
configs and flips its `runtime_validation` flag in
`configs/semantic_planner_skills.yaml`. Full per-skill evidence is under
`outputs/skill_validation/` and `archive/unusable_skillmotions_after_validation/`.

## Honesty / Constraints

- "Validated" here means **real GMT/MuJoCo single-skill tracking from a
  stand-ready reset**, not a heuristic score. No skill is claimed usable unless
  it passed that test.
- Heuristic semantic labels are coarse; the validation explicitly exposed cases
  where a "planner-ready" label was not executable.
- LAFAN1 source data is CC BY-NC-ND 4.0; review before redistribution.
- No raw data deleted, no `main` change, no commit, no push.
