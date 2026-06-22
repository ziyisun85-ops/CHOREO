# CHOREO Final SkillMotion Library Report

Last updated: 2026-06-15
Branch: `20260613`

## Outcome

`skillmotion_library/` is now the **single active usable SkillMotion library**.
It contains only validated active skills; every planner/runtime-facing config
points exclusively inside it. No `skillmotion_library_usable/` was created. No
raw data was deleted; `main` untouched; nothing committed or pushed.

## Final Library Composition (51 entries)

| Source | Count | Notes |
| --- | --- | --- |
| Core / runtime / demo skills | 12 | already in `skillmotion_library/`, kept |
| Promoted semantic skills (moved in) | 39 | moved from `skillmotion_library_semantic/` |
| **Total active** | **51** | all passed single-skill GMT/MuJoCo execution |

All 51 entries keep `metadata.yaml`, `qpos.npy`, `qvel.npy`, `features.npz`
(and `tracker_audit.json`); source traceability (original LAFAN1 CSV + frame
range) is preserved in each `metadata.yaml` and in the manifests.

## Merge (Task 1–2)

Plan + execution: `scripts/merge_skill_library.py`
(`outputs/skill_library_merge/merge_plan.{csv,json}`).

| Action | Count |
| --- | --- |
| keep_in_main (core, already active) | 12 |
| move_semantic_to_main (validated semantic) | 39 |
| archive_material_from_main (full LAFAN1 clips) | 40 |

The **40 full LAFAN1 clips** were material/retrieval only (not referenced by any
planner/runtime config) and were moved to
`archive/non_callable_skillmotions_removed_from_main_library/`
(reversible; manifest included). They are valid converted derivatives — the raw
LAFAN1 CSV remains untouched in `external/` (CC BY-NC-ND 4.0).

`skillmotion_library_semantic/` retains the **2407** non-promoted heuristic
segments as a retrieval/data library.

## Post-merge re-validation (Task 4)

Each of the 51 active skills was re-validated with real GMT/MuJoCo execution in
the merged layout, including `stand -> skill -> stand`. See
`docs/reports/CHOREO_Stand_Transition_Validation_Report.md`.

- single-skill execution: **51/51 pass**
- stand→skill→stand: **50/51 pass** (only `sem_fall_05` fails stand-exit and is
  demoted to callable-only — a fall motion cannot bridge back to a stand)
- single-skill failures after the move: **0** → nothing archived in this step

## Final configs (Task 3)

Built by `scripts/build_final_skill_configs.py`; all point to
`library_root: skillmotion_library`:

- `configs/final_callable_skills.yaml` — **51** directly-callable skills
  (pass single-skill execution).
- `configs/final_planner_skills.yaml` — **50** planner-facing skills
  (12 core + 38 semantic, plus the `stand_ready` alias). Only skills that pass
  `stand -> skill -> stand` are here. This is the authoritative planner source;
  the rule-based `walk_and_wave` planner uses only the core primitives and is
  unchanged.

Manifest of every entry now in the library (with source traceability +
validation status):
`outputs/skill_library_merge/final_skillmotion_manifest.{csv,json}`.

The previous-task configs (`configs/validated_callable_skills.yaml`,
`configs/validated_planner_skills.yaml`, `configs/semantic_planner_skills.yaml`)
were repointed to `skillmotion_library` for the moved entries and marked
`superseded_by` the final configs.

## Validation (Task 5)

All required validations pass:

```
validate_skillmotion_schema.py          PASS
validate_skillmotion_features.py        PASS   (scans all 51 active entries)
validate_choreo_suite.py                PASS
validate_task_planner_mvp.py            PASS
validate_callable_skill_configs.py      PASS   (validated_* + final_* configs)
plan_choreo_task.py --task walk_and_wave  PASS
generate_choreo_report.py               PASS
```

## What Is Directly Usable

- **51 callable skills** in `configs/final_callable_skills.yaml`, all inside
  `skillmotion_library/`, all proven to execute single-skill in real GMT/MuJoCo.
- **50 planner skills** in `configs/final_planner_skills.yaml`, all proven to run
  `stand -> skill -> stand`.
- `walk_and_wave` and all runtime demos remain usable and unchanged.

## How To Restore

- Archived full LAFAN1 material clips: move
  `archive/non_callable_skillmotions_removed_from_main_library/<entry>/` back to
  `skillmotion_library/<entry>/`.
- The merge/validation are fully reproducible:
  `scripts/merge_skill_library.py` → `scripts/validate_stand_transitions.py` →
  `scripts/build_final_skill_configs.py`.

## Constraints Honored

- `skillmotion_library/` is the single active usable library; no
  `skillmotion_library_usable/` created.
- No fabricated motions; no failed/unvalidated skill exposed to the planner.
- No raw data deleted; LAFAN1 CC BY-NC-ND 4.0 notes preserved; source
  traceability preserved.
- `main` untouched; no commit or push.
