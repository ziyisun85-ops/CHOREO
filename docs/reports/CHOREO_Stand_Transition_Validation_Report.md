# CHOREO Stand-Transition Validation Report

Last updated: 2026-06-15
Branch: `20260613`

## Purpose

After merging every validated skill into `skillmotion_library/` (the single
active library), each active skill was re-validated with **real GMT/MuJoCo
execution** in the merged layout, including a stand-entry / stand-exit test:

```
[stand_ready stabilization] -> <skill> -> <stable_stand_bridge>
```

This single orchestrator run per skill covers both requirements:

- **single-skill execution** — the `skill_001_<skill>` segment must succeed from
  a `stand_ready` reset (no crash, no fall, segment completes);
- **stand entry/exit** — the initial stabilization (stand entry) and the trailing
  transition + `stable_stand_bridge` (stand exit) must succeed, i.e.
  `stable_stand_bridge -> skill -> stable_stand_bridge`.

Driver: `scripts/validate_stand_transitions.py` (subprocess per skill, timeout,
real `scripts/run_harness_sequence.py` orchestrator run with `matching_mode:
static` so the full validated clip executes).

## Results

| Metric | Count |
| --- | --- |
| Active skills validated | **51** |
| Passed single-skill execution | **51** |
| Passed stand→skill→stand | **50** |
| Single-skill failures | 0 |
| Stand-exit failures (demoted) | **1** (`sem_fall_05`) |

### By group (stand→skill→stand pass / total)

| Group | Pass/Total |
| --- | --- |
| core (runtime/demo/planner primitives) | 12/12 |
| semantic | 38/39 |

### Semantic by label (stand→skill→stand pass / total)

| Label | Pass/Total |
| --- | --- |
| dance | 8/8 |
| fight | 5/5 |
| jump | 6/6 |
| run | 7/7 |
| stand | 7/7 |
| walk | 5/5 |
| fall | 0/1 |

## The one demotion

`sem_fall_05` (`lafan1_g1_sem_0574_fallandgetup2_subject2_001363_001494`, label
`fall`) passes **single-skill execution** but fails **stand exit**: a fall motion
ends off-feet, so the transition back to `stable_stand_bridge` cannot recover a
stable stand. It is therefore:

- kept in `configs/final_callable_skills.yaml` (it is callable in isolation), and
- **excluded** from `configs/final_planner_skills.yaml` (not safe to sequence via
  a stand bridge).

It is **not archived** — it passed single-skill execution and remains a valid
entry in `skillmotion_library/`.

## Effect on final configs

- `configs/final_callable_skills.yaml`: **51** skills (all pass single-skill).
- `configs/final_planner_skills.yaml`: **50** skills (12 core + 38 semantic;
  `stand_ready` is also listed as an alias of `stable_stand_bridge`). Only skills
  passing `stand -> skill -> stand` are here.

All entries point to `library_root: skillmotion_library`.

## Outputs

- `outputs/stand_transition_validation/stand_transition_results.csv` / `.json`
- `outputs/stand_transition_validation/failed_stand_transition_skills.csv`
- `outputs/stand_transition_validation/stand_transition_summary.json`
- per-run orchestrator artifacts under
  `outputs/stand_transition_validation/runs/<task_id>/`

## Honesty / Constraints

- "Validated" = real GMT/MuJoCo execution in the final `skillmotion_library/`
  layout, not a heuristic score.
- No motions fabricated; no raw data deleted; `main` untouched; no commit/push.
- LAFAN1 source data is CC BY-NC-ND 4.0.
