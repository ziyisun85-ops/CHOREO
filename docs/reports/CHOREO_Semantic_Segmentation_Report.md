# CHOREO Semantic Segmentation Report

Last updated: 2026-06-15
Branch: `20260613`

## Executive Summary

This pass adds a heuristic semantic-level motion segmentation pipeline and a separate `skillmotion_library_semantic/` library of variable-length LAFAN1 G1 segments. Cut points are placed at low-activity / stable moments detected from stability, contact, velocity, pose-change, and heading-change signals, instead of the fixed 8-second windows used by `lafan1_g1_seg_*`.

This is explicitly heuristic segmentation. It does NOT claim full semantic or language understanding. Coarse labels are derived from kinematic statistics plus source-filename hints. LAFAN1 CSV clips carry no foot-contact ground truth, so contact confidence is low and velocity / pose / heading signals dominate.

- Segmentation method: `stability_contact_changepoint_v1`
- Source LAFAN1 G1 clips processed: 40
- Segment length window: min 1.0s, max 6.0s @ 30 FPS

## Counts And Comparison: Semantic vs Fixed 8-second

| metric | semantic (variable) | fixed 8s windows |
| --- | --- | --- |
| segment count | 2446 | 1082 |
| duration mean (s) | 3.6073 | 8.0 |
| duration min/max (s) | 1.0 / 6.0 | 8.0 / 8.0 |
| total material (s) | 8823.4996 | 8656.0 |
| mean start stability | 0.3549 | 0.1905 |
| mean end stability | 0.3376 | 0.1711 |
| mean boundary quality | 0.4474 | 0.2355 |
| mean transition suitability | 0.3881 | 0.2416 |
| mean tracker risk | 0.4621 | 0.5653 |
| duplicate count | 0 | 0 |
| planner candidate count | 662 | 0 |

Note: the fixed 8-second column scores every non-overlapping 240-frame window
across all 40 LAFAN1 G1 clips (1082 windows) to characterize the fixed-window
method. The stored fixed library `skillmotion_library/lafan1_g1_seg_*` was
capped at 952 of these windows; that capped subset is what gets archived.

## Label Distribution

Semantic library:
- `dance`: 428
- `fall`: 103
- `fight`: 323
- `get_up`: 145
- `jump`: 197
- `run`: 200
- `stand`: 80
- `walk`: 970

Fixed 8-second windows (same scorer):
- `dance`: 188
- `fall`: 65
- `fight`: 150
- `get_up`: 50
- `jump`: 90
- `run`: 72
- `stand`: 13
- `walk`: 454

## Semantic Library Validation

- Entries: 2446
- Passed schema+feature checks: 2446
- Failed: 0
- Pass rate: 1.0

## Quality Verdict

- Semantic better on boundary + transition quality: **True**
  - mean_boundary_quality_higher: True
  - mean_transition_suitability_higher: True
  - mean_start_stability_not_worse: True
  - mean_end_stability_not_worse: True
  - mean_tracker_risk_not_worse: True

## Archival Decision (Executed)

Semantic segmentation passed validation (pass rate 1.0) and is better on
boundary/transition quality, so the archival was authorized and **performed**:

- Moved 952 fixed 8-second segments `skillmotion_library/lafan1_g1_seg_*` to
  `archive/fixed_8s_lafan1_segments_before_semantic/` (move, not delete).
- `skillmotion_library/` now holds 52 entries (full LAFAN1 clips + core / RL /
  MDM / planner-demo skills). No full clips, core skills, RL/MDM SkillMotion,
  planner demos, raw CSV, or reports were archived.

All required CHOREO validations passed on the main library after archiving:

```
python scripts/validation/validate_skillmotion_schema.py     # PASS
python scripts/validation/validate_skillmotion_features.py    # PASS
python scripts/validation/validate_choreo_suite.py            # PASS
python scripts/validation/validate_task_planner_mvp.py        # PASS
python scripts/plan_choreo_task.py --task walk_and_wave       # PASS
python scripts/generate_choreo_report.py                      # PASS
```

To restore the fixed segments, move the directories back from
`archive/fixed_8s_lafan1_segments_before_semantic/` into `skillmotion_library/`.

## Constraints And Honesty Notes

- Heuristic segmentation only; no language-level semantic parse is claimed.
- `tracker_risk_score` is a reference-statistics heuristic, not a MuJoCo result.
- LAFAN1 CSV has no `local_body_pos`; foot-contact confidence is low/zero.
- Full LAFAN1 clips, core/RL/MDM/planner skills, raw CSV, and reports are NOT archived.
- Old fixed segments are moved (archived), never deleted permanently.
- lvhaidong/LAFAN1_Retargeting_Dataset README states the original LAFAN1 source data is CC BY-NC-ND 4.0; review before committing, publishing, or redistributing converted SkillMotion derivatives.
