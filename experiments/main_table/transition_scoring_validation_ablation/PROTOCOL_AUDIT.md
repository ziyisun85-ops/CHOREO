# Transition Scoring and Validation Ablation — Protocol Audit

Audit date: 2026-09-09 (Asia/Shanghai)

## Canonical mainline located

- Execution entry: `experiments/transition/run.py`.
- Canonical profile: `experiments/transition/config/final_93p8_v1.yaml`.
- Frozen task manifest: `experiments/transition/config/fair_transition_tasks_130.json`.
- Prompt bank: `experiments/main_table/data/sequence_{2,3,5,8}_prompts.jsonl`.
- Prompt planning: `TaskPlanAgent` with `FrozenOntologyPromptPlanner`; evaluator
  `gold_action_ids` are attached only after execution.
- Formal motion registry:
  `experiments/main_table/config/skills_formal_snapshot.yaml` plus the exact
  asset overrides named by `final_93p8_v1.yaml`.
- GMT profile/checkpoint: `configs/trackers/gmt_g1.yaml` and
  `assets/trackers/gmt_g1/pretrained.pt`.
- Canonical full-run validator:
  `scripts/benchmarks/validate_final_transition_run.py`.
- Raw records and summaries: `<output>/raw_trials.jsonl`,
  `<output>/results/table3_transition_full.json`, and
  `<output>/results/per_boundary_results.csv`.

The manifest contains 130 unique tasks with the required distribution:
20 two-action, 26 three-action, 36 five-action, and 48 eight-action tasks.

## Frozen execution contract

- Seed: `20260726`, reset for every episode.
- Robot/simulator: Unitree G1 XML in MuJoCo.
- Device and scheduling: CPU, one worker, one shard, strictly serial.
- Tracker: frozen single `gmt_g1`; tracker-aware routing disabled.
- Controller/checkpoint updates: frozen; zero test-time gradient updates.
- Online prompt-plan updates: zero.
- Initial state: the deterministic state captured after GMT initialization and
  restored before every task. The ablation runner now serializes and hashes it
  in every arm so cross-arm identity can be checked.
- Horizon: no independent fixed wall-clock episode horizon exists. Each episode
  executes the selected frozen SkillMotion frame ranges and configured
  transition segments, stopping on a physical/runtime failure.
- Transition interpolation: 24 frames unless an existing pair contract says
  otherwise; safe-stand bridge body and stable-exit rules remain exactly those
  in `final_93p8_v1.yaml`.
- Persistent fall: 25 consecutive control frames at `control_dt=0.02 s`.
- Executable recovery: disabled.
- Future-reference end behavior: `wrap`, plus already frozen asset-specific
  contracts.

## Paper concept to implementation mapping

| Paper concept | Real implementation | Ablation switch and exact effect |
|---|---|---|
| motion-continuity score | `execution_runtime/transition/planner.py`: `_components`, `_weights`, `_best_match`, bridge `entry_cost + exit_cost`, and the score thresholds in `_plan_final_93p8` | `motion_continuity_score=false`: do not use the weighted cost for frame/bridge ordering or score-threshold overrides; retain all hard thresholds and choose deterministically by frozen window/candidate order (duration penalty remains for bridge ordering). |
| controller-compatibility score | `execution_runtime/matcher.py`: `MotionMatcher._pose_search_select` and `_pose_score`, comparing the current MuJoCo/GMT `RobotState` with target-motion entry candidates using the frozen `matching.score_weights` | `controller_compatibility_score=false`: use `MotionMatcher`'s existing `static` path and frozen default entry frame. This is distinct from, and does not disable, the transition planner's hard compatibility thresholds. |
| bridge validation | `execution_runtime/transition/planner.py`: `_validated_motion`, together with rejected-candidate admission from `execution_runtime/transition_candidate_pool.py` | `bridge_validation=false`: construct the same complete curated candidate list and keep scoring/generation unchanged, but bypass `rejection_reason` and registry `single_skill`/`stand_transition` gates. Unregistered or unreadable motions still fail closed. |

No source contains a separately named or learned “controller-compatibility
score.” The mapping above is the only executable state-to-motion score in the
frozen mainline. Treating `TransitionPlanner.compatibility` thresholds as that
score would conflate a hard seam gate with live controller-state entry matching.

## Experiment matrix

| Variant | Continuity score | Controller compatibility score | Bridge validation |
|---|---:|---:|---:|
| Full CHOREO | on | on | on |
| w/o Continuity | off | on | on |
| w/o Compatibility | on | off | on |
| w/o Bridge Validation | on | on | off |

All wrapper configurations inherit the same Full wrapper, which itself extends
the unmodified canonical `final_93p8_v1.yaml`. The runner rejects an unknown
wrapper, a wrong inheritance chain, an extra profile override, or more than the
authorized switch difference.

## Metric audit and prior-result reconciliation

- Sequence success requires every requested action and every boundary to
  complete. Unattempted boundaries are retained as switch failures.
- Canonical Switch SR is `target_correct && transition_success` over all planned
  boundaries. `switch_latency_s` is recorded, but the accepted 130-task runner
  has no latency threshold (`latency_threshold_s = null`). The legacy
  `experiments/main_table/config/main_table.yaml` 2-second threshold is not part
  of `final_93p8_v1`; applying it would mix protocols.
- Fall Rate includes every task; no failed task may be removed. Missing frozen
  assets are treated as resource failures and must make validation fail rather
  than be silently excluded from this ablation.
- Delta q is the mean, over attempted boundaries, of the maximum adjacent
  actual-MuJoCo joint-position jump measured at that boundary's real segment
  seams.

The values supplied in the request (124/130 overall; 20/20, 26/26, 33/36,
45/48; 96.7% Switch SR; 4.6% Fall Rate; 0.0170 rad) match the historical
incremental `transition_table3_asset_entry_final` record cited by repository
progress. Its original incremental output directory is no longer present.

The latest present and validator-accepted fresh `final_93p8_v1` result is
`experiments/transition/outputs_final_93p8_stable_exit_strategy_full130_cpu_20260826`:
125/130 overall; 20/20, 26/26, 32/36, 47/48; 542/552 Switch SR; 5/130 Fall
Rate; 0.016131389 rad Delta q. Therefore the new Full arm must be compared with
both records, while retaining its own measured values without adjustment.

## Newly authorized ablation execution

Protocol: `final_93p8_scoring_validation_ablation_v1`. Each arm uses
`experiments/transition/run.py` with `--methods choreo --device cpu`, the frozen
130-task manifest, one explicit wrapper config, and a fresh output directory.
The four arms must run serially inside one new tmux session. Smoke uses exactly
`sequence_2_001_v0` and `sequence_8_000_v0`; its records are stored separately
and never aggregated into the full result.
