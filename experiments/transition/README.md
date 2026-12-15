# CHOREO transition experiments

This is the current index for transition results. Before starting any new
motion-execution, transition, comparison, or ablation run, read [`agent.md`](../../agent.md)
in full. It is the sole protocol authority. Historical commands in older
reports are evidence of past runs and do not authorize a new one.

## Accepted single-GMT mainline

`final_93p8_v1` is the formal frozen 130-task **development-set** result on
Unitree G1 MuJoCo: CPU, one frozen `gmt_g1`, no executable recovery, 25-frame
persistent-fall rule, and a frozen prompt plan. Its independent validator
passed integrity and performance: **125/130 (96.15%)**, including **47/48**
eight-action tasks. Five failed trials remain in the raw denominator.

- [Current result summary](RESULTS_CURRENT_ZH.md)
- [Validation report](outputs_final_93p8_stable_exit_strategy_full130_cpu_20260826/results/final_transition_validation.json)
- [Raw records](outputs_final_93p8_stable_exit_strategy_full130_cpu_20260826/raw_trials.jsonl)

This result measures execution of frozen action plans. It is separate from the
500-prompt language-conditioned [Table 1](../main_table/results/table1_main_results.md)
and is not a five-method or multi-Tracker comparison.

## Other saved runs and their limits

| Run | Evidence | Current conclusion |
| --- | --- | --- |
| `final_93p8_gmt_sonic_v1` | [130-task validator](outputs/final_93p8_gmt_sonic_v1_full130_cpu_20260905/results/final_gmt_sonic_validation.json) | Integrity passed, but 122/130 and 8 falls failed promotion. One real GMT→SONIC switch was admitted. |
| `multi_tracker_v1` | [Protocol and gates](../../agent.md) | General paired superiority over single GMT is unproven; do not promote pairwise or subset results. |
| Historical 400-task, five-method comparison | [Saved results](outputs_table3_full400x5_gmt_cpu_20260825/results/) | 2,000 records under an earlier contract; not the later `final_93p8_transition_ablation_v1` result. Its current validator reports a `run.py` input-hash mismatch after later code changes, so it is not a current-code pass. |
| `final_93p8_transition_ablation_v1` GPU run | Local output under `${CHOREO_HOME}/choreo_transition_outputs/final_93p8_transition_ablation_v1_full400_gpu1_20260829/` | 2,000 raw records exist, but the saved status still says `running` and no final validator was found; do not cite as accepted. |
| Transition scoring/validation component ablation | Local CUDA output under `${CHOREO_HOME}/choreo_transition_outputs/transition_scoring_validation_ablation_cuda_20260909T200527+0800/` | Four 130-task arms; validation records an authorized CUDA execution deviation, not the canonical serial CPU result. |

Large historical traces and runtime state remain local. Compact code, raw
records, result summaries, and hashes are preserved on the GitHub
`experiments/results1` branch; local full-output compatibility paths are
recorded in `archive/experiments_results1_local_20261010/archive_manifest.json`.

## Metrics and archived analysis

[METRICS.md](METRICS.md) defines transition metrics. The
[complete August results report](COMPLETE_RESULTS_20260827_ZH.md),
[formal-profile development notes](FINAL_93P8_ZH.md), and
[historical handoff](HANDOFF.md) retain their original experiment context.
They must not be read as a current execution schedule. Any new result keeps
its own raw JSONL, failures, input hashes, and independent validator output.
