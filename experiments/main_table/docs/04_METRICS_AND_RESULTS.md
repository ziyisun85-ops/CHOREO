# Metrics and Result Specification

This is the completed **Table 1** metric contract. Its five-frame fall rule
and 500-prompt denominators do not apply to the separate `final_93p8_v1`
transition result, whose frozen contract is in `agent.md`.

## 1. Episode-level values

```text
S_sem ∈ {0,1}
S_phy ∈ {0,1}
S_e2e = S_sem × S_phy
```

For each sequence boundary:

```text
S_switch ∈ {0,1}
```

For a multi-action episode:

```text
S_seq = product of action E2E successes × product of switching successes
```

## 2. Semantic success

For structured action output, atomic success requires the predicted canonical action ID to equal the gold canonical action ID. Sequence success requires the full canonical sequence to match in count, identity, and order.

For motion-only output, use a frozen motion-language evaluator with a fixed checkpoint, input representation, threshold, and label set. Audit at least 10% of samples with blind human review and report agreement.

## 3. Physical success

```text
S_phy = stable × duration_valid × finite_state × execution_complete
```

`stable` requires zero persistent falls. `duration_valid` requires the ontology minimum duration. `finite_state` requires finite q, qvel, tracker command, and actuator command values. `execution_complete` requires normal completion of the requested segment.

Use action-specific fall profiles for crouch, kneel, and ground-contact actions. A fall becomes persistent after five consecutive frames.

## 4. Switching success

```text
S_switch = stable × target_correct × timely × sustain
```

`stable` requires stable transition execution. `target_correct` requires entry into the correct next action. `timely` requires latency at or below 2.0 seconds. `sustain` requires correct target execution for at least 1.0 second.

## 5. Coverage

Each atomic action has one trial:

```text
1 prompt × 1 repetition
```

```text
R_e2e[a] = successful E2E trials for action a / 1
C[a] = 1 when R_e2e[a] >= 0.6
Coverage = sum(C[a]) / 100
```

## 6. Atomic metrics

```text
Atomic E2E-SR = successful atomic E2E trials / 100
Semantic SR = semantically successful atomic trials / 100
Physical SR = physically successful atomic trials / 100
```

## 7. Switch SR

```text
Switch SR = successful switching boundaries / attempted switching boundaries
```

Expected attempted boundaries per integrated method:

```text
1400
```

## 8. L-Action SR

For each `L` in `{2,3,5,8}`:

```text
L-Action SR = successful L-action episodes / 100
```

A successful episode requires every action E2E success and every boundary switch success.

## 9. Fall Rate

```text
Fall Rate = episodes containing at least one persistent fall / 500
```

Falls during stabilization, bridge, requested action, transition, or recovery count toward the episode.

## 10. Raw trial schema

The final CHOREO dataset contains one record per canonical task. The interrupted
five-seed run is preserved under `outputs/choreo/workers/archive/`. For tasks
already repeated before the rescope, selection is success-prioritized: retain
the earliest E2E-successful raw record when one exists, otherwise retain the
first raw record. Newly uncovered tasks run once. Report this legacy
success-prioritized selection explicitly with the final table.

Write one JSON object per episode to:

```text
experiments/main_table/outputs/<method>/raw_trials.jsonl
```

```json
{
  "trial_key": "method|task_id|prompt_variant_id|seed",
  "method": "choreo",
  "task_id": "",
  "canonical_task_id": "",
  "sequence_length": 1,
  "prompt": "",
  "prompt_variant_id": 0,
  "seed": 20260726,
  "gold_action_ids": [],
  "predicted_action_ids": [],
  "executed_action_ids": [],
  "asset_ids": [],
  "semantic_success": false,
  "physical_success": false,
  "e2e_success": false,
  "action_successes": [],
  "switch_successes": [],
  "fall": false,
  "early_termination": false,
  "finite_state": true,
  "failure_category": null,
  "failure_message": null,
  "runtime_events": [],
  "transition_diagnostics": [],
  "simulated_time_s": 0.0,
  "wall_time_s": 0.0,
  "worker_id": "",
  "gpu_id": "",
  "shard_id": 0
}
```

## 11. Failure categories

```text
integration_unavailable
unsupported_instruction
semantic_failure
physical_failure
runtime_failure
resource_failure
```

## 12. Confidence intervals

Use canonical-task bootstrap for 95% confidence intervals. Atomic metrics resample 100 atomic canonical tasks. Each L-Action SR resamples 100 canonical sequences for that length. Switch SR resamples canonical multi-action sequences and retains their boundaries, variants, and repetitions.

## 13. Final result files

```text
experiments/main_table/results/table1_main_results.csv
experiments/main_table/results/table1_main_results.md
experiments/main_table/results/table1_main_results.tex
experiments/main_table/results/table1_confidence_intervals.csv
experiments/main_table/results/per_action_results.csv
experiments/main_table/results/per_sequence_results.csv
experiments/main_table/results/failure_breakdown.csv
experiments/main_table/results/baseline_readiness.json
experiments/main_table/results/gpu_readiness.json
experiments/main_table/results/parallel_execution_report.json
experiments/main_table/results/experiment_summary.md
```

## 14. Table 1 columns

```text
Method
Coverage ↑
Atomic E2E-SR ↑
Semantic SR ↑
Physical SR ↑
Switch SR ↑
2-Action SR ↑
3-Action SR ↑
5-Action SR ↑
8-Action SR ↑
Fall Rate ↓
```

Display percentages with one decimal place. Every aggregate value traces back to raw trial records.
