# Acceptance Checklist

Historical Table 1 review checklist. The independent
[`acceptance_report.json`](../results/acceptance_report.json) passed 19/19
checks for the delivered table. A checked item below means its required
evidence or recorded blocker was reviewed; it does **not** mean every baseline
checkpoint was available, every official demo succeeded, or all six methods
produced 500 trials. Only CHOREO and OMG did so. The four N/A methods and their
specific blockers are recorded in
[`baseline_readiness.json`](../results/baseline_readiness.json).

## A. Local-system safety

- [x] Active motion-library expansion jobs remain running.
- [x] Existing Source Adapter, Runtime, Transition Planner, SkillMotion, and GMT Tracker behavior remains intact.
- [x] Experiment files stay under approved directories.
- [x] Git commit, push, pull, and staging are skipped.

## B. Benchmark data

- [x] Ontology contains exactly 100 canonical atomic actions.
- [x] Atomic set contains exactly 100 canonical tasks.
- [x] Each multi-action length contains exactly 100 canonical tasks.
- [x] Every canonical task contains exactly one prompt.
- [x] Total unique prompt count equals 500.
- [x] IDs, sequence lengths, duplicate checks, and ambiguity checks pass.
- [x] Formal benchmark hashes are recorded.

## C. Baseline readiness

For each method:

- [x] Official paper, project page, and repository are verified.
- [x] Public repositories and assets are acquired where available; missing releases are documented.
- [x] Commit SHAs and available checkpoint SHA256 values are recorded; missing checkpoints are identified.
- [x] License and environment are recorded, including missing license declarations.
- [x] Official minimal demos are attempted; success or blocker is recorded.
- [x] stdout and stderr for demo attempts are saved.
- [x] Native embodiment, input, output, and G1 adaptation are documented.
- [x] Adapter status and blockers are recorded.

## D. Method interface

- [x] CHOREO adapter calls formal local modules.
- [x] The integrated OMG adapter calls official code and checkpoints; unavailable methods remain N/A.
- [x] Method input contains the natural-language prompt.
- [x] Gold action IDs stay inside the evaluator.
- [x] Outputs follow the common schema.
- [x] Unsupported instructions enter formal failure statistics.
- [x] Integration-unavailable methods appear as N/A.

## E. GPU and parallel execution

- [x] GPU smoke test completed for each available method.
- [x] Peak memory and episode runtime are recorded.
- [x] Active motion-library GPU use is reserved.
- [x] Parallel worker count follows measured memory.
- [x] Worker logs remain separate.
- [x] Resume works.
- [x] Shard merge preserves unique trial keys.
- [x] Resource failures stay separate from method failures.

## F. Episode counts

For every integrated method:

- [x] Atomic episodes equal 100.
- [x] 2-action episodes equal 100.
- [x] 3-action episodes equal 100.
- [x] 5-action episodes equal 100.
- [x] 8-action episodes equal 100.
- [x] Total episodes equal 500.
- [x] Attempted switch boundaries equal 1400.
- [x] Successful and failed trials are stored.

## G. Metric correctness

- [x] Semantic SR, Physical SR, and Atomic E2E-SR use atomic trials.
- [x] Coverage uses one trial per action and threshold 0.6 (therefore a passing action contributes 1 and a failing action contributes 0).
- [x] Switch SR uses attempted boundaries.
- [x] L-Action SR requires all actions and switches.
- [x] Fall Rate uses all 500 episodes.
- [x] Stabilization, bridge, and recovery falls count toward Fall Rate.
- [x] Synthetic aggregation tests match manual calculations.
- [x] 95% confidence intervals use canonical-task bootstrap.

## H. Output artifacts

- [x] `table1_main_results.csv`
- [x] `table1_main_results.md`
- [x] `table1_main_results.tex`
- [x] `table1_confidence_intervals.csv`
- [x] `per_action_results.csv`
- [x] `per_sequence_results.csv`
- [x] `failure_breakdown.csv`
- [x] `baseline_readiness.json`
- [x] `gpu_readiness.json`
- [x] `parallel_execution_report.json`
- [x] `experiment_summary.md`

## I. Traceability

- [x] Every table value traces to raw JSONL trials.
- [x] Every trial records prompt, seed, prediction, execution, and outcome.
- [x] Every run records environment and hash information.
- [x] Every baseline records official-source evidence.
- [x] Completed phases appear in progress files.

## J. Final chat report

Report modified files, new files, detected motion-library jobs, expansion status, dataset counts, official baseline sources, download status, commit SHAs, checkpoint status, official demo status, benchmark hashes, peak GPU memory, worker count, parallel combinations, smoke-test results, formal-run counts, method integration status, result paths, failed trial counts, CUDA OOM events, resource conflicts, blockers, and exact commands.
