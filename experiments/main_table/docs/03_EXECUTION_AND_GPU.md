# Execution and GPU Scheduling

This records the completed Table 1 run's scheduling policy. CHOREO and OMG
each have accepted 500-episode outputs; no Table 1 worker is currently
expected to run. For new work, follow the applicable protocol in `agent.md`.

## 1. Execution principles

The formal runner supports single-method execution, resume, deterministic trial keys, worker-local logs, and final deduplication.

Methods and shards are executed strictly one at a time. At most one benchmark
worker may run, even when measured GPU memory would permit more. The active
motion-library expansion processes were not benchmark workers. Detect any live
jobs afresh before starting another experiment.

## 2. Motion-library expansion priority

Historical PID and memory observations here are not a live resource reservation.

Before scheduling GPU workers:

1. Detect active expansion processes.
2. Record command line, PID, GPU usage, and output directory.
3. Reserve their current memory and compute demand.
4. Start one benchmark worker only when it fits within remaining capacity.
5. Keep GPU demos and formal baseline workers exclusive. One low-memory
   environment install or checkpoint transfer for the current baseline may
   overlap the guarded CPU CHOREO worker when explicitly authorized.

## 3. GPU readiness profiling

Profile CHOREO and every available baseline with a small smoke set. Record GPU model, total memory, free memory before load, memory after load, peak memory, average utilization, episode wall time, simulated-time throughput, and CUDA OOM count.

Write:

```text
experiments/main_table/results/gpu_readiness.json
```

## 4. Scheduling policy

Use measured peak memory to decide whether the next single worker may start
after reserving active motion-library usage. Do not use spare capacity to run
another baseline concurrently.

Policy used for the completed Table 1 run:

```text
one motion-library expansion pipeline
plus at most one benchmark worker
```

Multiple GPUs do not change the method-serial policy. Assign the single worker
with `CUDA_VISIBLE_DEVICES` or `--device`.

For the formal CHOREO run, the measured CUDA worker required about 3.11 GiB of
private system memory and reduced the protected host to 710,172 KiB free
physical memory. The existing `gmt` CPU environment reduced measured peak
private memory to 2,122,969,088 bytes and left the expansion GPU reservation
untouched. Therefore that formal run used one CPU worker behind a physical- and
commit-memory guard. The guard stopped only that worker during an expansion
memory spike and resumed its fsynced JSONL trial keys when safe. Measured
worker-start samples set the commit-memory start threshold to 5,200 MiB; lower
4.7--4.9 GiB starts repeatedly collided with an expansion allocation before
writing a trial.

## 5. Required CLI options

```text
--method
--device
--num-shards
--shard-id
--resume
--max-parallel-workers
--output-dir
--max-canonical-tasks-per-length
--repetitions
```

The completed run's exact command and environment are retained in
`../results/formal_execution_status.json` and its worker manifest. The former
Windows launch command is not a current Linux rerun instruction.

## 6. Trial identity

Use:

```text
method|task_id|prompt_variant_id|seed
```

A completed key is skipped during resume. Shard merging validates unique keys and expected counts.

## 7. Worker outputs

```text
experiments/main_table/outputs/<method>/workers/<worker_id>/
├── raw_trials.jsonl
├── worker_manifest.json
├── stdout.log
├── stderr.log
└── runtime_events.jsonl
```

Final method output:

```text
experiments/main_table/outputs/<method>/raw_trials.jsonl
```

## 8. Resource failures

Handle CUDA OOM, GPU driver errors, system-memory exhaustion, worker crashes, repeated simulator crashes, and checkpoint-load failures as `resource_failure`.

After OOM, reduce concurrency and retry the affected trial. Preserve the original worker diagnostic. The final record reflects the successful retry or terminal resource failure.

## 9. Smoke-test scope

For every method, run two atomic canonical tasks and two tasks for each multi-action length, using one prompt variant and one repetition.

Verify prompt input, model loading, motion generation, G1 execution, event logging, semantic evaluation, physical evaluation, switch evaluation, trial serialization, resume, and aggregation.

## 10. Completed execution

CHOREO and OMG each have 500 unique raw episodes and completed acceptance.
TextOp, UniAct, ARDY + SONIC, and FRoM-W1 remain N/A for the blockers in
`../results/baseline_readiness.json`. See `../results/acceptance_report.json` and
`../results/table1_main_results.md`. Do not restart a completed run from this
historical schedule; a new run needs its own scope, protocol, and output.

## 11. Parallel execution report

Generate:

```text
experiments/main_table/results/parallel_execution_report.json
```

Include the enforced maximum of one benchmark worker, peak memory, mean
utilization, episode throughput, OOM count, retry count, motion-library
resource reservation, and timestamps. Concurrent method combinations must be
an empty list.
