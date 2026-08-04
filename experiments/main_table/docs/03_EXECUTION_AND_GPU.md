# Execution and GPU Scheduling

## 1. Execution principles

The formal runner supports single-method execution, resume, deterministic trial keys, worker-local logs, and final deduplication.

Methods and shards are executed strictly one at a time. At most one benchmark
worker may run, even when measured GPU memory would permit more. The active
motion-library expansion processes are not benchmark workers and remain active.

## 2. Motion-library expansion priority

The local motion-library expansion process remains active.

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

Current Table 1 policy:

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
untouched. Therefore the formal run uses one CPU worker behind a physical- and
commit-memory guard. The guard stops only that worker during an expansion
memory spike and resumes its fsynced JSONL trial keys when safe. Measured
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

Example:

```bash
G:\App\Miniconda\envs\gmt\python.exe scripts/benchmarks/run_main_table.py ^
  --method choreo ^
  --device cpu ^
  --num-shards 1 ^
  --shard-id 0 ^
  --output-dir experiments/main_table/outputs/choreo ^
  --max-parallel-workers 1 ^
  --resume
```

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

## 10. Formal execution order

1. Keep the resumable CHOREO CPU run active.
2. Keep TextOp as N/A by operator decision.
3. Resolve UniAct, OMG, ARDY + SONIC, and FRoM-W1 in that order.
4. Do not enter the next method until the current method has an isolated
   environment, verified official checkpoints, a passing official demo, and a
   passing Table 1 smoke.
5. Profile GPU use with `--max-parallel-workers 1`; never overlap GPU demos or
   baseline benchmark workers.
6. Merge workers, validate counts, and aggregate metrics.

## 11. Parallel execution report

Generate:

```text
experiments/main_table/results/parallel_execution_report.json
```

Include the enforced maximum of one benchmark worker, peak memory, mean
utilization, episode throughput, OOM count, retry count, motion-library
resource reservation, and timestamps. Concurrent method combinations must be
an empty list.
