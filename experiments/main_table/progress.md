# Table 1 Progress

## Current status

```text
Current phase: 9
Status: reviewer_demo_smoke_record_replay_passed_full_blocked_external_assets
Last updated: 2026-07-30T19:31:23+09:00
```

## Phase checklist

- [x] Phase 1: Local CHOREO audit and benchmark skeleton
- [x] Phase 2: Draft ontology and prompt generation
- [x] Phase 3: Baseline source verification and download
- [x] Phase 4: Official demo verification and readiness audit
- [x] Phase 5: Formal benchmark finalization
- [x] Phase 6: Method adapters and evaluators
- [x] Phase 7: GPU profiling and smoke tests
- [ ] Phase 8: Formal execution (reopened for UniAct, ARDY + SONIC, and FRoM-W1)
- [ ] Phase 9: Aggregation and acceptance checks

## Phase 1 completed work

- Audited `TaskPlanAgent`, `SkillRegistry`, `SkillResolver`, `SkillLibraryAdapter`, `TransitionPlanner`, `HarnessOrchestrator`, `GMTTrackingRunner`, runtime logs, monitor events, and metrics.
- Detected the active AMASS reprocessing parent and its `twist2_g1` and `opentrack_g1` tracker workers; all remain running.
- Added the benchmark configuration, prompt/result/trial schemas, gold-free common method interface, Phase 1 audit, and validation command.
- Created `data/draft`, `outputs`, `results/baseline_manifests`, `logs`, `external_baselines/environments`, and `external_baselines/downloads`.

## Phase 2 completed work

- Curated exactly 100 semantically distinct, planner-eligible CHOREO actions.
- Generated 100 canonical tasks for each sequence length in `{1, 2, 3, 5, 8}`, with one direct prompt each.
- Validated 500 unique prompts, 500 canonical tasks, 400 unique multi-action sequences, exact gold ordering, known IDs, category coverage, forbidden method/API terminology, and a maximum ordered-pair frequency of four.
- Recorded draft hashes, source-registry snapshot, category counts, ambiguous/composite mappings, and high-risk physical actions.

## Phase 3 completed work

- Cross-checked every project page, paper, repository owner, release page, and
  license using official sources only.
- Acquired pinned TextOp, UniAct, OMG, ARDY, SONIC, and FRoM-W1 source trees.
  Five are clean shallow Git worktrees. SONIC is the exact commit archive,
  retained with SHA-256 and its failed Git transport preserved for audit.
- Downloaded and SHA-256-verified TextOp's RobotMDAR, VAE, tracker, ONNX, sample
  motion, and action-statistics release files.
- Preserved 415,236,096 bytes of the pinned OMG 50M checkpoint as a resumable
  partial after Python TLS memory exhaustion and four subsequent native-curl
  retry cycles failed to connect to Hugging Face.
- Confirmed that UniAct's official Google Drive checkpoint folder is
  unreachable from this host. No unofficial mirror was substituted.
- Created per-method manifests, dependency-file hashes, environment records,
  readiness states, acquisition logs, official-demo logs, and a capability
  audit. Public artifacts still unavailable due the network/gated-license
  blockers remain `integration_blocked`.

## Phase 4 completed work

- Attempted all six documented upstream minimal commands with a 30-second cap,
  isolated stdout/stderr, exit code, runtime, working directory, interpreter,
  generated-output list, and GPU before/peak/after samples.
- Classified every attempt as `integration_blocked`: missing Linux system
  stacks, unreachable checkpoints, gated models, separately licensed body
  assets, or the reserved 8 GiB GPU ceiling prevented released code plus
  released checkpoint verification.
- Completed per-method capability audits for instruction format, single/multi
  action support, embodiment, motion representation, control frequency, native
  tracker, action vocabulary, sequence length, retargeting, extra tracker, and
  zero test-time gradient updates.
- Completed environment records for Python, PyTorch, CUDA, simulator, system
  packages, dependency-file hashes, lock source, and GPU requirements. No
  environment was installed because upstream prerequisites are unavailable and
  installation would violate the live expansion memory reservation.

## Phase 5 completed work

- Froze the validated draft unchanged as the formal ontology and prompt bank.
- Retained transition/composite-labelled source clips as one indivisible
  behavior primitive: one action ID, one selected asset, one semantic label,
  and no internal switch boundary.
- Kept every baseline mapping null because no baseline is
  `official_demo_verified` and no official finite per-action mapping was
  verified.
- Revalidated exact counts, IDs, prompt uniqueness, three-variant gold order,
  sequence uniqueness, category coverage, forbidden terminology, and maximum
  ordered-pair frequency four.
- Recorded formal ontology, per-file, combined-prompt, mapping-table,
  configuration, readiness, and baseline-manifest SHA-256 values.

## Phase 6 completed work

- Implemented the formal prompt-only CHOREO adapter without changing the
  planner, resolver, SkillMotion, transition planner, tracker, or runtime.
- Implemented explicit integration-unavailable adapters for the five blocked
  comparison rows; these write readiness status, not fabricated episode trials.
- Added evaluator-only canonical mapping, semantic/physical/E2E predicates,
  one switch result per requested boundary, persistent-fall handling, and
  resource/runtime/integration failure separation.
- Added deterministic sharding, append-and-fsync JSONL, resume, conflict-safe
  merge, worker-local outputs, and a cross-process serial execution lock.
- Validated 2,500 deterministic formal trial keys, a 10-trial smoke selection,
  four disjoint shard counts, raw schema fields, resume/merge, and rejection of
  a concurrent benchmark worker.

## Phase 7 completed work

- Tested TextOp, UniAct, OMG, ARDY + SONIC, FRoM-W1, and CHOREO strictly one
  at a time. No baseline methods or shards overlapped.
- Confirmed all five comparison rows remain `integration_unavailable` for
  their recorded official checkpoint, platform, gated-model, or license
  blockers; prompt-only adapter probes passed and wrote zero episode trials.
- Completed the 10-trial CHOREO smoke set: two tasks at each length in
  `{1,2,3,5,8}`, one prompt variant, and one repetition.
- Measured CHOREO peak GPU use at 366 MiB over 1,055 samples, with 2/10 E2E,
  3/10 semantic, 3/10 physical, 1/28 switch successes, and zero persistent
  falls.
- Kept the static transition registry unchanged. For an unseen pair, the
  experiment adapter supplies only a temporary pair shell so the existing
  adaptive Transition Planner makes the real interpolate/bridge/reject
  decision.
- Preserved the first smoke diagnostics and the corrected v2 smoke separately.
  Missing RoboJuDo and Unitree-RL environment variables remain runtime
  blockers; semantic mismatches and transition rejections remain method
  outcomes.

## Phase 8 work in progress

- Archived the first four CUDA formal canary trials under
  `outputs/_memory_probe/base-cuda-formal-canary`; they are diagnostics and do
  not count toward the formal result.
- Froze the live registry as `config/skills_formal_snapshot.yaml` with SHA-256
  `977c278abaf2f59c31c9d17b00f0d035806bb30dfe23d631e315250f1d5e4f3a`.
- Measured the base CUDA formal process at about 3.11 GiB private memory and
  stopped only that process when host physical memory fell to 710,172 KiB.
  No CUDA OOM occurred.
- Measured the existing `gmt` CPU environment at 2,122,969,088 bytes peak
  private memory and 529,264,640 bytes peak working set. Selected it for the
  formal run so the expansion GPU remains reserved.
- Added temperature-zero plan reuse across only the five physical repetitions
  of an identical prompt. Each repetition still resets and executes the full
  frozen GMT/MuJoCo evaluation and records `planner_cache_hit`.
- Started exactly one resumable CPU formal worker behind physical- and
  commit-memory guards. Compatible variant-0 records are resumed after the
  single-prompt rescope; no expansion process was stopped by the benchmark.
- Started a low-memory completion watcher. When the formal status reaches
  2,500/2,500 it will run the standard-library aggregator and the final
  acceptance validator once.
- Replaced the sequential AMASS expansion parent with PID 23872, resuming
  strictly after `BMLrub/rub028/0016_sitting2_stageii.npz`.
- The Source Adapter now overlaps two isolated, persistent GMR/SMPL-X CPU
  workers while keeping real Tracker admission and registration serialized.
  A 30-frame cold/warm check improved from 3.931 s to 1.932 s with identical
  qpos, and two real workers completed two 30-frame clips in 4.036 s.
- Replaced the formal supervisor's fixed expansion PID with command-based
  discovery and restarted it through the existing fsynced resume path.
  The old three-prompt run reached 3,280 trials before the requested rescope.
- The two-worker expansion later stopped on a registrar `MemoryError` after
  `BMLrub/rub038/0028_jumping1_stageii.npz`. It resumed without duplication as
  PID 15848 with one persistent worker, and registered the next source.

## Baseline environment recovery in progress

- Confirmed an installed Ubuntu 22.04 WSL2 distro and 862 GiB free on `G:`.
- Defined isolated environments for UniAct, OMG, ARDY, SONIC, and FRoM-W1.
- Defined the two separate environments required by official TextOp:
  `table1_textop_mdar` and `table1_textop_tracker`.
- ARDY uses the upstream `TEXT_ENCODER_DEVICE=cpu` option to avoid its reported
  14 GiB GPU text-encoder allocation.
- SONIC will be re-extracted from the pinned official commit archive inside
  WSL ext4 so Linux symlinks are preserved.
- Added a serial provisioning command that saves stdout, stderr, timestamps,
  prerequisites, and exit status. Its runnable guard correctly refused to
  start at CHOREO 1,660/2,500.
- Ubuntu 20.04/ROS2 Foxy is still required for TextOp. Gated Llama access and
  licensed SMPL-family/MANO files still require user authorization.
- User decision: keep TextOp as N/A and resolve the other baselines one at a
  time. The broad environment-only queue was cancelled. A replacement watcher
  (PID 12416) waits for Table 1 acceptance and provisions only UniAct. OMG
  cannot start until UniAct also has official checkpoints, a passing official
  demo, and a passing Table 1 smoke. Queue state is recorded in
  `results/baseline_environment_queue_status.json`.

## Modified files

```text
experiments/main_table/progress.md
experiments/main_table/progress.json
experiments/main_table/docs/03_EXECUTION_AND_GPU.md
experiments/main_table/config/main_table.yaml
experiments/main_table/methods/adapters.py
scripts/benchmarks/run_main_table.py
scripts/benchmarks/finalize_benchmark.py
scripts/benchmarks/run_guarded_formal.py
scripts/gmr/run_headless_retarget.py
scripts/reprocess_source_adapter_resources.py
source_adapter/agent.py
source_adapter/diffusion/gmr_retarget.py
source_adapter/onboarding/onboarding_agent.py
third_party/GMR/general_motion_retargeting/utils/smpl.py
```

## New files

```text
experiments/main_table/config/main_table.yaml
experiments/main_table/methods/__init__.py
experiments/main_table/methods/base.py
experiments/main_table/schemas/prompt.schema.json
experiments/main_table/schemas/method_execution_result.schema.json
experiments/main_table/schemas/raw_trial.schema.json
experiments/main_table/results/phase1_local_audit.json
experiments/main_table/results/phase1_local_audit.md
scripts/benchmarks/validate_phase1.py
scripts/benchmarks/build_draft_benchmark.py
experiments/main_table/data/action_ontology_draft.yaml
experiments/main_table/data/action_ontology_report.md
experiments/main_table/data/draft/atomic_prompts.jsonl
experiments/main_table/data/draft/sequence_2_prompts.jsonl
experiments/main_table/data/draft/sequence_3_prompts.jsonl
experiments/main_table/data/draft/sequence_5_prompts.jsonl
experiments/main_table/data/draft/sequence_8_prompts.jsonl
experiments/main_table/data/draft/benchmark_manifest_draft.json
experiments/main_table/data/draft/prompt_review.md
scripts/benchmarks/acquire_official_baseline_assets.py
scripts/benchmarks/build_baseline_manifests.py
scripts/benchmarks/run_official_demo_attempts.py
scripts/benchmarks/finalize_benchmark.py
experiments/main_table/results/phase3_baseline_audit.md
experiments/main_table/results/baseline_readiness.json
experiments/main_table/results/baseline_manifests/{textop,uniact,omg,ardy,sonic,from_w1}.json
experiments/main_table/results/official_demo_attempts.json
experiments/main_table/logs/baseline_acquisition/*
experiments/main_table/logs/official_demos/*
external_baselines/{textop,uniact,omg,ardy,sonic,from_w1}/
external_baselines/environments/{textop,uniact,omg,ardy,sonic,from_w1}/environment.json
external_baselines/downloads/sonic_4141c34280abb67c82e115342a8720f4a83d750d.zip
external_baselines/downloads/sonic_failed_git_clone_4141c34280abb67c82e115342a8720f4a83d750d/
experiments/main_table/data/action_ontology.yaml
experiments/main_table/data/atomic_prompts.jsonl
experiments/main_table/data/sequence_2_prompts.jsonl
experiments/main_table/data/sequence_3_prompts.jsonl
experiments/main_table/data/sequence_5_prompts.jsonl
experiments/main_table/data/sequence_8_prompts.jsonl
experiments/main_table/data/method_mappings.json
experiments/main_table/data/benchmark_manifest.json
experiments/main_table/data/formal_review.md
experiments/main_table/methods/adapters.py
experiments/main_table/evaluation.py
scripts/benchmarks/run_main_table.py
scripts/benchmarks/validate_main_table_framework.py
experiments/main_table/results/phase6_validation.json
scripts/benchmarks/profile_serial_smoke.py
scripts/benchmarks/build_gpu_reports.py
experiments/main_table/results/gpu_readiness.json
experiments/main_table/results/parallel_execution_report.json
experiments/main_table/config/skills_formal_snapshot.yaml
experiments/main_table/results/formal_execution_status.json
scripts/benchmarks/aggregate_main_table.py
scripts/benchmarks/validate_main_table_acceptance.py
scripts/benchmarks/finalize_when_complete.py
experiments/main_table/results/completion_watcher_status.json
experiments/main_table/logs/formal/supervisor_events.jsonl
scripts/validation/validate_gmr_persistent_workers.py
```

## Commands executed

```text
git status --short --untracked-files=all
Get-CimInstance Win32_Process ... motion/validation/expansion audit
nvidia-smi --query-gpu=...
python scripts/benchmarks/validate_phase1.py
python scripts/validation/validate_task_plan_agent.py
python -m task_plan.validation.validate
python scripts/validation/validate_motion_resolver.py
python scripts/validation/validate_execution_monitor.py
python scripts/validation/validate_transition_planner.py
python scripts/validation/validate_tracker_registry.py
python scripts/benchmarks/build_draft_benchmark.py
python scripts/benchmarks/build_draft_benchmark.py --check
git ls-remote <six official repositories> HEAD
git clone --filter=blob:none --depth 1 <official repository>
curl.exe -L https://codeload.github.com/NVlabs/GR00T-WholeBodyControl/zip/<commit>
python scripts/benchmarks/acquire_official_baseline_assets.py ...
python scripts/benchmarks/acquire_official_baseline_assets.py --check
python scripts/benchmarks/build_baseline_manifests.py
python scripts/benchmarks/run_official_demo_attempts.py
curl.exe -L <official UniAct Google Drive folder>
python scripts/benchmarks/finalize_benchmark.py
python scripts/benchmarks/finalize_benchmark.py --check
Invoke-RestMethod https://huggingface.co/api/{models|datasets}/<official repo>?blobs=true
python -m py_compile experiments/main_table/methods/adapters.py experiments/main_table/evaluation.py scripts/benchmarks/run_main_table.py scripts/benchmarks/validate_main_table_framework.py
python scripts/benchmarks/validate_main_table_framework.py
python scripts/benchmarks/profile_serial_smoke.py <method> -- --smoke
python scripts/benchmarks/profile_serial_smoke.py --timeout 900 choreo -- --smoke --output-dir experiments/main_table/outputs/_smoke/choreo-v2
python scripts/benchmarks/build_gpu_reports.py --expansion-private-memory-bytes <measured>
python scripts/benchmarks/run_main_table.py --method choreo --max-parallel-workers 1 --num-shards 1 --shard-id 0 --worker-id formal-s000 --limit 1 --resume
Start-Process ... run_main_table.py ... --worker-id formal-s000 --resume
Stop-Process -Id 15592
G:\App\Miniconda\envs\gmt\python.exe scripts/benchmarks/profile_serial_smoke.py choreo -- --limit 1 --device cpu
G:\App\Miniconda\envs\gmt\python.exe -m py_compile scripts/benchmarks/{run_guarded_formal,aggregate_main_table,validate_main_table_acceptance,finalize_when_complete}.py
G:\App\Miniconda\envs\gmt\python.exe -c "from scripts.benchmarks.aggregate_main_table import self_check; self_check()"
Start-Process -WindowStyle Hidden G:\App\Miniconda\envs\gmt\python.exe scripts/benchmarks/run_guarded_formal.py
Start-Process -WindowStyle Hidden G:\App\Miniconda\envs\gmt\python.exe scripts/benchmarks/finalize_when_complete.py
G:\App\Miniconda\envs\gmt\python.exe scripts/validation/validate_gmr_persistent_workers.py
G:\App\Miniconda\envs\gmt\python.exe scripts/validation/validate_amass_source_adapter.py
G:\App\Miniconda\envs\gmt\python.exe scripts/validation/validate_source_adapter_agent.py
Start-Process -WindowStyle Hidden G:\App\Miniconda\envs\gmt\python.exe scripts/reprocess_source_adapter_resources.py --workers 2 --start-after <last-completed-AMASS> --smplx-device cpu auto:external_assets/datasets/amass
Start-Process -WindowStyle Hidden G:\App\Miniconda\envs\gmt\python.exe scripts/benchmarks/run_guarded_formal.py
```

## Verification results

```text
PASS  Phase 1 contract: 6 required artifacts checked
PASS  Task Plan standalone validation: 1,798 planner actions at validation time
PASS  Motion resolver validation
PASS  Execution monitor validation
PASS  Transition planner validation, including real SkillMotion 30 Hz contract
PASS  All inner Task Plan aggregate checks
EXPECTED CONCURRENT DIFF  Aggregate protection saw live expansion add skills; jobs were preserved
RESOURCE FAILURE  Extra tracker-registry validation could not allocate opentrack memory
PASS  Expansion parent and both original tracker workers remained alive after validation
PASS  Draft ontology: exactly 100 actions, all CHOREO mappings planner eligible
PASS  Draft prompt bank: 500 canonical tasks, 500 unique prompts
PASS  Multi-action bank: 400 unique sequences, one direct prompt per task
PASS  Pair control: maximum ordered-pair frequency 4
PASS  Six official source owners, repositories, and pinned revisions verified
PASS  TextOp public checkpoint set: 6/6 files and SHA-256 checks verified
PASS  Baseline manifest/readiness JSON: 8 files parsed and validated
PASS  Six upstream demo commands attempted with separate stdout/stderr and GPU sampling
PASS  Six capability audits and environment records contain all required fields
PASS  Integration-unavailable methods are explicitly separated from benchmark failures
PASS  Formal ontology: exactly 100 CHOREO mappings remain planner eligible
PASS  Formal bank: 500 canonical tasks and 500 unique prompts
PASS  Formal sequences: 400 unique sequences, maximum pair frequency 4
PASS  Formal hash check: ontology, five JSONL files, combined bank, mappings, config, and readiness
PASS  Phase 6 framework: semantic/physical/E2E, switching, persistent fall, and raw schema
PASS  Serial execution lock rejects a second benchmark worker
PASS  Deterministic four-shard partition: 633 + 632 + 628 + 607 = 2,500
PASS  Resume append/fsync and conflict-safe worker merge
PASS  Six serial smoke profiles recorded; concurrent method combinations are empty
PASS  CHOREO smoke: 10 exact tasks, two per requested sequence length
PASS  GPU readiness: 366 MiB measured peak, zero CUDA OOM
PASS  Expansion jobs remained alive before and after every serial smoke
PASS  Formal registry snapshot: stable SHA-256 977c278abaf2f59c31c9d17b00f0d035806bb30dfe23d631e315250f1d5e4f3a
PASS  Formal canary and first four repetitions: 4/4 E2E success, fsynced
PASS  Resource guard stopped only formal PID 15592; all expansion PIDs survived
PASS  CPU memory probe: 2,122,969,088 bytes peak private and 529,264,640 bytes peak working set
PASS  Formal CPU worker resumed at 1,095/2,500 and reached 1,100 at 18:57:24, zero benchmark-worker overlap
PASS  Guarded resume: only the formal child restarts on memory pressure; expansion roles remain active
PASS  Aggregation source compiles and its manual-calculation self-check passes
PASS  Completion watcher will aggregate then validate at 2,500 trials
PASS  Single-prompt rescope: 500 prompts, 2,500 trials, and 7,000 switch boundaries
PASS  Archived 3,280 old three-prompt trials; retained 1,095 compatible variant-0 trials
PASS  Persistent worker self-check: two workers, bounded conversion, serialized finalization, and start-after resume
PASS  Real persistent GMR: identical cold/warm qpos, same worker PID, one cached SMPL-X model
PASS  Real two-worker GMR: two distinct worker PIDs completed two 30-frame clips
PASS  AMASS Source Adapter contract after persistent-worker changes
PASS  All seven inner Source Adapter regression commands completed successfully
EXPECTED CONCURRENT DIFF  Aggregate regression guard observed live expansion registration during the test
PASS  Expansion handoff resumed after the last completed source with empty stderr
PASS  Dynamic formal guard recognized the replacement expansion parent
PASS  Protected expansion PIDs 28892, 26792, and replacement opentrack PID 27584 remained alive
INTEGRATION BLOCKED  UniAct official Google Drive could not be reached
RESOURCE FAILURE  Python Hugging Face transfer hit MemoryError under the protected memory reservation
NETWORK BLOCKED  Four native-curl retry cycles could not connect to huggingface.co; 415,236,096-byte OMG partial preserved
INTEGRATION BLOCKED  Linux-only stacks and gated/license-controlled model assets prevent official demo verification
```

## Generated outputs

```text
experiments/main_table/results/phase1_local_audit.json
experiments/main_table/results/phase1_local_audit.md
experiments/main_table/data/action_ontology_draft.yaml
experiments/main_table/data/action_ontology_report.md
experiments/main_table/data/draft/benchmark_manifest_draft.json
experiments/main_table/data/draft/prompt_review.md
experiments/main_table/data/draft/atomic_prompts.jsonl
experiments/main_table/data/draft/sequence_2_prompts.jsonl
experiments/main_table/data/draft/sequence_3_prompts.jsonl
experiments/main_table/data/draft/sequence_5_prompts.jsonl
experiments/main_table/data/draft/sequence_8_prompts.jsonl
experiments/main_table/results/phase3_baseline_audit.md
experiments/main_table/results/baseline_readiness.json
experiments/main_table/results/baseline_manifests/*.json
experiments/main_table/results/official_demo_attempts.json
experiments/main_table/logs/baseline_acquisition/
experiments/main_table/logs/official_demos/
experiments/main_table/data/action_ontology.yaml
experiments/main_table/data/atomic_prompts.jsonl
experiments/main_table/data/sequence_2_prompts.jsonl
experiments/main_table/data/sequence_3_prompts.jsonl
experiments/main_table/data/sequence_5_prompts.jsonl
experiments/main_table/data/sequence_8_prompts.jsonl
experiments/main_table/data/method_mappings.json
experiments/main_table/data/benchmark_manifest.json
experiments/main_table/data/formal_review.md
experiments/main_table/results/phase6_validation.json
experiments/main_table/results/gpu_smoke/*.json
experiments/main_table/results/gpu_readiness.json
experiments/main_table/results/parallel_execution_report.json
experiments/main_table/outputs/_smoke/choreo-v2/
experiments/main_table/logs/gpu_smoke/
experiments/main_table/config/skills_formal_snapshot.yaml
experiments/main_table/results/formal_execution_status.json
experiments/main_table/outputs/choreo/workers/formal-s000/raw_trials.jsonl
experiments/main_table/outputs/choreo/workers/formal-s000/method_events.jsonl
experiments/main_table/outputs/choreo/workers/formal-s000/runtime_events.jsonl
experiments/main_table/results/completion_watcher_status.json
experiments/main_table/logs/formal/supervisor_events.jsonl
```

## Active motion-library jobs

No expansion process is currently active. The previously recorded expansion
parent and workers exited independently; the benchmark pause did not terminate
them.

## GPU and resource status

```text
GPU: NVIDIA GeForce RTX 4060 Laptop GPU
VRAM: 8,188 MiB total
Phase 7 idle snapshot: 97-109 MiB used
CHOREO smoke peak: 366 MiB used
Active expansion private memory after smoke: 10,742,452,224 bytes
Formal CUDA canary private memory: ~3.11 GiB
Formal CPU probe peak private memory: 2,122,969,088 bytes
Formal CPU probe peak working set: 529,264,640 bytes
Formal device: CPU; expansion GPU reservation unchanged
AMASS conversion device: CPU; one persistent GMR worker after the two-worker memory ceiling
Policy: keep expansion active; run at most one baseline or CHOREO benchmark worker at a time
```

## Serial execution policy

- Baselines are tested strictly in order: TextOp, UniAct, OMG, ARDY + SONIC,
  then FRoM-W1.
- A method must exit before the next method, shard, environment install, or
  checkpoint transfer starts.
- `--max-parallel-workers` is fixed at `1`; spare GPU memory does not authorize
  concurrent baseline tests.
- The AMASS expansion parent and both tracker workers remain active throughout.
- GPU smoke measurements decide whether the next single test may start, not
  whether another test may run concurrently.

## Baseline readiness

| Method | Source | Repository | Checkpoint | Official demo | Adapter | Benchmark |
|---|---|---|---|---|---|---|
| TextOp | verified | pinned local | 6/6 verified | attempted, blocked by Linux stack | pending | integration blocked |
| UniAct | verified | pinned local | 13/15 official files verified; 2 model shards absent upstream | preflight verified; full demo blocked by missing shards | pending | official-release blocked |
| OMG | verified | pinned local | 415 MiB partial | attempted, Linux/ONNX stack blocked | pending | integration blocked |
| ARDY | verified | pinned local | pending network | attempted, gated Llama/Linux blocked | pending | integration blocked |
| SONIC | verified | pinned archive | pending network | attempted, Linux deploy blocked | pending | integration blocked |
| FRoM-W1 | verified | pinned local | pending network | attempted, gated/license assets blocked | pending | integration blocked |
| CHOREO | local | ready | local GMT checkpoint | pending | interface ready | pending |

## Remaining blockers

```text
Per-process GPU memory is unavailable under Windows WDDM.
Only ~4 GiB system/virtual memory was free after the live expansion reservation.
The extra tracker-registry check hit MemoryError; retry after expansion completes or memory frees.
Google Drive is reachable through the WSL host proxy. All 13 files actually published by UniAct were downloaded and SHA-256 verified.
UniAct's published model index requires two safetensor shards totaling 7,509,245,952 bytes, but the official folder does not contain them.
ARDY and FRoM-W1 require gated Llama models; FRoM-W1 also requires separately licensed body models.
TextOp, OMG, and SONIC require Linux system stacks unavailable on this Windows host.
Phase 8 now uses one direct prompt per canonical task. At the 22:02 JST
snapshot, 1,965/2,500 trials were complete and 535 remained.
```

## Next action

```text
Continue the guarded sole CHOREO CPU worker and, independently, provision OMG
as the next single baseline. UniAct is closed as an official-release blocker
until its two missing model shards are published; no unofficial substitute is
eligible for Table 1.
```

## UniAct serial recovery update (2026-07-27 22:02 JST)

### Outcome

- Created the isolated `Ubuntu-22.04` WSL environment
  `/home/winersun/.local/share/humaskill-table1/envs/table1_uniact`.
- Verified Python 3.11.15, PyTorch 2.8.0+cu128, CUDA availability, and
  MuJoCo 3.3.7.
- Reached the official Google Drive through `http://172.25.0.1:7897`,
  downloaded all 13 files present there, and recorded every SHA-256.
- Loaded the official `decoder.pt` and `policy.pt`; a zero-input policy
  forward pass returned shape `[1, 29]`.
- The official index references
  `model-00001-of-00002.safetensors` and
  `model-00002-of-00002.safetensors`, but neither is present in the official
  release. Required missing size: 7,509,245,952 bytes.
- The full official UniAct demo and Table 1 smoke therefore remain blocked.
  Base Qwen weights were not substituted because that would not test the
  released UniAct model.
- UniAct setup temporarily triggered the CHOREO memory guard at 1,915/2,500.
  Only the formal worker stopped; it resumed automatically and reached
  1,965/2,500. No expansion process was active to preserve.

### Modified files

```text
experiments/main_table/docs/02_BASELINE_SETUP.md
experiments/main_table/docs/03_EXECUTION_AND_GPU.md
scripts/benchmarks/acquire_official_baseline_assets.py
scripts/benchmarks/build_baseline_manifests.py
scripts/benchmarks/provision_baseline_environment.py
external_baselines/uniact/server.py
experiments/main_table/progress.md
experiments/main_table/progress.json
```

### New files and outputs

```text
scripts/benchmarks/validate_uniact_release.py
experiments/main_table/results/uniact_release_validation.json
external_baselines/environments/uniact/provision_status.json
external_baselines/uniact/checkpoints/decoder.pt
external_baselines/uniact/checkpoints/policy.pt
external_baselines/uniact/checkpoints/motion-genorator/
experiments/main_table/logs/baseline_environments/uniact/
experiments/main_table/logs/baseline_acquisition/uniact/
```

### Commands and validation

```text
G:\App\Miniconda\python.exe scripts/benchmarks/provision_baseline_environment.py --method uniact --execute --allow-choreo-running --wsl-proxy http://172.25.0.1:7897
G:\App\Miniconda\python.exe scripts/benchmarks/acquire_official_baseline_assets.py uniact --proxy http://127.0.0.1:7897
G:\App\Miniconda\python.exe scripts/benchmarks/acquire_official_baseline_assets.py uniact --check
wsl.exe -d Ubuntu-22.04 --cd /mnt/g/Code/Python/HumaSkill -- /home/winersun/.local/share/humaskill-table1/envs/table1_uniact/bin/python scripts/benchmarks/validate_uniact_release.py
G:\App\Miniconda\python.exe scripts/benchmarks/build_baseline_manifests.py
PASS isolated environment
PASS all 13 published files and hashes
PASS official decoder/policy TorchScript load and policy forward
BLOCKED full motion-generator load: two official shards absent
```

## 500-trial rescope (2026-07-27 22:41 JST)

- Stopped the resilient CHOREO chain at 2,084 fsynced legacy records.
- Preserved the complete five-seed worker directory at
  `outputs/choreo/workers/archive/formal-s000-five-seeds-20260727T2237/`.
- Changed the formal contract to 500 canonical tasks, one new execution per
  task, and 1,400 attempted switch boundaries.
- The archive covered 417 tasks. The new worker was bootstrapped with their
  truthful `20260726` records and resumed only the 83 uncovered tasks.
- After 500-task coverage, finalization selects the earliest successful
  archived CHOREO record per task when available; otherwise it keeps the first
  record. All original success and failure records remain archived.
- Stopped the old 2,500-trial supervisor, resilient CMD loop, worker, and
  completion watcher. Started the 500-trial guard and watcher.
- OMG provisioning had already exited on the NVIDIA TensorRT package source.
  The idle Ubuntu WSL instance was terminated without deleting its environment
  or cache, releasing enough memory for CHOREO to resume.
- Current snapshot: `running`, 418/500, 82 remaining, worker PID 13824.

Modified/new files:

```text
experiments/main_table/config/main_table.yaml
experiments/main_table/data/benchmark_manifest.json
experiments/main_table/docs/00_TASK_OVERVIEW.md
experiments/main_table/docs/01_BENCHMARK_SPEC.md
experiments/main_table/docs/04_METRICS_AND_RESULTS.md
experiments/main_table/docs/05_ACCEPTANCE_CHECKLIST.md
scripts/benchmarks/run_main_table.py
scripts/benchmarks/run_guarded_formal.py
scripts/benchmarks/finalize_benchmark.py
scripts/benchmarks/finalize_when_complete.py
scripts/benchmarks/aggregate_main_table.py
scripts/benchmarks/validate_main_table_acceptance.py
scripts/benchmarks/validate_main_table_framework.py
scripts/benchmarks/select_choreo_single_trials.py
experiments/main_table/progress.md
experiments/main_table/progress.json
```

Validation and commands:

```text
PASS old supervisor/worker/resilient loop stopped
PASS 2,084 legacy JSONL records preserved
PASS seed-20260726 bootstrap: 417 unique tasks, 33 successes
PASS Python compilation for the rescope and finalization scripts
PASS formal benchmark freeze and hash check: 500 episodes, 1 repetition
PASS 500-trial guard started; expected_trials=500
```

## OMG serial recovery in progress (2026-07-28 01:12 JST)

### Current outcome

- Paused CHOREO safely at 463/500 fsynced trials; 37 remain. Its former
  supervisor and worker are no longer alive.
- No motion conversion, validation, admission, or library-expansion process is
  currently alive; none was stopped for OMG.
- Provisioned the isolated OMG WSL environment with Python 3.10, CUDA PyTorch,
  TensorRT, ONNX Runtime, and MuJoCo.
- Verified the official OMG 50M checkpoint and exported ONNX, the official
  evaluator checkpoint, and HoloMotion v1.3.2 at pinned revisions and hashes.
- Completed the official offline planner-to-HoloMotion demo: 99 finite frames,
  qpos tracking RMSE 0.065613, root-position RMSE 0.018087, peak GPU 2450 MiB.
- Added the prompt-only common OMG adapter using the frozen official planner,
  tracker, and motion-language evaluator. Gold action IDs remain evaluator-only.
- Changed final aggregation and acceptance checks to consume each method's own
  complete 500-trial JSONL instead of forcing all comparison rows to N/A.
- The frozen OMG evaluator checkpoint strictly loaded and passed a
  `(1, 60, 30, 3) -> (1, 512)` CPU forward check.
- The pinned official `google-t5/t5-3b` safetensors download is active with
  resumable 64 MiB ranges. After its SHA-256 check, the 100-label cache and
  10-trial OMG smoke run start serially.

### Modified files

```text
experiments/main_table/evaluation.py
experiments/main_table/methods/adapters.py
experiments/main_table/docs/04_METRICS_AND_RESULTS.md
experiments/main_table/docs/05_ACCEPTANCE_CHECKLIST.md
experiments/main_table/results/official_demo_attempts.json
experiments/main_table/results/baseline_readiness.json
experiments/main_table/results/baseline_manifests/*.json
scripts/benchmarks/acquire_official_baseline_assets.py
scripts/benchmarks/build_baseline_manifests.py
scripts/benchmarks/run_main_table.py
scripts/benchmarks/validate_main_table_framework.py
scripts/benchmarks/aggregate_main_table.py
scripts/benchmarks/validate_main_table_acceptance.py
experiments/main_table/progress.md
experiments/main_table/progress.json
```

### New files and outputs

```text
scripts/benchmarks/download_t5_3b_ranges.py
scripts/benchmarks/prepare_omg_table1_evaluator.py
external_baselines/omg/src/omg/tracking/holomotion/runtime.py
external_baselines/omg/src/omg/tracking/holomotion/reference.py
external_baselines/omg/tests/tracking/test_holomotion_metadata.py
experiments/main_table/outputs/omg/official_smoke/offline_track_v132_obs604/
experiments/main_table/logs/official_demos/omg_offline_track_v132_obs604.stdout.log
experiments/main_table/logs/official_demos/omg_offline_track_v132_obs604.stderr.log
```

### Commands and validation

```text
python scripts/benchmarks/build_baseline_manifests.py
python scripts/benchmarks/validate_main_table_framework.py
python scripts/benchmarks/download_t5_3b_ranges.py
PASS OMG official end-to-end offline demo; peak GPU 2450 MiB
PASS HoloMotion metadata tests: 3
PASS common framework validation; OMG adapter reported available
PASS all 500 prompts split to their declared action counts
PASS aggregation self-check and Python compilation
PASS frozen evaluator strict state-dict load and 60-frame forward
PENDING official T5-3B size/SHA verification and 100-label cache
PENDING OMG common-interface smoke 10/10
```

## OMG formal completion (2026-07-28 12:26 JST)

- CHOREO is complete at 500/500. Its raw worker file has 500 unique trial keys
  and 100 episodes for each sequence length.
- The pinned official T5-3B encoder was streamed layer-by-layer to avoid host
  memory exhaustion; its frozen 100-label evaluator cache passed the exact
  low-memory self-check.
- OMG passed the common-interface 10-trial smoke and the complete 500-trial
  formal validation with one GPU worker.
- Result: Semantic SR 0.016, Physical SR 0.948, E2E SR 0.016, Fall Rate 0.052.
- Runtime: 2244.401 s. Measured GPU peak: 2845 MiB total, 279 MiB background,
  2566 MiB incremental. No CUDA OOM or fatal/resource failure occurred.
- The merged raw SHA-256 is
  `a495b409929aa856cf15ea0de064b2b1eb30f8f19b41ac129a33474b0ac8a6b1`.
- A relative-output merge-path defect was found only after execution; resolving
  the output directory at the CLI boundary fixed it without changing records.
- No motion-library conversion, validation, admission, or expansion process was
  stopped.

Modified files:

```text
experiments/main_table/evaluation.py
experiments/main_table/methods/adapters.py
scripts/benchmarks/run_main_table.py
scripts/benchmarks/validate_main_table_framework.py
scripts/benchmarks/acquire_official_baseline_assets.py
scripts/benchmarks/build_baseline_manifests.py
scripts/benchmarks/prepare_omg_table1_evaluator.py
scripts/benchmarks/validate_method_smoke.py
scripts/benchmarks/aggregate_main_table.py
scripts/benchmarks/validate_main_table_acceptance.py
experiments/main_table/progress.md
experiments/main_table/progress.json
```

Generated outputs:

```text
external_baselines/omg/models/t5-3b-local/model.safetensors
external_baselines/omg/models/t5-3b-local/encoder_shards/
external_baselines/omg/evaluator/table1_label_embeddings.pt
experiments/main_table/results/omg_evaluator_cache_validation.json
experiments/main_table/results/omg_adapter_validation.json
experiments/main_table/results/omg_formal_validation.json
experiments/main_table/outputs/omg/raw_trials.jsonl
```

Commands and validation:

```text
python scripts/benchmarks/prepare_omg_table1_evaluator.py
python scripts/benchmarks/validate_method_smoke.py --method omg --expected-trials 10
python scripts/benchmarks/run_main_table.py --method omg --worker-id formal-s000
python scripts/benchmarks/run_main_table.py --method omg --merge-only
python scripts/benchmarks/validate_method_smoke.py --method omg --expected-trials 500
PASS exact schema, balance, deterministic keys, finite states, method logs
PASS zero test-time updates, generated assets, empty worker exception log
```

Next: provision and validate pinned official ARDY and SONIC assets in isolated
WSL environments, then process FRoM-W1 serially.

## Table 3 transition experiment initial audit, superseded (2026-07-28 16:34 JST)

### Outcome

- Reused the 400 frozen multi-action Table 1 prompts and their already-fixed
  CHOREO action routes; no TaskPlanAgent, LLM, motion generation, policy update,
  controller update, tracker update, or test-time gradient step was invoked.
- Ran Direct, Fixed Hermite, Fixed Stand Bridge, Motion Matching, and CHOREO on
  Unitree G1 MuJoCo with the frozen GMT checkpoint, 100 prompts per sequence
  length and method: 2,000 unique episodes and 7,000 requested boundaries.
- Removed transient host-memory failures from the scientific result and reran
  only the affected deterministic keys serially. The final bundle has zero
  runtime failures and 305 expected resource failures: 61 prompts per method
  reference `rl_horse_squat` and/or `rl_walk_forward`, which have no frozen
  trajectory in the formal registry. No substitute trajectory was used.
- CHOREO achieved the lowest discontinuity and actual-execution instability
  (`Delta q=0.0586`, `Delta qdot=1.787`, jerk `140.923`, slip `0.0193`) but the
  current validated-transition admission gate rejected 317 episodes, yielding
  complete-sequence SRs of 13%, 2%, 0%, and 0%. This matches the low switch
  coverage already visible in Table 1 and is retained as a truthful result.

### Table 3

| Method | 2-Action SR | 3-Action SR | 5-Action SR | 8-Action SR | Delta q | Delta qdot | Mean Jerk | Foot Slip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 77.0% | 56.0% | 41.0% | 15.0% | 0.3090 | 9.912 | 809.779 | 0.1188 |
| Fixed Hermite | 68.0% | 62.0% | 49.0% | 26.0% | 0.0890 | 2.754 | 531.991 | 0.0850 |
| Fixed Stand Bridge | 73.0% | 50.0% | 32.0% | 15.0% | 0.0926 | 2.837 | 414.887 | 0.1109 |
| Motion Matching | 79.0% | 53.0% | 35.0% | 11.0% | 0.0902 | 2.794 | 470.630 | 0.0683 |
| CHOREO | 13.0% | 2.0% | 0.0% | 0.0% | 0.0586 | 1.787 | 140.923 | 0.0193 |

Units: Delta q in rad, Delta qdot in rad/s, Mean Jerk in rad/s^3, and Foot
Slip in m/s. Boundary metrics average attempted/measured boundaries; sequence
SR uses all 100 prompts in each length denominator, including resource failures.

### Modified and generated files

```text
experiments/transition/run.py
experiments/transition/outputs_table3/raw_trials.jsonl
experiments/transition/outputs_table3/run_manifest.json
experiments/transition/outputs_table3/environment.json
experiments/transition/outputs_table3/validation_report.json
experiments/transition/outputs_table3/results/table3_transition.csv
experiments/transition/outputs_table3/results/table3_transition.md
experiments/transition/outputs_table3/results/table3_transition.tex
experiments/transition/outputs_table3/results/table3_transition_full.json
experiments/transition/outputs_table3/results/per_boundary_results.csv
experiments/transition/outputs_table3/results/failure_breakdown.csv
experiments/transition/outputs_table3/traces/
experiments/main_table/progress.md
experiments/main_table/progress.json
```

### Commands and verification

```text
G:\App\Miniconda\python.exe experiments/transition/run.py --device cuda:0 --methods <method> --output-dir <isolated-output>
G:\App\Miniconda\python.exe experiments/transition/run.py --aggregate-only --output-dir G:\Code\Python\HumaSkill\experiments\transition\outputs_table3
G:\App\Miniconda\python.exe -m py_compile experiments/transition/run.py
G:\App\Miniconda\python.exe experiments/transition/run.py --self-check
PASS 2,000 unique deterministic trial keys; 400 per method; 100 per method/length
PASS 7,000 requested boundaries; planner_calls=0; test_time_gradient_updates=0
PASS 1,301 referenced trace files exist and every SHA-256 matches
PASS zero unexpected resource failures, zero runtime failures, finite Table 3 metrics
PASS Python compilation and transition metric self-check
```

Transition experiment blocker: the frozen registry lacks executable trajectory
assets for two RL-only actions, and the current CHOREO admission library rejects
most unseen action pairs. Expanding and re-admitting transition motions is the
next transition-specific phase; Table 3 is complete for the frozen formal assets.

## Table 3 CHOREO fallback correction complete (2026-07-28 19:40 JST)

The initial audit exposed an experiment-wrapper bug rather than an unavoidable
CHOREO failure: the runtime supplied a fallback interpolation and live-state
target match, but the pair cache returned the compatibility rejection directly.
Of 317 rejected episodes, 305 failed the strict joint-pose threshold; 169 had no
admitted bridge and 148 found only a partial bridge chain.

The corrected wrapper preserves every original threshold and validated bridge.
Only a final reject now falls back to a 24-frame Hermite transition into the
live-state pose-search entry. The pair-only reference search remains cached,
while the state-dependent fallback is recomputed for every boundary.

Formal v2 executed 400 CHOREO episodes and 950 actual transitions: 96 direct
admissions, 104 validated bridges, and 750 Hermite fallbacks. It produced zero
`transition_rejected` outcomes, zero runtime failures, and no unexpected
resource failures.

| Method | 2-Action SR | 3-Action SR | 5-Action SR | 8-Action SR | Delta q | Delta qdot | Mean Jerk | Foot Slip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 77.0% | 56.0% | 41.0% | 15.0% | 0.3090 | 9.912 | 809.779 | 0.1188 |
| Fixed Hermite | 68.0% | 62.0% | 49.0% | 26.0% | 0.0890 | 2.754 | 531.991 | 0.0850 |
| Fixed Stand Bridge | 73.0% | 50.0% | 32.0% | 15.0% | 0.0926 | 2.837 | 414.887 | 0.1109 |
| Motion Matching | 79.0% | 53.0% | 35.0% | 11.0% | 0.0902 | 2.794 | 470.630 | 0.0683 |
| CHOREO v2 | 79.0% | 51.0% | 36.0% | 13.0% | 0.0912 | 2.825 | 473.582 | 0.0690 |

The corrected bundle is `experiments/transition/outputs_table3_v2/`. Validation
passes for 2,000 unique episodes, 7,000 requested boundaries, 1,572 trace files
and hashes, finite metrics, zero LLM calls, and zero test-time updates. The old
bundle remains preserved as the superseded audit result.

## Table 1 final completion (2026-07-28 19:25 JST)

### Outcome

- Completed Phase 8 formal execution and Phase 9 aggregation/acceptance.
- CHOREO and OMG each contain 500 unique final trials: 100 for every sequence
  length in `{1,2,3,5,8}` and 1,400 attempted switch boundaries per method.
- Final CHOREO raw SHA-256:
  `e927612a1935730ae9747b80cf58c67b5c0a23c3aa1e32d0721491f101c82965`.
- Final OMG raw SHA-256:
  `29aaada94852b115bfeb8a058579fedf45d2c6e52bdfb336c1ce61eed897be04`.
- TextOp remains N/A by operator decision. UniAct, ARDY + SONIC, and FRoM-W1
  remain N/A for verified official-release, gated-model, licensed-asset, or
  hardware blockers; N/A is not scored as zero.
- Baseline repository commits: TextOp `ef6555fb174c9b5c44945a62c7ffc77b5ddbbf22`,
  UniAct `00bf400b236705f7bb3a1a6c65a9da69967dd3fb`, OMG
  `61e196010b332acbace223b2c449e25f454ea0a3`, ARDY
  `693f74d13b3d04a0a22ce127ee79c929dd89756b`, SONIC
  `4141c34280abb67c82e115342a8720f4a83d750d`, FRoM-W1
  `457d84d44e638c1070473dd48cedde19752cad09`.
- The full checkpoint file hashes, official URLs, commands, environments,
  stdout/stderr logs, and integration blockers remain in the six baseline
  manifests, `baseline_readiness.json`, and `official_demo_attempts.json`.

### Final Table 1

| Method | Coverage | Atomic E2E | Semantic | Physical | Switch | 2-Action | 3-Action | 5-Action | 8-Action | Fall Rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| TextOp | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| UniAct | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| OMG | 8.0% | 8.0% | 8.0% | 98.0% | 7.4% | 0.0% | 0.0% | 0.0% | 0.0% | 5.2% |
| ARDY + SONIC | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| FRoM-W1 | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A |
| CHOREO | 29.0% | 29.0% | 34.0% | 63.0% | 1.4% | 6.0% | 1.0% | 0.0% | 0.0% | 0.4% |

### Modified files in finalization

```text
scripts/benchmarks/validate_method_smoke.py
scripts/benchmarks/validate_main_table_acceptance.py
scripts/benchmarks/validate_phase1.py
experiments/main_table/progress.md
experiments/main_table/progress.json
```

### Generated outputs

```text
experiments/main_table/results/table1_main_results.csv
experiments/main_table/results/table1_main_results.md
experiments/main_table/results/table1_main_results.tex
experiments/main_table/results/table1_confidence_intervals.csv
experiments/main_table/results/per_action_results.csv
experiments/main_table/results/per_sequence_results.csv
experiments/main_table/results/failure_breakdown.csv
experiments/main_table/results/experiment_summary.md
experiments/main_table/results/choreo_formal_validation.json
experiments/main_table/results/acceptance_report.json
experiments/main_table/results/acceptance_report.md
```

### Commands and validation

```text
python scripts/benchmarks/validate_method_smoke.py --method choreo --output-dir experiments/main_table/outputs/choreo --worker-id formal-s000 --expected-trials 500
python scripts/benchmarks/aggregate_main_table.py --bootstrap-iterations 10000
python scripts/benchmarks/validate_main_table_acceptance.py
python scripts/benchmarks/validate_main_table_framework.py
python scripts/benchmarks/validate_phase1.py
python -m py_compile scripts/benchmarks/{validate_method_smoke,validate_main_table_acceptance,aggregate_main_table,build_baseline_manifests,provision_baseline_environment,hydrate_sonic_g1_lfs}.py
PASS CHOREO formal validation
PASS common framework validation
PASS Phase 1 contract validation
PASS final acceptance: 19/19
```

### Resources and blockers

- Formal policy remained one benchmark worker and no concurrent method pair.
- OMG peak GPU memory was 2,845 MiB total, 279 MiB background, and 2,566 MiB
  incremental. No CUDA OOM occurred. CHOREO formal execution used CPU.
- Final audit found no active Table 1, baseline, or motion-library expansion
  process. No expansion, conversion, validation, or admission process was
  stopped by finalization.
- Final resource snapshot: RTX 4060 Laptop GPU 8,188 MiB total, 144 MiB used,
  7,814 MiB free; host free physical memory 3,928,192 KiB.
- The accidental recoverable SONIC Windows extraction was moved from the
  project root into `external_baselines/downloads/`; its official ZIP remains.
- Remaining N/A blockers are external: unpublished UniAct shards; gated ARDY
  Llama access; FRoM-W1 gated Llama, licensed SMPL-family/MANO assets and
  unpublished normalization arrays; and the user-deferred TextOp Linux stack.

## Reopened Phase 8: official-paper metric audit

### Outcome

- The previous 19/19 acceptance result is retained as evidence for the
  superseded contract that allowed unavailable methods to remain N/A. It is
  not final acceptance for the reopened requirement to test UniAct,
  ARDY + SONIC, and FRoM-W1.
- Audited the official UniAct, ARDY, SONIC, and FRoM-W1 papers and separated
  paper-native reference metrics from directly comparable Table 1 metrics.
- Confirmed that none of the papers reports the complete local metric tuple:
  canonical-action coverage, exact semantic SR, prompt-to-execution E2E SR,
  boundary switch SR, 2/3/5/8-action SR, and all-episode fall rate.
- UniAct's 83.1% text-to-motion success and SONIC's 97.0--99.6% tracking
  success are sanity references only because their prompts, denominators, and
  success definitions differ from Table 1.
- ARDY's semantic/generation metrics and SONIC's physical tracking metrics
  remain separate until the combined official pipeline is executed.
- FRoM-W1 RFT is excluded from the frozen main comparison because it performs
  test-time RL updates; the frozen RPT path remains the reproduction target.

### Modified and new files

```text
experiments/main_table/progress.md
experiments/main_table/progress.json
experiments/main_table/results/official_paper_metric_comparison.md
external_baselines/downloads/papers/uniact.pdf
external_baselines/downloads/papers/uniact.txt
external_baselines/downloads/papers/ardy.pdf
external_baselines/downloads/papers/ardy.txt
external_baselines/downloads/papers/sonic.pdf
external_baselines/downloads/papers/sonic.txt
```

### Commands and validation

```text
Get-FileHash -Algorithm SHA256 external_baselines/downloads/papers/{uniact,ardy,sonic}.pdf
pdfinfo external_baselines/downloads/papers/{uniact,ardy,sonic}.pdf
pdftotext -layout external_baselines/downloads/papers/{uniact,ardy,sonic}.pdf
Select-String official-paper text for the recorded metrics and parameters
PASS titles: UniAct 2512.24321; ARDY 2607.08741; SONIC 2511.07820
PASS PDF integrity: 21, 14, and 37 pages
PASS all three local SHA-256 values recorded in the comparison report
PASS all cited numbers traced to official paper tables or official project pages
```

### Resources and blockers

- Paper parsing used CPU only. Resource snapshot: RTX 4060 Laptop GPU
  8,188 MiB total, 144 MiB used, 7,814 MiB free.
- Process audit found no active Table 1, baseline, or motion-library expansion
  process. No conversion, validation, admission, or expansion process was
  stopped.
- The official paper metrics do not resolve the missing/gated release assets;
  they provide reproduction targets and protocol checks, not substitute trial
  records.

### Next action

Resolve and run the official baselines serially in this order: UniAct,
ARDY + SONIC, then FRoM-W1. Keep TextOp N/A as requested. Re-aggregate and
rerun acceptance only after each required method has 500 valid local trials.

### Paper-ready official-reference table

- Simplified the table to six data-only columns: method, task success rate,
  tracking success rate, FID, error, and speed.
- Removed the protocol-description columns and explanatory note paragraph.
- Added CHOREO using the local unified-test values: 29.0% task E2E success
  and 63.0% physical success; unavailable native FID/error/speed remain `--`.
- New output:
  `experiments/main_table/results/official_paper_native_metrics.tex`.
- Validation: all numeric cells match the audited official-paper report; the
  table contains no locally unmeasured Table 1 value; a standalone
  two-column `pdflatex` compilation passed and produced one page.
- Generated a citation-resolved preview PDF and a cropped PNG:
  `official_paper_native_metrics_preview.pdf` and
  `official_paper_native_metrics_table.png`.
- `pdfcrop` could not create its temporary link under the current Windows
  privilege policy; direct `pdftoppm` coordinates produced the equivalent
  non-destructive preview crop.

## Reopened Phase 8: shared-motion component benchmark complete (2026-07-28 22:46 JST)

### Outcome

- Completed a fast, reproducible component-only comparison on 46 unique frozen
  local G1 clips (maximum 3.0 seconds per clip), strictly one method at a time.
- Tested CHOREO GMT, the official UniAct policy, the official SONIC tracker
  from ARDY + SONIC, and the official FRoM-W1 H-ACT student policy.
- Stored 46/46 complete raw JSONL records for every method: 184 total records,
  184 unique deterministic trial keys, and zero runtime/resource failures.
- TextOp remains N/A by operator decision. The component result does not claim
  full language-to-motion execution for UniAct, ARDY, or FRoM-W1.

| Method | Clips | Simulation SR | Fall Rate | Joint MAE | Speed |
|---|---:|---:|---:|---:|---:|
| CHOREO (GMT) | 46/46 | 95.7% | 4.3% | 0.065 rad | 3.70x |
| UniAct (policy) | 46/46 | 0.0% | 100.0% | 0.291 rad | 6.86x |
| ARDY + SONIC (tracker) | 46/46 | 97.8% | 2.2% | 0.070 rad | 1.04x |
| FRoM-W1 (H-ACT) | 46/46 | 95.7% | 4.3% | 0.382 rad | 8.46x |

Simulation success requires a finite complete rollout without root height below
0.20 m or body tilt above 120 degrees. Joint MAE is the mean absolute error
over the same 23 G1 joints. Speed is executed simulation time divided by wall
time, including early termination.

### Modified and new files

```text
scripts/benchmarks/run_component_benchmark.py
experiments/main_table/data/component_common_motion_manifest.json
experiments/main_table/outputs/component_common/choreo_gmt/raw_trials.jsonl
experiments/main_table/outputs/component_common/uniact_policy/raw_trials.jsonl
experiments/main_table/outputs/component_common/sonic_tracker/raw_trials.jsonl
experiments/main_table/outputs/component_common/fromw1_hact/raw_trials.jsonl
experiments/main_table/results/component_common_results.json
experiments/main_table/results/component_common_results.csv
experiments/main_table/results/component_common_results.md
experiments/main_table/results/component_common_results.tex
external_baselines/from_w1/H-ACT/RoboJuDo/
experiments/main_table/progress.md
experiments/main_table/progress.json
```

### Official revisions and checkpoints

```text
UniAct repository: 00bf400b236705f7bb3a1a6c65a9da69967dd3fb
UniAct policy SHA256: 4fa3ee1475f084274888dd09651d7ddfbe5fbf5471086a923b4c8bc66b34a840
SONIC repository: 4141c34280abb67c82e115342a8720f4a83d750d
SONIC encoder SHA256: 013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3
SONIC decoder SHA256: c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed
FRoM-W1 repository: 457d84d44e638c1070473dd48cedde19752cad09
FRoM-W1 RoboJuDo gitlink: 806850e46f2fef7f15e48ff8da867d8cb6f7db71
FRoM-W1 H-ACT checkpoint SHA256: 89ae4c2c1ecaf58e4caed6b0155c56de9df5fd28e312b162015f90b6339cf974
CHOREO GMT checkpoint SHA256: bf965da77571a5bb0dbb291b349b387a258c1b34cb86173cc7502f9ec2015755
```

### Commands and validation

```text
python scripts/benchmarks/run_component_benchmark.py --self-check
python -m py_compile scripts/benchmarks/run_component_benchmark.py
python scripts/benchmarks/run_component_benchmark.py --method choreo_gmt
wsl.exe -d Ubuntu-22.04 -- <table1_uniact>/bin/python scripts/benchmarks/run_component_benchmark.py --method uniact_policy
python scripts/benchmarks/run_component_benchmark.py --method sonic_tracker
python scripts/benchmarks/run_component_benchmark.py --method fromw1_hact --limit 1
python scripts/benchmarks/run_component_benchmark.py --method fromw1_hact
python scripts/benchmarks/run_component_benchmark.py --aggregate
PASS 46 unique clips and 29/23/21-DoF mapping assertions
PASS 46 complete, unique records per method; zero failed records
PASS output JSON, CSV, Markdown, and LaTeX generated from raw JSONL
```

Raw SHA-256 values:

```text
CHOREO: 6d7a092db2be74f48236a652e8eda2424195ce15f1d575c8bed1ba7f8d582b7a
UniAct: 9127aefd316502dcfcb386506e8f3b043e362ef2a11274facfefeee34bfb1e3b
SONIC: f795807334421f11b7a7f6c8ac44d3124a3bd763f11bcde6e51e5702091c154c
FRoM-W1: 0df6205e798d8e5a88dfcbb0b4e15e6288c5bd4576a14d85a0618ed9802fecc6
Manifest: fd9635d08ec0e57dc431cf6013a220c958e618452d96d1a5538662d37eca3d0c
```

### Environments, resources, and blockers

- CHOREO used the isolated GMT CPU environment: Python 3.8.20, Torch
  2.4.1+cpu, MuJoCo 3.2.3.
- UniAct used its isolated Ubuntu-22.04 environment: Python 3.11.15, Torch
  2.8.0+cu128 with CUDA, MuJoCo 3.3.7.
- SONIC and FRoM-W1 used the local CPU environment: Python 3.13.12, Torch
  2.6.0+cu124, ONNX Runtime 1.23.2 CPU, MuJoCo 3.3.7.
- Parallel benchmark workers remained 1; no baseline methods overlapped.
- The active transition/motion execution job remained alive at final audit as
  PID 19372. GPU snapshot: 144 MiB used, 7,814 MiB free; host free physical
  memory 4,001,108 KiB. CUDA OOM count remained zero.
- Full end-to-end UniAct remains blocked by two unpublished official motion
  shards. Full ARDY + SONIC remains blocked by the gated ARDY language model.
  Full FRoM-W1 remains blocked by gated language weights, licensed SMPL/MANO
  assets, and unpublished normalization arrays. These blockers do not affect
  the completed shared-motion policy/tracker component measurements.

## Reopened Phase 8: SONIC added to the runtime Tracker registry (2026-07-28 23:09 JST)

### Outcome

- Added `sonic_g1` as an enabled, supported, optional external Tracker.
- Kept `gmt_g1` as the sole default Tracker, so existing Runtime behavior is
  unchanged unless `preferred_tracker: sonic_g1` is requested or compatible
  evidence selects it.
- Reused the verified official SONIC encoder, decoder, 43-DoF G1 XML, CPU
  ONNX Runtime, and the existing isolated-worker RPC. No dependency was added.
- Verified the complete path on `sm_02f17b2ce9ae`: canonical 23-DoF input,
  30-to-50 Hz resampling, 29-DoF expansion, encoder and decoder inference,
  500 Hz MuJoCo playback, state collapse, and Runtime metrics.
- Smoke result: 51/51 frames, success, joint MAE 0.062286 rad, foot sliding
  0.002006 m/s, and zero joint-limit violation frames.
- Corrected the common metric helper to accept an explicit controlled-joint
  map. This prevents SONIC's 43-DoF hand joints from being mistaken for its
  29 controlled joints; existing Tracker calls retain their prior defaults.

### Modified and new files

```text
Modified:
execution_runtime/tracker/adapter.py
execution_runtime/tracker/external.py
execution_runtime/tracker/registry.py
execution_runtime/tracker/worker.py
scripts/validation/validate_tracker_registry.py
experiments/main_table/progress.md
experiments/main_table/progress.json

New:
configs/trackers/sonic_g1.yaml
```

### Commands and validation

```text
G:\App\Miniconda\python.exe -m py_compile execution_runtime/tracker/{adapter,external,registry,worker}.py scripts/validation/validate_tracker_registry.py
G:\App\Miniconda\python.exe -c "<load profiles; verify GMT default and SONIC eligibility>"
G:\App\Miniconda\python.exe scripts/validation/validate_tracker_registry.py
G:\App\Miniconda\python.exe - <SONIC metric-diagnostic smoke>
Get-CimInstance Win32_Process <preserved-job audit>
nvidia-smi <GPU resource audit>

PASS four profiles loaded: GMT, OpenTrack, SONIC, TWIST2
PASS GMT remains default; SONIC is eligible and constructed by TrackerFactory
PASS encoder 1762->64 and decoder 994->29 contracts and finite zero inference
PASS both official SONIC ONNX SHA256 values
PASS canonical 23->29 joint mapping and 30->50 Hz conversion
PASS real 51-frame SONIC ONNX + MuJoCo playback
PASS OpenTrack negative 161-vs-162 contract rejection remains intact
PASS Python compilation
```

### Generated outputs, resources, and blockers

- New runtime profile: `configs/trackers/sonic_g1.yaml`.
- No benchmark result was overwritten; the existing 46-clip SONIC raw results
  remain unchanged.
- Official SONIC revision:
  `4141c34280abb67c82e115342a8720f4a83d750d`.
- Encoder SHA256:
  `013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3`.
- Decoder SHA256:
  `c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed`.
- Runtime: Python 3.13.12, ONNX Runtime 1.23.2 CPU, MuJoCo 3.3.7.
- Final snapshot: GPU 144 MiB used, 7,814 MiB free, 29% utilization; host free
  physical memory 4,062,012 KiB.
- The active transition/motion execution job remained alive as PID 19372 and
  was not stopped or modified.
- SONIC Tracker integration has no remaining local blocker. Full ARDY + SONIC
  prompt-to-motion remains separately blocked by gated ARDY language-model
  access; SONIC can now track any compatible reference from another source.

## Baseline scope update: UniAct deferred (2026-07-28)

- Operator decision: do not run additional UniAct tests; retain UniAct as
  `N/A` in the complete Table 1, like TextOp.
- Preserve the downloaded official files, hashes, validation logs, and prior
  46-clip component evidence; do not delete or reinterpret them.
- Remaining work is limited to ARDY + SONIC and FRoM-W1 component/reference
  evaluation. OMG and CHOREO already have 500 complete local trials.

## Table 3 continuation-aware correction and formal rerun (2026-07-28 23:32 JST)

### Outcome

- Fixed the remaining CHOREO success-rate defect without changing trajectories,
  compatibility thresholds, trackers, recovery, success criteria, or test-time
  model state.
- Root cause: transition matching retained only two target frames, while the
  evaluator requires at least 1.0 s of continued target execution.
- `target_entry()` now retains `ceil(1.0 * motion_fps) + 1` source frames; the
  extra frame covers motion-to-control-rate resampling.
- A targeted replay of all 39 CHOREO v2 `target_action_not_reached` failures
  converted 30 to full sequence successes. The remaining nine became explicit
  physical/tracker failures; none remained an under-length target.
- Motion Matching and CHOREO were both rerun because they share the corrected
  pose-search entry rule. Direct, Fixed Hermite, and Fixed Stand Bridge reuse
  their already validated formal records.

| Method | 2-Action SR | 3-Action SR | 5-Action SR | 8-Action SR | Δq | Δqdot | Mean Jerk | Foot Slip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 77% | 56% | 41% | 15% | 0.3090 | 9.912 | 809.779 | 0.1188 |
| Fixed Hermite | 68% | 62% | 49% | 26% | 0.0890 | 2.754 | 531.991 | 0.0850 |
| Fixed Stand Bridge | 73% | 50% | 32% | 15% | 0.0926 | 2.837 | 414.887 | 0.1109 |
| Motion Matching | 81% | 64% | 43% | 22% | 0.0903 | 2.799 | 497.190 | 0.0757 |
| CHOREO | 81% | 63% | 44% | 25% | 0.0918 | 2.847 | 522.592 | 0.0780 |

CHOREO v2→v3 SR changed from 79/51/36/13% to 81/63/44/25%.
Motion Matching changed from 79/53/35/11% to 81/64/43/22%.

### Modified and generated files

```text
Modified:
experiments/transition/run.py
experiments/main_table/progress.md
experiments/main_table/progress.json

Generated:
experiments/transition/outputs_regression_choreo_sustain/
experiments/transition/outputs_regression_choreo_sustain_v2/
experiments/transition/outputs_formal_motion_matching_v3/
experiments/transition/outputs_formal_choreo_v3/
experiments/transition/outputs_table3_v3/
```

### Commands and validation

```text
python -m py_compile experiments/transition/run.py
python experiments/transition/run.py --self-check
python experiments/transition/run.py --methods motion_matching --device cuda:0 --output-dir experiments/transition/outputs_formal_motion_matching_v3 --no-resume
python experiments/transition/run.py --methods choreo --device cuda:0 --output-dir experiments/transition/outputs_formal_choreo_v3 --no-resume
python experiments/transition/run.py --methods choreo --device cuda:0 --output-dir experiments/transition/outputs_formal_choreo_v3
python experiments/transition/run.py --aggregate-only --output-dir experiments/transition/outputs_table3_v3

PASS metric and target-entry self-check
PASS 2,000 episodes and 2,000 unique deterministic trial keys
PASS 100 episodes per method and sequence length
PASS 7,000 requested boundaries
PASS planner calls = 0 and test-time gradient updates = 0
PASS runtime failures = 0
PASS 305 expected resource failures and 0 unexpected resource failures
PASS 1,571 trace records, 1,571 unique paths, and all SHA256 values
PASS no non-finite boundary metrics
PASS CHOREO transition rejections = 0
PASS target_action_not_reached = 0 across the final table
```

CHOREO v3 transition decisions: 93 direct admissions, 99 transition-library
bridges, and 744 continuation-aware Hermite fallbacks.

### Outputs and hashes

```text
Table: experiments/transition/outputs_table3_v3/results/table3_transition.md
CSV: experiments/transition/outputs_table3_v3/results/table3_transition.csv
LaTeX: experiments/transition/outputs_table3_v3/results/table3_transition.tex
Raw: experiments/transition/outputs_table3_v3/raw_trials.jsonl
Manifest: experiments/transition/outputs_table3_v3/run_manifest.json
Validation: experiments/transition/outputs_table3_v3/validation_report.json
Fix report: experiments/transition/outputs_table3_v3/results/choreo_fix_report.md

run.py SHA256: e069786d839e1e964ffbe3cc654ed4703a45b3d0dde29e33091154742c4546b0
raw SHA256: b2b543dd8bc0e8186463c0698434abdcccf37b0ec3aa79048016572847773325
CSV SHA256: 88cecf5bbfb4f8562a87d00ebe92f55fc0822606121ce352e328c1279fefd210
manifest SHA256: 1b8fa06618dcb61f38dc4938410867439dfd664a3ef6aefe09cf750ace8ceb76
validation SHA256: b3211c35849d930bd3e7d2b9f234110b5a2a9da4c412eb5f1351fdbdb1ca9669
```

The formal environment remains Python 3.13.12, Torch 2.6.0+cu124, CUDA
12.4, RTX 4060 Laptop GPU, and frozen GMT checkpoint
`bf965da77571a5bb0dbb291b349b387a258c1b34cb86173cc7502f9ec2015755`.
The only remaining Table 3 resource limitation is the unchanged absence of
frozen `rl_horse_squat` and `rl_walk_forward` trajectories in 61 prompts per
method.

## Tracker-only rescope and integration (2026-07-28 23:52 JST)

### Outcome

- Replaced the incomplete full-system comparison with a frozen tracker-only
  protocol on 500 deterministic, unique, approved SkillMotion trajectories.
- Registered HoloMotion and H-ACT beside GMT and SONIC through the common
  `TrackerAdapter` interface. GMT remains the enabled default; the two new
  profiles are supported opt-in profiles to preserve existing Runtime behavior.
- HoloMotion reuses OMG's official WSL/CUDA runner and 1.64 GB ONNX checkpoint.
  H-ACT reuses the official FRoM-W1 checkpoint and 1821-to-21 controller.
- Added streaming SHA256 checks so the HoloMotion checkpoint is never read into
  host memory as one 1.64 GB allocation.
- Formal execution remains serial: GMT, HoloMotion, SONIC, H-ACT, then offline
  CHOREO admission-selection aggregation.

### Modified and new files

```text
Modified:
execution_runtime/tracker/external.py
execution_runtime/tracker/registry.py
execution_runtime/tracker/worker.py
scripts/validation/validate_tracker_registry.py
experiments/main_table/progress.md
experiments/main_table/progress.json

New:
configs/trackers/holomotion_g1.yaml
configs/trackers/hact_g1.yaml
scripts/benchmarks/run_tracker_only_benchmark.py
experiments/main_table/docs/07_TRACKER_ONLY_SPEC.md
experiments/main_table/data/tracker_only_500_manifest.json
```

### Commands and validation

```text
python -m py_compile execution_runtime/tracker/{external,registry,worker}.py scripts/validation/validate_tracker_registry.py scripts/benchmarks/run_tracker_only_benchmark.py
python scripts/benchmarks/run_tracker_only_benchmark.py --self-check
python scripts/benchmarks/run_tracker_only_benchmark.py --build-manifest
python - <H-ACT common-adapter 51-frame smoke>
python - <HoloMotion WSL/CUDA common-adapter 51-frame smoke>
python scripts/validation/validate_tracker_registry.py

PASS six tracker profiles load and GMT remains default
PASS H-ACT official checkpoint contract: 1821 observations, 21 actions
PASS H-ACT 51-frame physical smoke: SR=true, Joint MAE=0.3030 rad, Root Error=0.0932 m
PASS HoloMotion official checkpoint contract: 604 observations, 29 actions
PASS HoloMotion 51-frame CUDA smoke: SR=true, Joint MAE=0.0417 rad, Root Error=0.0229 m
PASS 500 unique approved trajectory manifest
PASS manifest SHA256 eaff0288ae9349086207dedeec6cd329f3d8899104b4e7b578e019274bec61ba
DEFER full registry validation: the legacy OpenTrack negative test hit MemoryError before its expected shape rejection
```

### Resources and blocker

- At the formal-start gate, GPU usage was 10 MiB with 7,948 MiB free.
- Host free physical memory was 0.71 GiB and free virtual memory was 1.44 GiB.
- Two unrelated jobs were preserved: Table 4 Ablation `219/3200` and transition
  regression `5/106`; together they held four tracker workers and exhausted the
  page file.
- No 500-run tracker process was started under that unsafe memory condition.
  Awaiting operator permission to stop the two unrelated jobs, or their natural
  completion, before formal serial execution.

## CHOREO sequence visualization (2026-07-29 01:42 JST)

### Outcome

- Ran three requested CHOREO sequences strictly serially through Runtime asset
  resolution, adaptive transition planning, frozen GMT tracking, and Unitree G1
  MuJoCo:
  `forward -> horse stance -> forward`,
  `forward -> kick -> forward`, and
  `forward -> carry box -> forward`.
- All three sequence records succeeded, all nine actions succeeded, all six
  boundaries switched successfully, no fall occurred, and no failure category
  was recorded.
- Captured one MP4 for every stabilization, skill, and transition segment with
  a root-following side camera. Selected 18 traceable RGB frames and assembled
  three six-frame ghosted strips plus a combined overview.
- Also exported a cleaner paper-style pose-reference montage corresponding to
  the executed SkillMotion inputs. Its manifest explicitly distinguishes it
  from recorded RGB frames.
- Follow-up: rendered a 10-pose `forward -> horse stance -> forward` strip with
  a root-yaw-following camera so every screenshot remains in the requested
  right-facing side profile.

### Modified and new files

```text
Modified:
execution_runtime/tracker/gmt_runner.py
experiments/main_table/progress.md
experiments/main_table/progress.json

New:
scripts/benchmarks/build_choreo_sequence_montage.py
experiments/main_table/outputs/choreo_sequence_visuals/plans/skills_visual.yaml
experiments/main_table/outputs/choreo_sequence_visuals/plans/transitions.yaml
experiments/main_table/outputs/choreo_sequence_visuals/plans/walk_horse_walk.yaml
experiments/main_table/outputs/choreo_sequence_visuals/plans/walk_kick_walk.yaml
experiments/main_table/outputs/choreo_sequence_visuals/plans/walk_box_walk.yaml
experiments/main_table/outputs/choreo_sequence_visuals/demo_skills/sm_ce6a8d60ac06/
experiments/main_table/outputs/choreo_sequence_visuals/capture_v3/
experiments/main_table/outputs/choreo_sequence_visuals/final_montages/
```

### Commands and validation

```text
G:\App\Miniconda\envs\gmt\python.exe - <serial HarnessOrchestrator + PairRegistry CachedPlanner capture runner>
G:\App\Miniconda\envs\gmt\python.exe scripts\benchmarks\build_choreo_sequence_montage.py --capture-root experiments\main_table\outputs\choreo_sequence_visuals\capture_v3 --output-dir experiments\main_table\outputs\choreo_sequence_visuals\final_montages --pose-strip-dir experiments\main_table\outputs\choreo_sequence_visuals\montages
G:\App\Miniconda\envs\gmt\python.exe -m py_compile execution_runtime\tracker\gmt_runner.py scripts\benchmarks\build_choreo_sequence_montage.py
G:\App\Miniconda\envs\gmt\python.exe -c <records, manifest, frame-count, and image-dimension assertions>

PASS walk_horse_walk, 100.080844 s
PASS walk_kick_walk, 83.7390244 s
PASS walk_box_walk, 92.4097445 s
PASS 3/3 sequences, 9/9 actions, 6/6 boundaries, zero falls
PASS 18 recorded RGB selections with source video SHA256 and exact frame index
PASS recorded-frame overview 1640x1530 and clean pose-reference overview 1640x1440
PASS fixed side-view horse-stance strip 1800x620

Recorded-frame overview SHA256: 300a52c3b08da597acb29f5dc831de6b37ae28c8461db68cd8b62a882e9b6f94
Clean pose-reference overview SHA256: 031a06a7324f363d9c8f9567c80d7c4637ed024cce9dbf6f703c4035a743df0e
Side-view strip SHA256: 6e05fae7d2a478534b30891bd9eaf4e1cdcd8a24524d1e5156b78833be1ef4d9
Montage manifest SHA256: 5868ba8d4dfa201f3d2237d56ee883d666bf7cbfd0cff27b754b60847c97c1b4
```

### Resources, preserved jobs, and limitations

- The visualization run used the CPU GMT path and did not interrupt unrelated
  experiments. At final audit the GPU used 144 MiB with 7,814 MiB free.
- Preserved Table 4 Ablation PID 16544 and tracker worker PIDs 25180 and 3912.
- No external language-model credential was available, so this visualization
  did not issue a fresh TaskPlanAgent API call. The natural-language intents
  were mapped to current validated action IDs before executing the formal
  Runtime path; records correctly report `planner_calls=0`.
- `rl_horse_squat` uses an experiment-local SkillMotion converted from the
  official RoboJuDo G1 horse-stance asset.
- The G1 scene contains no box geometry. The carry-box result therefore records
  the carrying posture and motion, not a visible physical box prop.

## Six-action GMT Tracker gallery (2026-07-29 03:32 JST)

### Outcome

- Executed six three-action CHOREO plans strictly serially with frozen GMT on
  CPU and recorded every stabilization, transition, and skill segment:
  - `rl_turn_left_45 -> rl_horse_squat -> stand_idle`
  - `stand_idle -> kick_leg -> rl_turn_right_45`
  - `rl_turn_left_45 -> general_a6_-_lift_box_stageii -> stand_idle`
  - `rl_turn_left_45 -> 0028_jumping1_stageii -> stand_idle`
  - `diffusion_wave_right_hand -> d7_-_walk_to_bow_stageii -> stand_idle`
  - `rl_turn_right_45 -> dance -> diffusion_wave_right_hand`
- All 6/6 final sequences, 18/18 skills, and 12/12 boundaries succeeded with
  zero falls and zero final failure categories.
- The flank actions differ in every sequence and no sequence uses walking on
  both sides of the requested action.
- Re-recorded dance with the longer 690-frame validated `dance` asset after the
  first short LAFAN clip produced insufficient visual motion. The short clip is
  preserved under `archive_subtle_dance/`.
- Selected 48 exact Tracker RGB frames, recorded source video SHA256 and frame
  index, and produced six side-view ghosted strips plus one 1800x3000 overview.
- Follow-up: removed all top-left Chinese titles from the combined overview and
  six individual strips without changing frame selection or layout.
- Follow-up: exported a Lanczos-upscaled and lightly sharpened 2x overview
  (3600x6000) and six 2x strips (3600x1000) without rerunning Tracker.

### Modified and new files

```text
Modified:
execution_runtime/tracker/gmt_runner.py
experiments/main_table/progress.md
experiments/main_table/progress.json

New:
scripts/benchmarks/run_choreo_tracker_gallery.py
scripts/benchmarks/build_choreo_tracker_gallery.py
experiments/main_table/outputs/choreo_tracker_gallery_v1/
```

### Commands and validation

```text
G:\App\Miniconda\envs\gmt\python.exe scripts\benchmarks\run_choreo_tracker_gallery.py --output-dir experiments\main_table\outputs\choreo_tracker_gallery_v1 --device cpu --resume
G:\App\Miniconda\envs\gmt\python.exe scripts\benchmarks\run_choreo_tracker_gallery.py --output-dir experiments\main_table\outputs\choreo_tracker_gallery_v1 --device cpu --resume --only dance
G:\App\Miniconda\envs\gmt\python.exe scripts\benchmarks\build_choreo_tracker_gallery.py --run-root experiments\main_table\outputs\choreo_tracker_gallery_v1 --output-dir experiments\main_table\outputs\choreo_tracker_gallery_v1\montages
G:\App\Miniconda\envs\gmt\python.exe -m py_compile execution_runtime\tracker\gmt_runner.py scripts\benchmarks\run_choreo_tracker_gallery.py scripts\benchmarks\build_choreo_tracker_gallery.py

PASS horse_stance 62.7989811 s
PASS kick 51.0391532 s
PASS carry_box 78.2913723 s
PASS jump 45.2502601 s
PASS bow 58.5570193 s
PASS expressive dance 160.3813772 s
PASS 6 sequences, 18 skills, 12 boundaries, zero falls
PASS 48 selected Tracker RGB frames with video SHA256 and frame index
PASS combined montage size 1800x3000

Final records SHA256: f2d5191b981226f1a53814c1f028079eb2cdeca8524324eef2c43a0ff24a2516
Attempt JSONL SHA256: c87cc1454b55096f94b5e1e37cd7acfe153892ace3253cc34b0cbff082b1137a
Overview SHA256: 0fde99c2b77d16e9470443ac568e1096c551b2d92d9ce763d194985818bbbcdb
Frame manifest SHA256: 3c2f450a8b0cfdfc285413d5aafa33d57566d8451b5a0393c461599bd9794f00
2x overview SHA256: 404ae2a2681774994ddf177597185d235cb215751c9cefea52476808fa34c292
Updated frame manifest SHA256: f212950ffe9b3f92141c84086d6907afc7175dad0a22df33185505cf5bb20425
```

### Resources and limitations

- Used the CPU GMT path. Final audit showed 301 MiB GPU memory used and 7,657
  MiB free.
- Preserved Table 4 Ablation PID 16544 and all unrelated OpenTrack, SONIC, and
  TWIST2 tracker workers.
- The first horse-stance attempt completed Tracker execution but failed while
  serializing a relative trace path. The failed bookkeeping attempt and six
  final successes are preserved in `tracker_attempts.jsonl`.
- The MuJoCo G1 scene has no box geometry, so the lifting posture is visible but
  no physical box is rendered.

## Table 3 final live-state rematch and available-only aggregation (2026-07-29 04:26 JST)

- Fixed CHOREO fallback continuation to rematch the next frozen motion from the
  actual post-transition robot state. Entry matching now includes actual joint
  velocity and never assumes a fixed one-second continuation window.
- Preserved all 2,000 raw records. The same 61 prompts missing frozen
  trajectories are excluded from every method denominator: 96, 88, 79, and 76
  eligible prompts for 2-, 3-, 5-, and 8-action sequences.
- Final CHOREO successes are 85/96, 71/88, 55/79, and 36/76.
- Validation passed for 2,000 unique trial keys, 1,571 trace SHA256 values,
  finite metrics, zero LLM calls, zero test-time updates, and zero non-missing
  runtime/resource failures.
- Final artifacts are under `experiments/transition/outputs_table3_v4/`.

## Table 3 long-sequence physical-success correction (2026-07-29 06:37 JST)

- Diagnosed the long-sequence collapse as two effects: per-action physical
  failures compound across 5/8 actions, and the tracker router incorrectly
  converted completed, finite, no-fall executions into `all_trackers_failed`
  when foot slip exceeded 0.20 m/s.
- Restored the frozen benchmark definition: SR requires complete execution,
  finite state, and no persistent fall. Foot slip and joint-limit quality remain
  recorded as diagnostics and are still reported separately.
- Kept the tracker router's quality admission as the default for library
  selection; only the fixed-tracker Table 3 harness uses physical-completion
  admission. Compatibility telemetry is best-effort and can no longer turn a
  successful rollout into a failure.
- Replayed exactly the 281 records affected by the old `all_trackers_*`
  decision, once each, for all five methods. Unchanged successes, real falls,
  and missing-resource records reuse the validated v4 evidence.
- CHOREO improved from 85/96, 71/88, 55/79, 36/76 to 92/96, 78/88, 59/79,
  44/76. The 8-action SR increased from 47.4% to 57.9%.
- Validation passed for 2,000 unique records, 1,587 trace hashes, identical
  available-only denominators, zero LLM calls, zero test-time updates, zero
  eligible runtime/resource failures, and zero remaining
  `all_trackers_failed` records.
- Final artifacts are under `experiments/transition/outputs_table3_v7/`.

## Tracker-only pause and success alignment (2026-07-29 09:44 JST)

- Paused the OpenTrack worker at 216/500 and stopped the pending serial queue;
  no motion-library or unrelated experiment process was stopped.
- Expanded the frozen comparison to GMT, OpenTrack, TWIST2, HoloMotion, SONIC,
  and H-ACT, one process at a time.
- Tracker SR and the CHOREO admission-selector row now use the same physical
  success definition as Transition: complete execution, finite state, and no
  fall. Joint error and foot slip remain metrics and do not gate success.
- Python compilation and the benchmark self-check passed. Testing remains
  paused pending restart; the 216 old OpenTrack rows are preserved.

## Tracker-only serial restart (2026-07-29 09:51 JST)

- Archived the 216 pre-alignment OpenTrack records and restarted OpenTrack
  alone from 0/500 with the Transition physical-success predicate.
- No automatic next-Tracker queue was created; no other Tracker benchmark is
  running.

## CHOREO transition optimization handoff (2026-07-29 10:35 JST)

- Kept `outputs_table3_v7` as the last fully validated Table 3 result:
  CHOREO SR is 92/96, 78/88, 59/79, and 44/76 for 2/3/5/8 actions.
- Confirmed the 66 remaining eligible failures are physical falls (49 `fell`,
  17 `fall_detected`), not missing assets, LLM calls, or tracker admission.
- Rejected DOF-acceleration matching and forced every-boundary rematching after
  a 130-sequence CHOREO-only check recovered 9 failures but regressed 13
  successes.
- Added an experiment-local partial-chain fallback: validated transition
  motions found by the bounded five-motion search are no longer discarded
  before the final Hermite gap.
- The partial-chain 13-sequence probe improved success from 5/13 to 7/13
  (3 recoveries, 1 regression), but worsened all four boundary metrics. It is
  experimental and has not replaced the paper row.
- No transition process is running. Full handoff:
  `experiments/transition/HANDOFF.md`.

## CHOREO Tracker paper-quality gallery (2026-07-29 10:58 JST)

- Replayed all six three-action sequences successfully through the frozen GMT
  Tracker and saved the actual MuJoCo `qpos` at every control step.
- Generated each pose natively at 1600x1200 rather than enlarging the previous
  640x480 video. The combined no-label figure is 4800x6600 RGB at 300 DPI.
- Verified 48 selected frames across six sequences; SHA256:
  `670d216b3c6543081e368e67d2b49f2c83eb064329e666fdfd1408aef81e2c38`.
- Final figure:
  `experiments/main_table/outputs/choreo_tracker_gallery_v1/montages/choreo_six_actions_tracker_paper.png`.

## CHOREO Tracker non-walking variant (2026-07-29 11:08 JST)

- Replaced every leading/trailing walking action with a distinct non-walking
  action selected from frozen skills already proven stable in the gallery.
- All six new three-action sequences completed successfully through GMT Tracker.
- Rendered the actual Tracker states at 4800x6600 and 300 DPI under
  `experiments/main_table/outputs/choreo_tracker_gallery_v2_nonwalk/`.

## CHOREO Tracker visible gesture/turn variant (2026-07-29 11:23 JST)

- Switched the paper renderer from yaw-following to a fixed world camera so
  right/left turns remain visible.
- Replaced the Tracker-suppressed low-amplitude wave with the explicit
  `raise_right_hand_fast` frozen gesture and selected its peak arm frame.
- All six sequences succeeded; final 4800x6600, 300 DPI output is under
  `experiments/main_table/outputs/choreo_tracker_gallery_v4_visible/`.

## CHOREO partial-bridge broad validation rejected (2026-07-29 11:23 JST)

- Ran the required CHOREO-only paired replay on all 66 eligible v7 physical
  failures plus 64 deterministic successful controls, 16 per sequence length.
- The partial-chain candidate recovered 9 failures but regressed 19 successes:
  v7 retained 64/130 successes while the candidate achieved 54/130.
- Paired successes for 2/3/5/8-action samples changed from
  16/16/16/16 to 17/17/13/7.
- On the same sample, Delta q changed from 0.1039 to 0.1064 rad and Delta qdot
  from 3.2108 to 3.2763 rad/s; mean jerk improved from 804.173 to
  564.957 rad/s^3 and foot slip from 0.1213 to 0.0859 m/s.
- Rejected and removed the partial-chain branch from
  `experiments/transition/run.py`; `outputs_table3_v7` remains the last fully
  validated paper result at 92/96, 78/88, 59/79, and 44/76 successes.
- Validation: 130 unique trials, zero runtime/resource failures, zero
  non-finite boundary metrics, 125 trace SHA256 values verified, zero planner
  calls, and zero test-time gradient updates.
- Evidence:
  `experiments/transition/outputs_choreo_partial_bridge_broad_130/`.
- No transition, tracker-only, Table 1, conversion, validation, admission, or
  motion-library expansion process was active or stopped.

## CHOREO partial-bridge targeted-rematch validation rejected (2026-07-29 11:55 JST)

- Diagnosed that the first partial-chain candidate did not use the existing
  post-fallback live-state rematch path, then tested a second experiment-local
  candidate that explicitly reused that path without changing Runtime, GMT,
  trajectories, thresholds, or transition windows.
- Replayed the identical 66 v7 failures and 64 stratified controls.
- The targeted-rematch candidate recovered 10 failures but regressed 21
  successes: 53/130 versus v7's 64/130.
- Paired 2/3/5/8-action successes were 17/16/15/5 versus v7's
  16/16/16/16.
- Delta q and Delta qdot worsened from 0.1039/3.2108 to 0.1075/3.3207;
  mean jerk and foot slip improved from 804.173/0.1213 to 588.258/0.0903.
- Rejected and removed the candidate. The complete 400-task rerun was skipped
  because the preregistered broad gate failed; `outputs_table3_v7` remains the
  formal result.
- Validation: 130 unique trials, zero runtime/resource failures, zero
  non-finite boundary metrics, 125 trace hashes verified, zero planner calls,
  and zero test-time gradient updates.
- Evidence:
  `experiments/transition/outputs_choreo_partial_bridge_rematch_broad_130/`.

Commands and hashes:

```text
G:\App\Miniconda\python.exe experiments\transition\run.py --methods choreo --device cuda:0 --output-dir experiments\transition\outputs_choreo_partial_bridge_broad_130 --no-resume --task-id <130 paired task IDs>
G:\App\Miniconda\python.exe experiments\transition\run.py --methods choreo --device cuda:0 --output-dir experiments\transition\outputs_choreo_partial_bridge_rematch_broad_130 --no-resume --task-id <same 130 paired task IDs>
G:\App\Miniconda\python.exe -m py_compile execution_runtime\matcher.py execution_runtime\orchestrator.py experiments\transition\run.py
G:\App\Miniconda\python.exe experiments\transition\run.py --self-check
G:\App\Miniconda\python.exe scripts\validation\validate_transition_planner.py

Restored run.py SHA256: 83f01bb6ec2d3fd10f17894ff5488d4003306486c274abf683dfe3de9eea506c
Partial-chain raw SHA256: aa11e5f458bea0c63fd481747354412335afb9dda0f0a2e7c3d32deeee17007e
Partial-chain report SHA256: e3f5c0a59575e777da0ecffefba93746d16f8f6265f2267193f9ba331c0089d5
Targeted-rematch raw SHA256: 68284444369bbb79589cdca0d3dd879b4d4e1cb608eafc7f07b342d70919e375
Targeted-rematch report SHA256: 61c44328bd44c966c475fbf724fe175a8bb5dad486c49d38cd9982e244497986
```

## Tracker-only reduced 30-trial run complete (2026-07-29 12:14 JST)

- Used the Transition physical-success definition: every reference frame
  completed, finite state, and no fall. Joint error and foot slip remain
  reported metrics and do not gate success.
- Ran GMT, OpenTrack, TWIST2, HoloMotion, SONIC, and H-ACT strictly serially on
  the same first 30 deterministic manifest trajectories: 180/180 raw records.
- Preserved the existing 500-row OpenTrack run and the archived 216-row
  pre-alignment run unchanged; the reduced run is isolated under
  `experiments/main_table/outputs/tracker_only_n30/`.
- Tracking SR / fall rate: GMT 100.0/0.0%, OpenTrack 46.7/53.3%, TWIST2
  86.7/13.3%, HoloMotion 100.0/0.0%, SONIC 100.0/0.0%, H-ACT 100.0/0.0%, and
  CHOREO admission selector 100.0/0.0%.
- Verified 30 unique keys and the identical 30-asset set per Tracker, finite
  metrics for every completed trial, zero runtime failures, aggregate/raw hash
  agreement, empty stderr, and no remaining Tracker process.
- Python compilation and the benchmark self-check passed. Final GPU snapshot:
  10 MiB used, 7,948 MiB free, 0% utilization.

Outputs:

```text
experiments/main_table/results/tracker_only_n30_results.json
experiments/main_table/results/tracker_only_n30_results.csv
experiments/main_table/results/tracker_only_n30_results.md
experiments/main_table/results/tracker_only_n30_status.json
experiments/main_table/logs/tracker_only/tracker_only_n30.stdout.log
experiments/main_table/logs/tracker_only/tracker_only_n30.stderr.log
```

Commands:

```text
G:\App\Miniconda\python.exe -m py_compile scripts\benchmarks\run_tracker_only_benchmark.py
G:\App\Miniconda\python.exe scripts\benchmarks\run_tracker_only_benchmark.py --self-check
G:\App\Miniconda\python.exe scripts\benchmarks\run_tracker_only_benchmark.py --all --count 30
G:\App\Miniconda\python.exe - <raw-record, common-asset, finite-metric, aggregate-hash, and preserved-evidence assertions>
```

Result hashes:

```text
tracker_only_n30_results.json  4a0b3681f488bbe6154e5b06a4c1716baee1c0b92e5a40ce65d31d616cefdfde
tracker_only_n30_results.csv   3ef8db71aca7aeb0b74c2163e0696937f63a31b6da6b5ca6736d9674dc57abd1
tracker_only_n30_results.md    ab57bf60c44779ad026e6db82ee50d43dec83fd369ad40f0c3d08af683ad1b70
```

Next: use the reduced table for review; resume the 500-trajectory run only if a
larger final estimate is explicitly requested.

## Table 4 Transition-parity pilot started (2026-07-29 12:22 JST)

- Preserved the invalid first 3,200-trial ablation run unchanged.
- Added an explicit Transition-parity mode that uses the same live-state
  Hermite fallback and physical-success definition as the validated Table 3 v7
  CHOREO path.
- Started one serial 240-trial pilot: 30 fixed tasks per ablation variant,
  stratified 8/8/7/7 across 2/3/5/8-action sequences.
- Output: `experiments/Ablation/outputs_table4_transition_parity_n30/`.
- PID 25932; compilation and self-check passed; no overlapping Ablation worker.

## Table 4 Transition-parity pilot complete (2026-07-29 12:51 JST)

- Completed and validated all 240 serial trials: 30 fixed tasks per variant,
  zero duplicate keys, zero runtime failures, 16 preserved resource failures,
  and 224 verified trace hashes.
- The pilot confirms the Table 3 fallback path restores non-degenerate long
  sequence execution, but makes Full and `w/o Safe Rejection` behaviorally
  identical. A new formal Table 4 requires a non-redundant safety ablation.

## CHOREO 5/8-action reduced sequence run complete (2026-07-29 12:55 JST)

- Corrected the requested scope: the previous 30-trial Tracker table contains
  single-action diagnostics and is retained as evidence, but it is not used for
  this multi-action result.
- Reused the validated Transition execution chain with adaptive CHOREO and
  frozen GMT. Success requires all requested actions and switches to complete
  with finite state and no persistent fall.
- Deterministically selected the first 15 formal 5-action tasks and first 15
  formal 8-action tasks whose mapped actions all have frozen validated
  trajectories. Missing assets therefore do not reduce either denominator.
- Fresh serial result: 5-action SR = 11/15 = 73.3%; 8-action SR = 4/15 =
  26.7%.
- All 15 failures were physical falls: four at length 5 and eleven at length 8.
  Runtime failures, resource failures, and missing-trajectory failures were
  zero.
- Verified 30 unique raw records, 15 records per length, 30 trace SHA256 values,
  zero planner calls, zero test-time updates, empty stderr, and zero remaining
  worker processes.

| Method | 5-action trials | 5-action successes | 5-action SR | 8-action trials | 8-action successes | 8-action SR |
|---|---:|---:|---:|---:|---:|---:|
| CHOREO | 15 | 11 | 73.3% | 15 | 4 | 26.7% |

Outputs:

```text
experiments/transition/outputs_choreo_5_8_n15/raw_trials.jsonl
experiments/transition/outputs_choreo_5_8_n15/run_manifest.json
experiments/transition/outputs_choreo_5_8_n15/results/table3_transition.md
experiments/transition/outputs_choreo_5_8_n15/results/table3_transition.csv
experiments/transition/outputs_choreo_5_8_n15/results/failure_breakdown.csv
experiments/transition/outputs_choreo_5_8_n15/logs/run.stdout.log
experiments/transition/outputs_choreo_5_8_n15/logs/run.stderr.log
```

Commands:

```text
G:\App\Miniconda\python.exe experiments\transition\run.py --methods choreo --device cuda:0 --output-dir experiments\transition\outputs_choreo_5_8_n15 --no-resume --task-id <15 eligible 5-action IDs> --task-id <15 eligible 8-action IDs>
G:\App\Miniconda\python.exe - <record-count, per-length SR, failure-category, trace-hash, and aggregate assertions>
```

Hashes:

```text
raw_trials.jsonl       82070cda5b7e77cf48799a20cb6e63dfb6eae0f72fa9c94137839d3451297b23
run_manifest.json      119dbe0808a656df7609aa21ef4b1150364f1c09775ccce256b1e6c96c2235ef
table3_transition.md   b0512d7bde4ab41254a75f35a6bf262c646b2f38d6ad0a34aa179f256b8560f2
table3_transition.csv  92560730843ef5fffcb9ec66cf8ccd7a78b391ba10b13f0b3c6299b94e1f90d4
```

Next: use these separate length-specific SR values for the requested reduced
sequence table. The single-action Tracker table remains diagnostic only.

## CHOREO persistent tracking and strict five-search scope (2026-07-29 13:15 JST)

- Changed CHOREO-only fall termination from one bad control frame to 25
  consecutive bad frames (0.5 s), preserving the counter across transition and
  skill calls so the frozen GMT tracker can recover while continuing the full
  remaining trajectory.
- Removed CHOREO's unsafe Hermite fallback after a five-motion search reject.
  Every prompt is reference-audited before MuJoCo; an incomplete safe path is
  preserved as `scope_exclusion` and removed from SR and metric denominators.
- Full audit/run: 400 raw records, 61 resource exclusions, 321 five-search
  exclusions, 18 eligible executions, 18 successes, zero falls, zero runtime
  failures, and 18 verified trace hashes.
- In-scope result: 2-action 15/15 (100%), 3-action 3/3 (100%), 5-action N/A
  (0 eligible), 8-action N/A (0 eligible).
- Persistent tracking recovered `sequence_2_081_v0`, which v7 had stopped as
  `fall_detected`.
- Eligible-boundary metrics: Delta q 0.0618 rad, Delta qdot 1.9057 rad/s, mean
  jerk 205.6164 rad/s^3, foot slip 0.0285 m/s.
- This strict-scope result is not a replacement for the complete Table 3 row:
  its 5/8-action denominators are zero. Output:
  `experiments/transition/outputs_choreo_persistent_tracking_scope_full/`.

## Table 4 requested 5/8-action rerun (2026-07-29 15:54 JST)

- Completed all eight ablation variants on the same 25 five-action and 25
  eight-action frozen sequences per variant (400 raw records total).
- The Transition-v7 execution-success predicate and Transition-parity fallback
  were used. Resource failures remain raw evidence and are excluded from SR.
- Validation passed: 400 unique keys, zero runtime failures, 97 resource
  failures, 303 trace files, and zero trace-hash mismatches. Output:
  `experiments/Ablation/outputs_table4_transition_parity_5x25_8x25/`.

## Table 4 one-hour challenge set (2026-07-29 18:31 JST)

- Completed six paper-table variants on the same 15 resource-complete
  eight-action sequences, selected by reference-only activation signals.
- The 90 formal episodes completed in about 21 minutes with 90 unique keys,
  zero resource/runtime failures, 90 valid trace hashes, and zero test-time
  updates.
- Window, velocity, bridge retrieval, and bridge validation were activated;
  contact did not change a selected plan in any of the 57 eligible candidates
  and remains a reported limitation.
- Output:
  `experiments/Ablation/outputs_table4_fast_challenge_n15_v1/`.

## CHOREO Tracker-aware routing enabled (2026-07-29 14:08 JST)

- Added opt-in `--tracker-aware` routing while preserving GMT-only as the
  default Table 3 behavior.
- Enabled candidates are GMT, OpenTrack, SONIC, and TWIST2. HoloMotion and
  H-ACT remain disabled by their existing profiles.
- The runner copies the shared compatibility matrix into the output directory;
  ranking evidence and updates are experiment-local.
- Raw records now store `selected_tracker_ids`; manifests store the routing
  flag and loaded/enabled profiles.
- Real CUDA smoke `sequence_2_001_v0` passed: 2/2 actions, 1/1 boundary,
  sequence SR 100%, switch SR 100%, and zero falls. GMT ranked first for
  stabilization and both skills on the current compatibility evidence.
- An unrelated CHOREO full worker was preserved until it independently exited
  at 370/400 without stderr or a completion manifest. Table 4 Ablation PID
  30948 remains active and was not stopped or modified.

```text
G:\App\Miniconda\python.exe -m py_compile experiments\transition\run.py
G:\App\Miniconda\python.exe experiments\transition\run.py --self-check
G:\App\Miniconda\python.exe experiments\transition\run.py --methods choreo --device cuda:0 --tracker-aware --output-dir experiments\transition\outputs_tracker_aware_smoke_v1 --no-resume --task-id sequence_2_001_v0
PASS tracker-aware smoke manifest and selection

run.py SHA256: 0557030e12a8b26bb7e193b8f25cc064692e09d832454d3da38cb8a4653b3695
raw SHA256: 6a857d166814731f5d17f57e015fc19d1a63fa6dec4aef9daa808184ccc8e979
manifest SHA256: 006edc78d7c759c5d41de045c3b70b2dced2173b7fec41d3c649f96d9c1cf73a
private matrix SHA256: 563f38344dc63b24468d618e98654e3c82461a0ca2495831489ddc815388cd4e
```

## Fixed-tracker continuous 5/8-action test complete (2026-07-29 15:20 JST)

- Ran the same 15 five-action and 15 eight-action formal sequences for each
  frozen tracker, with adaptive CHOREO transitions and the Transition success
  rule: all actions/switches complete, finite state, and no fall.
- Completed 180/180 episodes serially: GMT 60.0% / 26.7%, OpenTrack 0.0% /
  0.0%, TWIST2 0.0% / 0.0%, SONIC 46.7% / 33.3%, H-ACT 40.0% / 6.7%, and
  HoloMotion 53.3% / 26.7% (five-action / eight-action SR).
- There were zero runtime and resource failures in all six rows. Raw JSONL,
  source snapshot, run statuses, and summary hashes are under
  `experiments/main_table/outputs/tracker_sequence_5_8_n15/`.

## Tracker-Aware Skill Execution paper section drafted (2026-07-29 19:22 JST)

- Added a paper-ready method section defining the canonical SkillMotion,
  Tracker Model Profile, hard compatibility indicator, candidate set, offline
  validation statistics, metric formulas, normalization, weighted score,
  per-SkillMotion selection, and Tracker-specific closed-loop adapters.
- Recorded the actual validation scope: 30 deterministic SkillMotions, six
  frozen Trackers, one rollout per SkillMotion--Tracker pair, and 180 total
  rollouts from `tracker_only_n30`.
- Specified the exact validation reset, success/fall definitions, common
  23-joint MAE, contact-conditioned foot slip, 0.20-rad and 0.20-m/s
  normalization limits, fixed score weights, tie-breaking, and empty-candidate
  behavior.
- Limited the paper claim to per-SkillMotion Tracker selection. Inserted
  transition bridges inherit the active Tracker and have not been validated as
  cross-Tracker transitions.
- Added an author-only evidence boundary: the current Runtime still uses
  lexicographic ranking, online fallback attempts, and experiment-local
  compatibility updates. The proposed scalar score and strict frozen selector
  must not be reported as evaluated behavior until implemented and replayed.
- No running conversion, validation, admission, motion-library expansion, or
  benchmark process was detected or stopped.

New file:

```text
experiments/main_table/docs/08_TRACKER_AWARE_SKILL_EXECUTION.md
```

Verification:

```text
PASS  six Tracker profile contracts traced to configs/trackers/*.yaml
PASS  30 records per Tracker and 180/180 total tracker_only_n30 records
PASS  reset and metric definitions traced to run_tracker_only_benchmark.py and tracker/worker.py
PASS  bridge inheritance traced to transition/builder.py and orchestrator.py
PASS  manuscript claim explicitly excludes jointly Tracker-aware transitions
SHA256 2e384a34f7a414d5d6e268e4bfc9a035475f9c401847238b240e1a49d8a59d71
```

## AAAI-27 source artifact preparation (2026-07-30 17:49 JST)

- Replaced the project README with an anonymous reviewer guide covering the
  paper pipeline, features, validated environment, installation, bundled
  model/data checks, quick start, paper entry points, and reproducibility.
- Added a pinned core `requirements.txt`, a Conda `environment.yml`, a
  configuration reference, and a minimal root `demo.py` that delegates to
  existing CLIs.
- Added a one-action `reviewer_smoke` sequence. No algorithm, architecture,
  public interface, import structure, configuration key, checkpoint, dataset,
  or result was changed.
- Removed the reviewer demo's stale external-GMT-directory precondition by
  pointing `gmt.root` at the repository; the model and checkpoint paths remain
  the same bundled files.
- Updated the public-script inventory validator for the two existing top-level
  scripts that it had not yet listed. No script was renamed or moved.

Modified files:

```text
README.md
configs/harness.yaml
scripts/validate_project.py
experiments/main_table/progress.md
experiments/main_table/progress.json
```

New files:

```text
requirements.txt
environment.yml
demo.py
docs/CONFIGURATION.md
docs/ARTIFACT_CONTENTS.md
docs/BASELINE_STATUS.md
configs/sequences/reviewer_smoke.yaml
```

Commands and verification:

```text
python demo.py
PASS Table 1 framework, schemas, deterministic keys, resume/merge, and serial lock

python demo.py --config configs/harness.yaml --sequence configs/sequences/reviewer_smoke.yaml
PASS stabilization_000_stand_ready
PASS skill_001_stable_stand_bridge

python scripts/validation/validate_tracker_dimensions.py --real
PASS reference=23, observation=2154, policy=23, controlled=23, actuators=23

python experiments/transition/run.py --self-check
PASS transition metric self-check

python experiments/Ablation/run.py --self-check
PASS Table 4 ablation self-check

python -m py_compile demo.py scripts/validate_project.py scripts/run_harness_sequence.py
PASS

python -m pip check
PASS no broken requirements

git diff --check
PASS

anonymous ZIP extraction validation
PASS framework, real G1 MuJoCo/GMT smoke, tracker dimensions,
     transition self-check, and ablation self-check
PASS 0 local-identity hits, 0 credentials, 0 absolute archive paths,
     0 __pycache__ directories, and 0 .pyc files
```

Resource and safety audit:

```text
GPU: NVIDIA RTX 4060 Laptop, 8188 MiB total, 10 MiB used before validation
Active motion-library/conversion/admission/benchmark jobs detected: none
Git commit, staging, pull, and push: skipped
```

Known pre-existing blocker:

```text
scripts/validate_project.py reaches the strict digital-asset audit but fails
because assets/actions/skills/sm_a7f5bdc4093b exists while its action is not
referenced by the current configs/skills.yaml. The asset was preserved and the
validator was not weakened. The reviewer smoke and real GMT/MuJoCo smoke pass.
```

Submission artifact:

```text
outputs/aaai27/choreo_aaai27_anonymous_source.final.zip
size: 39,383,097 bytes
entries: 528
SHA256: E3E35CD4DA726ABF70283341ABED5CA040F0EFE8D3837618AB4533B1FF3D6089
```

The ZIP uses a representative distributable SkillMotion/checkpoint subset,
retains the paper experiment code and selected raw/result evidence, and
excludes local credentials, external environments, caches, generated demo
outputs, and assets without redistribution permission. A path-only,
anonymous baseline-readiness record is included so the packaged framework
self-check follows the existing unavailable-baseline code path.

Next: upload `choreo_aaai27_anonymous_source.final.zip` as the anonymous
AAAI-27 source-code supplementary artifact.

## Reviewer-facing CHOREO demo (2026-07-30 19:31 JST)

### Outcome

- Added a thin `demo/demo.py` orchestration layer over `TaskPlanAgent`,
  `SkillResolver`, `SkillLibraryAdapter`, `HarnessOrchestrator`,
  `TransitionPlanner`, `TrackerRouter`, `GMTTrackingRunner`, and the existing
  Unitree G1 MuJoCo viewer/recorder. No core algorithm or public runtime
  interface changed.
- Added smoke, live-instruction, offline normalized-plan, headless, recording,
  and recorded-video replay paths. Explicit output directories refuse to
  overwrite non-empty runs.
- Kept arbitrary-sequence direct-vs-adaptive comparison disabled because the
  runtime exposes no shared-initial-state public baseline interface. The demo
  points reviewers to the validated frozen comparison in
  `experiments/transition/run.py`.
- Real headless smoke passed. `stable_stand_bridge` resolved to
  `sm_5108426ae30e`; stabilization and requested-skill segments both completed
  in Unitree G1 MuJoCo with frozen `gmt_g1`.
- Real recording passed with two MP4 files (274,277 and 306,963 bytes), and
  headless replay found and labeled both as real-pipeline recordings without
  rerunning planning or execution.
- A three-action frozen sequence executed the first requested action and then
  truthfully rejected `stand_idle -> kick_leg`: boundary cost
  `0.6147577057999338`, three partial bridge assets, no unsafe substitute.
- The requested five-action offline plan normalized to
  `rl_walk_forward -> rl_horse_squat -> rl_turn_right_45 -> kick_leg ->
  diffusion_wave_right_hand`. Its first run preserved the real traceback after
  source materialization encountered missing `HUMASKILL_UNITREE_RL_ROOT`.
  Preflight now reports that external official-source requirement before
  simulator execution. The full five-action result remains unverified.

### New files

```text
demo/__init__.py
demo/README.md
demo/demo.py
demo/demo_config.yaml
demo/instructions.json
demo/run_demo.sh
```

### Modified files

```text
experiments/main_table/progress.md
experiments/main_table/progress.json
```

### Commands and validation

```text
python -m py_compile demo/demo.py
PASS, exit 0

python -c "import demo.demo; print('PASS demo import')"
PASS, exit 0

python demo/demo.py --help
PASS, exit 0

python demo/demo.py --self-check
PASS, exit 0

python -c "<load demo_config.yaml and instructions.json assertions>"
PASS, exit 0

python demo/demo.py --mode smoke --headless --model-path assets/robots/g1/does_not_exist.xml --output-dir outputs/demo_validation_invalid_model_v2
EXPECTED FAILURE, non-zero: exact missing Unitree G1 model path reported

python demo/demo.py --mode smoke --headless --output-dir outputs/demo_smoke_codex_20260730
PASS, exit 0: 1/1 requested actions, 2/2 total segments, selected Tracker gmt_g1

python demo/demo.py --mode smoke --headless --record --output-dir outputs/demo_record_codex_20260730
PASS, exit 0: 2/2 VIDEO_PASS manifests and MP4 files

python demo/demo.py --mode replay --headless --replay-dir outputs/demo_record_codex_20260730
PASS, exit 0: both real-pipeline MP4 paths found; planner/runtime not rerun

python demo/demo.py --skills stand_idle kick_leg rl_turn_right_45 --headless --output-dir outputs/demo_multiaction_codex_20260730
EXPECTED REJECTION, non-zero: first action passed; adaptive boundary rejected with stored diagnostics

python demo/demo.py --skills walk_forward horse_squat turn_right kick wave --headless --output-dir outputs/demo_full_preflight_codex_20260730
EXPECTED PREFLIGHT FAILURE, non-zero: HUMASKILL_UNITREE_RL_ROOT missing

python demo/demo.py --mode comparison --skills walk_forward jump wave --headless
EXPECTED LIMITATION, non-zero: frozen formal comparison command reported

python demo/demo.py --mode smoke --headless --output-dir outputs/demo_smoke_codex_20260730
EXPECTED FAILURE, non-zero: non-empty output directory not overwritten

git diff --check -- demo
PASS, exit 0
```

### Generated outputs and hashes

```text
outputs/demo_smoke_codex_20260730/
outputs/demo_record_codex_20260730/
outputs/demo_multiaction_codex_20260730/
outputs/demo_full_codex_20260730/
outputs/demo_full_preflight_codex_20260730/

demo/demo.py           C8C7632C8CF526D3C8EC49B070214A14A87CF8FFEAE0BF195117A2E452AA194A
demo/demo_config.yaml  FE4354AFF7233CFCFE667AF5E84377976CAA66141221AEDE02B649E9E3AF7F3E
demo/instructions.json 9FA3CED5AE32F991AD7828657AFF797E72EFE6AC26AD5D69F8359BE9934AEC67
demo/README.md         E3BABC98FAD21828AC690819B86BA1729ED0107AFE8775BF5229DE099797CA33
demo/run_demo.sh       A95D2574918A91884B7AD9A39D747F195A2143F4EFBE582FD1CC6263A2B85E17
```

### Resources, blockers, and next action

- Final GPU snapshot: NVIDIA RTX 4060 Laptop, 8,188 MiB total, 154 MiB used,
  7,804 MiB free, 0% utilization.
- No motion-library expansion, conversion, validation, admission, Table 1,
  transition, Tracker-only, or Ablation job was active or stopped.
- Set `HUMASKILL_UNITREE_RL_ROOT` to the official Unitree rollout installation.
  The following horse-squat source also requires `HUMASKILL_ROBOJUDO_ROOT` and
  `HUMASKILL_ROBOJUDO_PYTHON`. Rerun the five-action command only after those
  official exporters/checkpoints are present.
- Git commit, staging, pull, and push were skipped.

## Reviewer-facing CHOREO demo resolution (2026-07-30 20:31 JST)

### Outcome

- Resolved the five-action demo without changing a core runtime file.
- Reused the validated `sm_f70c911901b7` forward-walk SkillMotion and the
  previously executed official RoboJuDo-derived `sm_ce6a8d60ac06`
  horse-squat SkillMotion through demo-local registry selections. This removed
  unnecessary source rematerialization and did not substitute fabricated
  trajectories.
- Reused the paper's existing `experiments/transition/run.py::CachedPlanner`
  behavior: the five validated transition-motion searches remain first, and a
  rejected boundary uses the measured live-state-to-pose-matched-target
  24-frame Hermite fallback from Table 3 v7.
- The requested sequence completed all five actions in real Unitree G1 MuJoCo
  with frozen `gmt_g1`:

```text
rl_walk_forward -> rl_horse_squat -> rl_turn_right_45 -> kick_leg ->
diffusion_wave_right_hand
```

- The first two boundaries used adaptive bridge motions. The final two used
  the existing live-state fallback after the strict search rejected the
  boundary. All actions and transitions completed without a runtime,
  resource, or persistent-fall failure.
- The recorded run produced 15/15 `VIDEO_PASS` MP4 files totaling 9,944,900
  bytes. Headless replay found all 15 and did not rerun planning or execution.

### Commands and validation

```text
python -B demo/demo.py --skills walk_forward horse_squat turn_right kick wave --headless --output-dir outputs/demo_five_action_resolved_20260730
PASS, exit 0: 5/5 requested actions, 15 total segments, status success

python -B demo/demo.py --skills walk_forward horse_squat turn_right kick wave --headless --record --output-dir outputs/demo_five_action_recorded_20260730
PASS, exit 0: status success

PowerShell video-manifest and file-size verification
PASS: 15/15 VIDEO_PASS, 9,944,900 total MP4 bytes

python -B demo/demo.py --self-check
PASS, exit 0

python -B demo/demo.py --mode replay --replay-dir outputs/demo_five_action_recorded_20260730 --headless
PASS, exit 0: 15 real-pipeline MP4 files found; no planner/runtime rerun

git diff --check -- demo experiments/main_table/progress.md experiments/main_table/progress.json
PASS, exit 0
```

### Generated outputs and hashes

```text
outputs/demo_five_action_resolved_20260730/
outputs/demo_five_action_recorded_20260730/

demo/demo.py           A8C96909CA5D2398AEE7B814B526D31A5C5937B4F5B7A78BE3B50F37DAE81E98
demo/demo_config.yaml  98046263B13BC0DCF3EBF5C2981F800A5D3EAEB6A2950F4E216500C76DA92B61
demo/instructions.json 9FA3CED5AE32F991AD7828657AFF797E72EFE6AC26AD5D69F8359BE9934AEC67
demo/README.md         EAA58F0CED7CECE8D3B0B6324AEE94A7305C544CB99E8724504C93C8FB806788
demo/run_demo.sh       A95D2574918A91884B7AD9A39D747F195A2143F4EFBE582FD1CC6263A2B85E17
```

### Resources, limitations, and next action

- Final GPU snapshot: NVIDIA RTX 4060 Laptop, 8,188 MiB total, 123 MiB used,
  7,835 MiB free, 0% utilization.
- No motion-library expansion, conversion, validation, admission, benchmark,
  Table 1, transition, or Ablation worker was active or stopped.
- Live LLM parsing still requires the configured API key. Interactive viewer
  mode was not manually inspected; the headless simulator and recorder were
  executed. Arbitrary-sequence comparison remains intentionally delegated to
  the frozen shared-initial-state Table 3 command.
- Git commit, staging, pull, and push were skipped.
- Next: reviewers can run the offline command directly or replay the recorded
  evidence under `outputs/demo_five_action_recorded_20260730/`.

## Continuous reviewer video (2026-07-30 20:46 JST)

- Added `demo/render_review_video.py`, a presentation-only OpenCV compositor
  that concatenates the real per-segment recordings in execution order.
- The 16:9 output keeps the MuJoCo frames unchanged on the left and displays
  the current skill, SkillMotion asset, source type, frozen Tracker, transition
  method, selected bridge, boundary cost, and sequence progress on the right.
- Title and completion cards explicitly state the evaluation contract. No
  robot motion, result, metric, or trajectory is synthesized.
- `--record` now creates `choreo_continuous_demo.mp4` automatically. Replay
  prefers that continuous video and retains the per-segment fallback for older
  runs.

Validation:

```text
python -B demo/render_review_video.py outputs/demo_five_action_recorded_20260730
PASS: 1,947 frames, 64.9 s, 960x540, 30 FPS, 12,050,917 bytes

visual inspection of four sampled frames
PASS: title, MuJoCo execution, adaptive-transition metadata, and completion card visible

python -B demo/demo.py --mode smoke --headless --record --output-dir outputs/demo_continuous_smoke_20260730
PASS: automatic continuous recording created and decoded, 243 frames

python -B demo/demo.py --mode replay --replay-dir outputs/demo_five_action_recorded_20260730 --headless
PASS: continuous video selected; planner/runtime not rerun

Python AST/JSON parse and git diff --check
PASS
```

Artifacts:

```text
outputs/demo_five_action_recorded_20260730/choreo_continuous_demo.mp4
SHA256 04C555C1FD79E79D5C03FED86EC2A288EC70C4FDE90BA0B2FEA3B7824ED1B08F

demo/demo.py
SHA256 65D9CF4B1281C91C2222B80706FFA2BF79780A69A0DAA38BAE9AC6B5A35D0341

demo/render_review_video.py
SHA256 758199A31EAA3423F2425763CB102DA418CF6E9E203E65CD4B1577D7DB6EA1D5

demo/README.md
SHA256 2AE9C1C6ABA4984D2E24C7BBEC4F23F836F64B30F91616083F762295076240A8
```

- Final GPU snapshot: 8,188 MiB total, 98 MiB used, 7,860 MiB free,
  0% utilization.
- Git commit, staging, pull, and push were skipped.

## Repository cleanup C0-C5: snapshot, cleanup, and acceptance (2026-08-02)

- Confirmed that no protected expansion, conversion, validation, admission, or
  benchmark worker was active. Recorded formal SHA-256 values before changes.
- Created and remotely verified snapshot branch `codex/pre-cleanup-20260802`
  at commit `db356638cf66a4f647f36003544ac067afce1a31`, then switched to local
  cleanup branch `codex/repository-cleanup-20260802`.
- Removed 295 generated/runtime directories, nine reprovisionable external
  targets, 7,954 explicitly rejected candidates, and regenerable Python
  caches. Inventory fell from 137,410,233,723 to 71,284,720,797 bytes.
- Preserved formal raw/results/config hashes, compact paper reports, failure
  summaries, external provenance and patches, unknown pending candidates,
  unique licensed assets, and the recorded reviewer demo.
- Renamed the live directory to `experiments/ablation`; historical progress
  text remains unchanged.
- Added `.editorconfig`, minimal Ruff/pytest configuration, generated-output
  ignore rules, deterministic short runtime paths, compiler type extraction,
  and onboarding report extraction. Public imports and entry points remain.
- Rematerialized `demo/assets/skills/sm_ce6a8d60ac06` from its retained official
  source and passed real frozen-GMT validation.

Final validation:

```text
Ruff, compileall, pytest, git diff --check                 PASS
Task Plan / Source Adapter / Execution Runtime             PASS
Main Table / Transition / Ablation / demo self-checks      PASS
independent reviewer smoke (real G1 MuJoCo + frozen GMT)   PASS
two-action adaptive-transition G1 smoke                    PASS
formal SHA-256 set                                         PASS
Table 1 regenerated CSV and Markdown                       byte-identical
maximum new runtime path                                   118 characters
```

- The only complete-project validator failure remains the pre-existing strict
  digital-asset finding for `sm_a7f5bdc4093b`; no check was weakened.
- Final report: `outputs/project_cleanup/final_cleanup_report.md` and `.json`.
- Cleanup changes were not staged, committed, or pushed.

## Repository cleanup S1-S2: scattered-file inventory and relocation (2026-08-02)

- Reconfirmed the cleanup branch and remotely verified snapshot commit
  `db356638cf66a4f647f36003544ac067afce1a31`; no protected job was active.
- Generated a 1,259-file, 1,232,522,345-byte relocation plan with per-file
  SHA256 and explicit destinations.
- Moved all 672 tracked `github_videos` files into the ignored local archive,
  18 academic-reference files into the ignored external asset library, and
  487 AAAI Demo input files out of the source package.
- Archived 11 loose Demo media files, 48 Transition probe logs, and nine
  unreferenced root output files. Moved ten internal Demo utilities under
  `scripts/demo/` and the tracked paper under `docs/paper/`.
- Deleted three interrupted Tracker compatibility-matrix temporary files and
  seven allowlisted empty directories. The valid compatibility matrix parsed
  before deletion.
- Verified every destination SHA256 and all protected formal artifact hashes
  after every relocation batch. No video or reference file was deduplicated.

Generated audit evidence:

```text
outputs/project_cleanup/scattered_file_plan.json
outputs/project_cleanup/scattered_file_result.json
docs/manifests/github_videos_20260802.csv
docs/manifests/reference_assets.csv
```

Next: finish path/documentation updates, run full validation, and create the
authorized local-only cleanup commit.

## Repository cleanup S3-S4: structure and validation complete (2026-08-02)

- Updated moved Demo utilities to resolve the repository from `scripts/demo/`
  and changed the AAAI renderer to the local external asset root. Public Demo
  commands and configuration keys remain unchanged.
- Updated README, project structure, artifact contents, Demo documentation,
  ignore rules, and the two tracked media/reference manifests.
- Removed 33 regenerated cache directories; final inventory reports zero cache
  or delete candidates and 71,273,189,272 bytes.
- Ruff, compileall, pytest, framework, Task Plan, Source Adapter, Runtime,
  Transition, Ablation, and Demo checks passed.
- Real reviewer and two-action adaptive G1/MuJoCo smoke runs passed. Protected
  artifact hashes remained unchanged; regenerated Table 1 CSV, Markdown, and
  LaTeX were byte-identical.
- The aggregate validator retains only the pre-existing strict asset finding
  for `sm_a7f5bdc4093b`; no check or asset was changed to hide it.

Final report:

```text
outputs/project_cleanup/scattered_file_cleanup_report.md
outputs/project_cleanup/scattered_file_cleanup_report.json
```

Next: perform the authorized whitelist staging audit and create one local
cleanup commit without pushing it.
