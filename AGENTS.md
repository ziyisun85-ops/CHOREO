# CHOREO Table 1 Working Rules

## Project context

Local project root:

```text
G:\Code\Python\HumaSkill
```

The current task implements and runs:

```text
Table 1: Overall Language-Conditioned Humanoid Capability
```

Compared methods:

```text
TextOp
UniAct
OMG
ARDY + SONIC
FRoM-W1
CHOREO
```

CHOREO uses the existing formal path:

```text
natural-language prompt
→ TaskPlanAgent
→ predicted action_id sequence
→ Runtime asset resolution
→ SkillMotion
→ adaptive transition
→ frozen GMT Tracker
→ Unitree G1 MuJoCo
```

## Persistent constraints

1. Keep all running motion-library expansion, conversion, validation, and admission jobs active.
2. Preserve the behavior of `source_adapter/`, `task_plan/`, `execution_runtime/`, `configs/skills.yaml`, `assets/actions/`, `configs/harness.yaml`, `configs/transitions.yaml`, and `configs/trackers/gmt_g1.yaml`.
3. Add experiment code under `experiments/main_table/`, `scripts/benchmarks/`, and `external_baselines/`.
4. Treat `gold_action_ids` as evaluator-only data. Method adapters receive the natural-language prompt and runtime state.
5. Keep language models, motion generators, policies, controllers, and trackers frozen during evaluation. Test-time gradient updates equal zero.
6. Use official repositories, project pages, checkpoints, and documentation for every baseline.
7. Record repository commit SHA, checkpoint SHA256, environment details, commands, stdout, stderr, and blockers.
8. Keep baseline environments isolated.
9. Maintain one raw JSONL record per episode. Preserve successful and failed trials.
10. Support resume, sharding, worker-local logs, and deterministic trial keys.
11. Separate resource failures from semantic, physical, and runtime failures.
12. Skip git commit, git push, git pull, and git staging.

## Required reading order

```text
experiments/main_table/docs/00_TASK_OVERVIEW.md
experiments/main_table/docs/01_BENCHMARK_SPEC.md
experiments/main_table/docs/02_BASELINE_SETUP.md
experiments/main_table/docs/03_EXECUTION_AND_GPU.md
experiments/main_table/docs/04_METRICS_AND_RESULTS.md
experiments/main_table/docs/05_ACCEPTANCE_CHECKLIST.md
experiments/main_table/docs/06_CODEX_ENTRY_PROMPT.md
experiments/main_table/progress.md
```

## Progress discipline

At the end of each phase, update:

```text
experiments/main_table/progress.md
experiments/main_table/progress.json
```

Record the current phase, completed work, modified files, new files, commands, verification results, generated outputs, resource usage, blockers, and the next phase.
