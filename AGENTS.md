# CHOREO Working Rules

## Current engineering and experiment boundaries

Before CHOREO engineering validation or any motion-execution, transition,
ablation, comparison, demo-metric, or paper-result experiment, read `agent.md`
in full. It defines the current engineering scope and experiment boundaries.
The old experiments are archived. The trajectory population for future experiments
is fixed at 3,102 assets in `experiments/TRAJECTORY_SCOPE_3102.md`. Future transition
and multi-Tracker experiments must share the full 400 self-designed sequences
specified below; other new benchmark standards have not been set.
Do not inherit the old 130-task or promotion gates as current engineering
completion criteria. Historical scripts, protocol names and progress entries
are read-only evidence, not authorization for new runs. If another repository
document conflicts with `agent.md`, follow `agent.md` and do not start an
experiment on the conflicting assumptions.

## Project context

Use the current checkout as the project root. The earlier Windows checkout was:

```text
G:\Code\Python\HumaSkill
```

The completed historical benchmark is:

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

Current engineering targets the reusable CHOREO mainline. The archived
single-GMT benchmark used the following path; it does not restrict the current
Tracker interface or make its old experiment contract active:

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

## Fixed transition and multi-Tracker sequences

From 2026-10-31, use the same full set of 400 CHOREO-designed multi-action
sequences for both transition experiments and multi-Tracker experiments.
The sequences combine 100 action types: 100 sequences each of lengths 2, 3, 5,
and 8. Preserve the existing task IDs, prompts, and action order in:

- `experiments/main_table/data/sequence_2_prompts.jsonl`
- `experiments/main_table/data/sequence_3_prompts.jsonl`
- `experiments/main_table/data/sequence_5_prompts.jsonl`
- `experiments/main_table/data/sequence_8_prompts.jsonl`

Readable list: `experiments/main_table/data/archived_transition_action_sequences.md`.
Action definitions: `experiments/main_table/data/action_ontology.yaml`.
Both experiment families and their compared methods must use these same 400
inputs. Do not substitute the old 130-task set or another subset for a complete
result. Preserve failures and missing-resource cases in the records and full
denominator. `gold_action_ids` remain evaluator-only; methods and planners receive
the prompt and normal runtime state.

The 400 semantic sequence tasks and the 3,102 frozen trajectory assets are
different populations. Resolve sequence actions within the fixed asset scope
and record the mapping. Reusing the sequence design does not reactivate old
protocols, thresholds, results, or promotion gates. Specify the remaining run
parameters and acceptance criteria separately before starting a new experiment.

## Persistent constraints

Current normal G1 Runtime Tracker selection requires 29 reference joints and
29 controlled joints. Keep the frozen 23-DOF GMT profile for historical evidence;
exclude it from ordinary automatic and explicit selection. A policy may emit a
different number of actions when its native actuator mapping controls 29 joints.
Do not infer 29-DOF physical compatibility from zero-filled legacy wrists.

1. Keep all running motion-library expansion, conversion, validation, and admission jobs active.
2. Preserve existing data and non-target behavior in `source_adapter/`, `task_plan/`, `execution_runtime/`, `configs/skills.yaml`, `assets/actions/`, `configs/harness.yaml`, `configs/transitions.yaml`, and `configs/trackers/gmt_g1.yaml`. Authorized mainline changes must update connected callers and tests without rewriting historical frozen inputs or results.
3. Keep historical Table 1 code under `experiments/main_table/`, `scripts/benchmarks/`, and `external_baselines/`. Implement current capabilities in their existing mainline modules; do not create an experiment-only implementation or inherit obsolete protocol locations as new requirements.
4. Treat `gold_action_ids` as evaluator-only data. Method adapters receive the natural-language prompt and runtime state.
5. Keep language models, motion generators, policies, controllers, and trackers frozen during evaluation. Test-time gradient updates equal zero.
6. Use official repositories, project pages, checkpoints, and documentation for every baseline.
7. Record repository commit SHA, checkpoint SHA256, environment details, commands, stdout, stderr, and blockers.
8. Keep baseline environments isolated.
9. Maintain one raw JSONL record per episode. Preserve successful and failed trials.
10. Support resume, sharding, worker-local logs, and deterministic trial keys.
11. Separate resource failures from semantic, physical, and runtime failures.
12. Skip git commit, git push, git pull, and git staging.

## Historical Table 1 reading order

Only for an explicit Table 1 audit or reproduction request, after checking
the current boundaries in `agent.md`. Ordinary mainline engineering does not
require the archived benchmark workflow below.

```text
agent.md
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
