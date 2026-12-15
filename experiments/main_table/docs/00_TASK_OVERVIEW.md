# Table 1 Task Overview

Status as of 2026-10-10: the benchmark design and final table are complete.
CHOREO and OMG each have 500 accepted raw trials; four methods are N/A.
The phases below describe the original implementation plan, not pending jobs.
See `../results/acceptance_report.json` and `../results/table1_main_results.md`.

## 1. Objective

Build a unified and reproducible benchmark for complete language-conditioned humanoid execution:

```text
natural-language instruction
→ action planning or language-conditioned motion generation
→ executable robot motion
→ Unitree G1 MuJoCo execution
→ semantic, physical, and sequence-level evaluation
```

The final deliverable is:

```text
Table 1: Overall Language-Conditioned Humanoid Capability
```

## 2. Compared methods

```text
TextOp
UniAct
OMG
ARDY + SONIC
FRoM-W1
CHOREO
```

For CHOREO, use the local formal path:

```text
prompt
→ TaskPlanAgent
→ predicted action_id sequence
→ SkillResolver
→ SkillMotion
→ Transition Planner
→ frozen GMT Tracker
→ Unitree G1 MuJoCo
```

## 3. Benchmark scale

| Task type | Canonical tasks | Prompt variants | Repetitions | Episodes per method |
|---|---:|---:|---:|---:|
| Atomic | 100 | 1 | 1 | 100 |
| 2-action | 100 | 1 | 1 | 100 |
| 3-action | 100 | 1 | 1 | 100 |
| 5-action | 100 | 1 | 1 | 100 |
| 8-action | 100 | 1 | 1 | 100 |
| Total | 500 | 500 prompts | 1 | 500 |

Attempted switching boundaries per integrated method:

```text
100 × 1 × 1 × [(2-1) + (3-1) + (5-1) + (8-1)] = 1400
```

## 4. Main phases

### Phase 1: Local system audit

Inspect CHOREO interfaces, runtime outputs, metrics, monitor events, transition diagnostics, and active motion-library expansion jobs.

### Phase 2: Draft benchmark

Create the draft action ontology and 500 draft prompts. Validate counts, uniqueness, semantics, and action ordering.

### Phase 3: Baseline acquisition

Locate official sources, download code and checkpoints, create isolated environments, and run official minimal examples.

### Phase 4: Benchmark finalization

Use verified baseline capability evidence to refine mappings and freeze the formal ontology, prompts, and manifest.

### Phase 5: Adapter and evaluator implementation

Implement the common method interface, CHOREO adapter, available baseline adapters, semantic evaluator, physical evaluator, switching evaluator, and result schema.

### Phase 6: GPU profiling and smoke tests

Measure peak memory, runtime, utilization, and failure behavior. Build the constrained parallel schedule.

### Phase 7: Formal execution

Run 500 episodes for each integrated method with resume and sharding.

### Phase 8: Aggregation

Produce Table 1, confidence intervals, per-action results, per-sequence results, failure breakdown, readiness reports, and the experiment summary.

## 5. Parallel motion-library expansion

The local CHOREO motion library continues expanding while benchmark development proceeds. Maintain active expansion processes and their output flow. Before formal execution, read the latest validated and tracker-audited actions. Each trial stores the action ID and asset ID actually used.

GPU scheduling reserves resources required by active expansion tasks.

## 6. Core fairness rules

All methods share the prompt bank, canonical ontology, seed list, initial-state generation, Unitree G1 MuJoCo evaluation environment, episode budget, semantic definitions, physical definitions, and success thresholds.

Official method code and checkpoints remain method-specific and are documented in each baseline manifest.

`gold_action_ids` stay inside the evaluator and never enter planner, model, runtime, resolver, transition planner, or tracker inputs.
