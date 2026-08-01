# Benchmark Specification

## 1. Formal data layout

```text
experiments/main_table/data/
├── draft/
│   ├── atomic_prompts.jsonl
│   ├── sequence_2_prompts.jsonl
│   ├── sequence_3_prompts.jsonl
│   ├── sequence_5_prompts.jsonl
│   ├── sequence_8_prompts.jsonl
│   └── benchmark_manifest_draft.json
├── action_ontology_draft.yaml
├── action_ontology.yaml
├── atomic_prompts.jsonl
├── sequence_2_prompts.jsonl
├── sequence_3_prompts.jsonl
├── sequence_5_prompts.jsonl
├── sequence_8_prompts.jsonl
├── benchmark_manifest.json
└── action_ontology_report.md
```

## 2. Action ontology

The ontology contains exactly 100 semantically distinct atomic actions.

```yaml
canonical_action_id: wave_right_hand
display_name: Wave with the right hand
category: upper_body_gesture
description: Raise and repeatedly move the right hand
minimum_execution_duration_s: 1.0
fall_profile: standing

source_evidence:
  - method: choreo
    source_type: skill_registry
    method_action_id: diffusion_wave_right_hand
    evidence_path: configs/skills.yaml

method_mapping:
  choreo: diffusion_wave_right_hand
  textop: null
  uniact: null
  omg: null
  ardy_sonic: null
  from_w1: null
```

Each entry records a canonical ID, readable name, action category, semantic definition, minimum duration, fall profile, official evidence, and method-specific mapping.

## 3. Ontology construction

Draft construction uses the current CHOREO planner-visible registry. After baseline acquisition, refine the ontology using official code, configuration, released label sets, checkpoint metadata, and project documentation.

Merge semantic duplicates and preserve distinct concepts. Record evidence for every method mapping. A missing mapping represents an unsupported instruction for a successfully integrated method.

## 4. Atomic prompts

Create 100 canonical atomic tasks. Each task has one direct-command prompt:

```text
variant 0: direct command
```

```json
{
  "task_id": "atomic_wave_right_hand_v0",
  "canonical_task_id": "atomic_wave_right_hand",
  "sequence_length": 1,
  "prompt_variant_id": 0,
  "prompt": "Wave with your right hand.",
  "gold_action_ids": ["wave_right_hand"]
}
```

Required counts:

```text
100 canonical atomic tasks
100 atomic prompts
```

## 5. Multi-action prompts

Create 100 canonical sequences for each length in `{2,3,5,8}`. Each canonical sequence has one direct-command prompt.

```json
{
  "task_id": "sequence_5_017_v0",
  "canonical_task_id": "sequence_5_017",
  "sequence_length": 5,
  "prompt_variant_id": 0,
  "prompt": "Walk forward, turn left, crouch down, stand up, and then kick.",
  "gold_action_ids": [
    "walk_forward",
    "turn_left",
    "crouch_down",
    "stand_up",
    "kick"
  ]
}
```

| Length | Canonical tasks | Prompt variants | Unique prompts |
|---:|---:|---:|---:|
| 2 | 100 | 1 | 100 |
| 3 | 100 | 1 | 100 |
| 5 | 100 | 1 | 100 |
| 8 | 100 | 1 | 100 |

## 6. Sequence design rules

Use meaningful orderings and balance categories across the benchmark. Control pair repetition. Cover similar-state boundaries, large-state-change boundaries, static-to-dynamic transitions, dynamic-to-static transitions, low-posture transitions, same-source pairs, and cross-source pairs.

Each canonical task has exactly one prompt and one gold sequence.

## 7. Prompt quality checks

Automated validation covers exact counts, unique IDs, unique prompts, one prompt per canonical task, sequence-length consistency, known canonical IDs, duplicate sequences, pair frequency, category distribution, malformed text, and method-specific API terminology.

Add a manual review report for ambiguous prompts and high-risk action pairs.

## 8. Draft and formal versions

Generate the draft benchmark before baseline acquisition. After readiness audit, finalize the ontology, mappings, wording, unsupported labels, and manifest.

Record SHA256 for the ontology, each JSONL file, the combined prompt bank, the mapping table, and configuration.

## 9. Configuration

Create `experiments/main_table/config/main_table.yaml`:

```yaml
benchmark_name: choreo_language_main_table_v1
benchmark_version: 1

methods:
  - textop
  - uniact
  - omg
  - ardy_sonic
  - from_w1
  - choreo

repetitions: 1
seeds: [20260726, 20260727, 20260728, 20260729, 20260730]
prompt_variants_per_task: 1
sequence_lengths: [1, 2, 3, 5, 8]

thresholds:
  coverage_reliability: 0.6
  prompt_reliability: 0.6
  max_switch_latency_s: 2.0
  target_sustain_s: 1.0
  persistent_fall_frames: 5

execution:
  zero_test_time_adaptation: true
  render: false
  resume: true
  stop_after_failure: true
  save_frame_diagnostics: true

gpu:
  enabled: true
  auto_schedule: true
  max_memory_fraction: 0.8
  preserve_library_expansion_resources: true

robot:
  embodiment: unitree_g1
  simulator: mujoco
  harness_config: configs/harness.yaml
```
