# Configuration reference

All paths are resolved from the repository root unless an entry explicitly
states otherwise. The artifact does not add a second configuration layer.

## Runtime configuration

| File | Purpose |
| --- | --- |
| `configs/harness.yaml` | Unitree G1 model/checkpoint paths, Runtime output, timing, fall detection, recovery, transition, and matching settings |
| `configs/skills.yaml` | Canonical action, source, and admitted `asset_id` registry |
| `configs/transitions.yaml` | Transition parameters and admitted bridge motions |
| `configs/sequences/*.yaml` | Ordered `action_id` demo sequences |

`configs/skills.yaml` is the source of truth. Planner output contains
`action_id`; Runtime resolves the concrete `asset_id`. Do not put evaluator
gold labels into these files.

## Tracker profiles

Tracker contracts live under `configs/trackers/`. Each profile records the
robot model, checkpoint, input/output dimensions, joint order, frequency,
normalization, gains, entry/exit conditions, and fallback. GMT remains the
default tracker; other profiles are opt-in.

The bundled reviewer demo reads `configs/trackers/gmt_g1.yaml` and the
`trackers` section of `configs/harness.yaml`. Relative checkpoint and model
paths must remain relative to the repository root.

## Motion sources

| Directory or file | Purpose |
| --- | --- |
| `configs/sources/` | Qpos, RL, and diffusion source definitions |
| `configs/motion_profiles/` | Source motion conventions |
| `configs/retargeting/` | Robot retargeting mappings |
| `configs/generators.yaml` | Registered generation backends |
| `configs/source_onboarding_adapters.yaml` | Source onboarding dispatch |

Source adapters produce a SkillMotion candidate. Only validation and admission
may add it to `assets/actions/skills/` and `configs/skills.yaml`.

## Paper experiments

| File | Purpose |
| --- | --- |
| `experiments/main_table/config/main_table.yaml` | Table 1 methods, seeds, thresholds, execution, and GPU policy |
| `experiments/main_table/config/skills_formal_snapshot.yaml` | Frozen action registry used for the formal run |
| `configs/benchmarks/` | Auxiliary benchmark/source-adapter settings |

Paper runs use frozen models and zero test-time gradient updates. Formal
workers must remain serial and preserve raw JSONL failures.

## Machine-local values

- API secrets belong in environment variables or the ignored
  `configs/local_llm_credentials.py`.
- `configs/local_llm_credentials.py.example` documents supported LLM settings.
- Baseline-specific paths and environments are recorded under
  `external_baselines/environments/`.
- Do not commit credentials, local caches, virtual environments, or generated
  runtime outputs.
