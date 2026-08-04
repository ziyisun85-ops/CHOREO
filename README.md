# CHOREO: Every Humanoid Skill as a Trajectory

Anonymous AAAI 2027 artifact for **CHOREO: Every Humanoid Skill as a
Trajectory**.

## Overview

CHOREO turns a natural-language instruction and heterogeneous motion sources
into an executable sequence of humanoid skills. Every admitted behavior is
represented as a `SkillMotion`: a validated trajectory with semantic identity,
robot-space motion, boundary features, and tracker evidence.

The system keeps language planning, motion-source conversion, runtime asset
selection, transition planning, and low-level tracking separate:

```text
natural-language instruction
  -> TaskPlanAgent
  -> action_id sequence
  -> Runtime asset resolution
  -> SkillMotion trajectories
  -> adaptive transitions
  -> frozen Tracker
  -> Unitree G1 in MuJoCo
```

`action_id` is the semantic action selected by the planner. `asset_id` is one
immutable motion asset selected by Runtime. Gold action IDs used by the paper
benchmarks are evaluator-only data and are never passed to a method.

## Features

- **SkillMotion representation** for trackable, immutable robot trajectories.
- **Heterogeneous source integration** for Qpos, RL, and diffusion motions.
- **Tracker-aware execution** through frozen tracker profiles and compatibility
  evidence.
- **Adaptive transition planning** using direct continuation, interpolation,
  motion matching, and validated bridge motions.
- **Long-horizon composition** of atomic and multi-action Unitree G1 skills.

## Repository layout

```text
task_plan/                 language instruction -> action_id sequence
source_adapter/            heterogeneous motion -> SkillMotion
execution_runtime/         resolution, transition, tracking, recovery
assets/actions/skills/     admitted SkillMotion assets
assets/robots/g1/          Unitree G1 MuJoCo model
assets/trackers/           frozen tracker checkpoints
configs/                   runtime, source, tracker, and benchmark configs
scripts/                   stable user-facing CLIs
scripts/demo/              internal demo rendering and matrix tools
scripts/validation/        focused contract checks
scripts/benchmarks/        paper experiment entry points
experiments/main_table/    language-conditioned benchmark and Table 1
experiments/transition/    transition comparison and Table 3
experiments/ablation/      ablation study and Table 4
docs/paper/                tracked paper artifact
docs/manifests/            local-only media/reference audit manifests
outputs/                   generated local runs and compact retained evidence
external_assets/           ignored local datasets, references, and demo inputs
external_baselines/        baseline manifests, patches, and environment records
third_party/               ignored optional external runtimes
archive/                   ignored local historical material
```

Stable public scripts remain in their original locations to preserve experiment
commands; internal presentation tools live under `scripts/demo/`. See
[configuration documentation](docs/CONFIGURATION.md) and
[artifact contents](docs/ARTIFACT_CONTENTS.md) for details.

## Environment

The main paper runs were validated with:

| Component | Validated version |
| --- | --- |
| Python | 3.13.12 |
| PyTorch | 2.6.0+cu124 |
| CUDA runtime | 12.4 |
| MuJoCo | 3.3.7 |
| GPU | NVIDIA RTX 4060 Laptop GPU, 8 GB |
| NVIDIA driver | 560.94 |

The architecture checks and GMT CPU path do not require a GPU. Full paper
experiments and CUDA tracker/baseline workers require an NVIDIA GPU with a
PyTorch-compatible CUDA driver. Baselines with incompatible upstream stacks
use the isolated environments recorded under
`external_baselines/environments/`; they are not merged into the core
environment.

## Installation

Create the reviewed core environment:

```bash
conda env create -f environment.yml
conda activate choreo-aaai27
python -m pip check
```

For the CUDA 12.4 build used in the paper, install the matching PyTorch wheel
before running GPU experiments:

```bash
python -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Run all commands from the repository root. No editable package installation is
required.

Optional development checks use the single extra tool listed in
`requirements-dev.txt`:

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check task_plan source_adapter execution_runtime experiments scripts demo demo.py
```

### Model preparation

The artifact contains the Unitree G1 model and the frozen GMT checkpoint at the
paths declared in `configs/trackers/gmt_g1.yaml`. Verify their dimensions and
load the real checkpoint:

```bash
python scripts/validation/validate_tracker_dimensions.py --real
```

External baseline code and checkpoints are method-specific. Their pinned
revisions, availability states, and blockers are summarized in
`docs/BASELINE_STATUS.md`. In the full research workspace, already prepared
baseline assets can be audited with:

```bash
python scripts/benchmarks/acquire_official_baseline_assets.py --check
```

### Dataset and motion preparation

The formal 500-prompt benchmark, ontology, and mappings are already frozen
under `experiments/main_table/data/`. Verify them without regenerating the
benchmark:

```bash
python scripts/benchmarks/finalize_benchmark.py --check
```

The artifact includes representative admitted SkillMotion assets. To inspect
new Qpos, RL, or diffusion inputs without modifying the library:

```bash
python scripts/onboard_motion_assets.py --help
python scripts/onboard_motion_assets.py <motion-file>
```

`--execute` performs conversion and admission and therefore is intentionally
not part of artifact setup.

## Quick start

Run the dependency-light architecture and data-contract check:

```bash
python demo.py
```

Run the bundled Unitree G1 MuJoCo sequence with the frozen GMT tracker:

```bash
python demo.py \
  --config configs/harness.yaml \
  --sequence configs/sequences/reviewer_smoke.yaml
```

Add `--render` for the interactive reference/tracker viewer. The default is
headless and writes runtime evidence under `outputs/`.

New runtime directories use fixed-length trial and segment hashes. Their
manifests retain the original task and action identifiers; benchmark raw JSONL
retains the complete prompt and deterministic trial key. Historical output
directories remain readable.

Natural-language planning uses a live external LLM and is separate from the
offline reviewer demo:

```bash
python scripts/plan_choreo_task.py \
  --text "walk forward and kick" \
  --llm-live \
  --dry-run
```

Set the API key with `ANTHROPIC_API_KEY` or a local ignored
`configs/local_llm_credentials.py`; never place credentials in the artifact.

## Paper experiments

Fast, non-training checks:

```bash
python scripts/benchmarks/validate_main_table_framework.py
python experiments/transition/run.py --self-check
python experiments/ablation/run.py --self-check
```

Minimal smoke runs:

```bash
python scripts/benchmarks/run_main_table.py \
  --method choreo \
  --device cuda:0 \
  --smoke \
  --max-parallel-workers 1 \
  --output-dir experiments/main_table/outputs/reviewer_smoke

python experiments/transition/run.py \
  --methods choreo \
  --device cuda:0 \
  --smoke \
  --output-dir experiments/transition/outputs_reviewer_smoke
```

Formal runs are resumable and append one JSONL record per episode. Preserve the
paper policy of one benchmark worker at a time. Exact protocols, denominators,
failure categories, commands, hashes, and result paths are documented in:

- `experiments/main_table/docs/`
- `experiments/main_table/results/experiment_summary.md`
- `experiments/transition/HANDOFF.md`
- `experiments/ablation/progress.md`

## Validation

```bash
python demo.py
python scripts/validation/validate_tracker_dimensions.py --real
python experiments/transition/run.py --self-check
python experiments/ablation/run.py --self-check
```

The `--real` tracker check loads the bundled model assets. The full development
library audit is `python scripts/validate_project.py`; it intentionally fails
when `assets/actions/skills/` contains a quarantined or unregistered asset
directory, so it is stricter than the reviewer smoke check.

## Reproducibility notes

- Models, motion generators, policies, controllers, and trackers are frozen
  during evaluation; test-time gradient updates are zero.
- `configs/skills.yaml` is the action/source/asset source of truth.
- Raw JSONL preserves successful, failed, runtime, and resource-failure trials.
- Formal runners support deterministic keys, resume, sharding, and worker-local
  logs.
- Downloaded baseline repositories retain their upstream licenses. Do not
  redistribute gated or separately licensed assets.
