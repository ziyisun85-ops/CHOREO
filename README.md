<div align="center">

# CHOREO: From Single Skill to Continuous Humanoid Execution

**Ziyi Sun**<sup>1,4,\*</sup> · **Jingwen Chen**<sup>1,\*</sup> · **Yuxi Wang**<sup>1,†,‡</sup> · **Xiuze Xia**<sup>1,†</sup> · **Long Cheng**<sup>2,3</sup> · **Zhaoxiang Zhang**<sup>2,3</sup> · **Junyu Dong**<sup>1</sup>

<p>
  <sup>1</sup>&nbsp;<picture><source media="(prefers-color-scheme: dark)" srcset="docs/static/logos/ouc_dark.svg"><img src="docs/static/logos/ouc.svg" alt="Ocean University of China" title="Ocean University of China" width="158" align="absmiddle"></picture>&nbsp;&nbsp;&nbsp;&nbsp;
  <sup>2</sup>&nbsp;<picture><source media="(prefers-color-scheme: dark)" srcset="docs/static/logos/ucas_dark.png"><img src="docs/static/logos/ucas.png" alt="University of Chinese Academy of Sciences" title="University of Chinese Academy of Sciences" width="156" align="absmiddle"></picture>&nbsp;&nbsp;&nbsp;&nbsp;
  <sup>3</sup>&nbsp;<picture><source media="(prefers-color-scheme: dark)" srcset="docs/static/logos/casia_dark.png"><img src="docs/static/logos/casia.png" alt="Institute of Automation, CAS" title="Institute of Automation, CAS" width="144" align="absmiddle"></picture>&nbsp;&nbsp;&nbsp;&nbsp;
  <sup>4</sup>&nbsp;<picture><source media="(prefers-color-scheme: dark)" srcset="docs/static/logos/roboparty_dark.svg"><img src="docs/static/logos/roboparty.svg" alt="RoboParty Lab" title="RoboParty Lab" width="158" align="absmiddle"></picture>
</p>

<sup>\*</sup>Equal contribution &nbsp; <sup>†</sup>Corresponding authors &nbsp; <sup>‡</sup>Project leader

[![arXiv](https://img.shields.io/badge/arXiv-2609.22274-b31b1b.svg?logo=arxiv)](https://arxiv.org/abs/2609.22274)
[![Paper PDF](https://img.shields.io/badge/Paper-PDF-red.svg?logo=adobeacrobatreader)](docs/static/CHOREO_arXiv_2609.22274v2.pdf)
[![Project Page](https://img.shields.io/badge/Project-Page-2ea44f.svg?logo=githubpages)](https://ziyisun85-ops.github.io/Project-choreo/)
[![License: MIT (code)](https://img.shields.io/badge/License-MIT%20(code)-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3.11--3.13-3776AB.svg?logo=python&logoColor=white)
![Robot](https://img.shields.io/badge/Robot-Unitree%20G1-black.svg)

<img src="docs/static/images/teaser.png" width="100%" alt="CHOREO teaser">

</div>

> **TL;DR** — Skills validated one at a time fail when chained. CHOREO treats every skill as a
> trajectory any frozen tracker can run, assigns each instruction the most precise of its
> best-validated trackers, and builds every transition from the measured robot state.
> **No retraining.**

> **About this release.** This repository ships the CHOREO code, configurations, frozen
> tracker-assignment evidence, compact per-episode simulation records (`experiments/paper_results/`),
> and 150 public SkillMotion assets. The motion payloads of 2,967 assets (derived from AMASS,
> LAFAN1, the GMT motion library, or restricted/copyleft sources) are withheld for licence reasons
> and must be regenerated from the original datasets. No tracker weights are distributed.
> 580 reported simulation values can be re-computed directly from `experiments/paper_results/`,
> while full simulation re-execution and the real-robot trials require external assets and
> checkpoints. See [Release scope](#release-scope-and-known-limitations) and
> [Reproducibility levels](#reproducibility-levels).

## Highlights (reported in the paper)

| | |
| --- | --- |
| **95.8 %** sequence success on 400 language instructions (2,000 simulated trials) | vs. 84.9 % for the best of eight fixed trackers |
| **+2.8 pp** over always standing between skills | with **42 % shorter** transitions |
| **45 / 45** zero-shot trials on a physical Unitree G1 (§4.6, Tab. S14) | nine five-action instructions; no trial logs or videos in this release |
| **3,102** skills from motion data, RL rollouts, and generative models | one `SkillMotion` format, 8 trackers, 0 gradient updates |

## News

- **2026-11-22** — arXiv v2 released: [2609.22274v2](https://arxiv.org/abs/2609.22274).
- **2026-12-15** — Code, frozen tracker-assignment evidence, exported simulation result records (`experiments/paper_results/`), and the 3,102-skill manifest released.

## Method

<p align="center"><img src="docs/static/images/overview.png" width="95%" alt="CHOREO overview"></p>

1. **SkillMotion library.** Source adapters convert motion data, RL rollouts, and generated motions
   into 30 Hz, 29-joint G1 trajectories with entry/exit windows, foot contacts, semantics, and provenance.
   Every candidate tracker is validated offline on a subset of them (paper: 1,010 assets, 24,240 rollouts).
2. **Language planning.** A frozen LLM maps the instruction to canonical action IDs; the runtime resolves
   each action to a validated asset.
3. **Evidence-guided tracker assignment — Eq. (2).** Keep trackers that succeeded on every asset of the
   instruction, then pick `argmin(−p̂_k, ε̄_k)`: highest pooled validation success, then lowest MPJPE.
   One tracker per instruction; no online updates.
4. **State-aware composition — Eq. (4).** Each boundary starts from the *measured* state and escalates
   only as needed: Hermite (24 frames) → bridge chain (≤ 5 bridges) → standing fallback. The paper run's
   bridge pool had 7 actions (Tab. S2 lists 8; `idle_stand_sway` never had an admitted asset).

## Results (reported in the paper)

All numbers in this section are copied from the paper (simulation, 400 instructions × 5 seeds).
Compact per-episode simulation records are exported in
[`experiments/paper_results/`](experiments/paper_results/README.md) and checked with
`python scripts/tools/recompute_paper_tables.py --check` (580 paper values checked, 0 mismatches;
see `experiments/paper_results/README.md` for coverage and non-reproducible items such as fixed-tracker
MPJPE/velocity error in Tab. 2 and real-robot trials). The Eq. (2) assignment itself is also
re-computed from shipped files (see [Tracker selection](#tracker-selection-eq-2)).

**Tracker assignment** (SSR %, 500 trials per length, 2,000 overall)

| Tracker / assignment | L = 2 | L = 3 | L = 5 | L = 8 | **All** | MPJPE (m) ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SONIC | 91.60 | 90.60 | 82.20 | 69.40 | 83.45 | 0.0278 |
| HoloMotion (best fixed) | 89.20 | 87.00 | 82.00 | 81.20 | 84.85 | 0.0489 |
| Random eligible | 85.69 | 83.21 | 72.67 | 71.46 | 78.26 | 0.0619 |
| Validation success only | 93.60 | 92.49 | 85.49 | 81.07 | 88.17 | 0.0496 |
| **CHOREO (Eq. 2)** | **100.00** | **97.80** | **96.40** | **89.00** | **95.80** | 0.0280 |

**Transition composition** (same tracker per instruction)

| Method | SSR All (%) ↑ | TSR (%) ↑ | FR (%) ↓ |
| --- | ---: | ---: | ---: |
| Direct Concatenation | 83.05 | 99.48 | 15.30 |
| Fixed Hermite | 86.70 | 98.86 | 12.55 |
| Motion Matching | 87.10 | 97.00 | 12.45 |
| Fixed Stand Bridge | 93.05 | 98.95 | 6.20 |
| **CHOREO** | **95.80** | 99.07 | **3.95** |

**Real robot (paper §4.6, Tab. S14).** The paper reports that all 45 zero-shot trials (nine
five-action instructions, five trials each) on a physical Unitree G1 succeed. This release contains
no logs or videos of these trials and no entry point that reproduces them. `deploy/` is a separate
deployment example, not this experiment's pipeline (see [Deployment example](#deployment-example-deploy)).

<details>
<summary>Show the real-robot figure from the paper</summary>
<p align="center"><img src="docs/static/images/real_robot.png" width="90%" alt="Real G1 deployment"></p>
</details>

## Getting started

```bash
git clone https://github.com/ziyisun85-ops/CHOREO.git && cd CHOREO
conda env create -f environment.yml && conda activate choreo   # Python 3.11–3.13 supported

python demo.py                                              # benchmark-harness contracts (CPU, synthetic inputs)
python scripts/tools/reproduce_eq2_assignment.py --check    # Eq. (2): 400/400 frozen assignments
python scripts/tools/recompute_paper_tables.py --check      # 580 reported simulation values from exported records
python -m pytest tests -q                                   # unit tests: 305 passed, 12 skipped
```

These four commands need no downloads. Anything that executes motions needs extra downloads
first (see [Reproducibility levels](#reproducibility-levels)).

## Repository layout

```text
task_plan/                       language instruction -> action_id sequence
source_adapter/                  heterogeneous motion -> SkillMotion
execution_runtime/               resolution, transition, tracking, recovery
assets/actions/skills/           SkillMotion assets (150 with payloads, 2,967 metadata only)
assets/actions/release_manifest.json   release status, source and payload hashes of every asset
assets/robots/g1/                Unitree G1 MuJoCo model (terms: see THIRD_PARTY_LICENSES)
assets/trackers/                 tracker metadata and frozen single-action evidence; no weights
configs/                         runtime, source, tracker, and sequence configs
scripts/                         user-facing CLIs; tools/, benchmarks/, validation/, demo/
experiments/tracker_assignment/  frozen Eq. (2) evidence and copies of the paper run's inputs
experiments/trajectory_scope/    the paper's frozen 3,102-asset scope
experiments/main_table/data/     the 400 sequence prompts and the action ontology
experiments/main_table/, transition/, ablation/   earlier benchmark code and historical records (not the paper's tables)
experiments/paper_results/       exported per-episode simulation records (10 .gz files, 25.8 MB), provenance, and recomputation script
deploy/                          standalone G1 SDK2 deployment example (not the paper's real-robot pipeline)
demo/                            reviewer demo and web UI
docs/                            project page, paper PDF, configuration and tracker docs, licence texts
fig1_assets/                     Figure 1 panels (SVG, PNG, manifest)
tests/                           unit tests
```

`outputs/`, `external/`, `external_assets/`, `external_baselines/`, `third_party/` and `archive/`
appear in configs and scripts, but they are not part of this release (see below). See
[configuration documentation](docs/CONFIGURATION.md) and
[artifact contents](docs/ARTIFACT_CONTENTS.md) for details.

## Release scope and known limitations

This repository is the code and evidence artifact of the paper, not a turnkey execution
environment.

**What ships.** The pipeline source (`task_plan/`, `source_adapter/`, `execution_runtime/`); all
configs, with `configs/skills.yaml` as the action→asset registry; the CLIs and experiment drivers;
the Unitree G1 MuJoCo model; the frozen Eq. (2) evidence and copies of the paper run's
assignment inputs; exported per-episode simulation records (`experiments/paper_results/`) and
`scripts/tools/recompute_paper_tables.py`; the 3,102-asset scope manifest; the 400 sequence prompts
(byte-identical to the hashes in the paper run's manifest); 150 complete SkillMotion assets; and
metadata and validation records for 2,967 more.

**Withheld motion payloads (2,967 assets).** These payloads are derived from datasets or generators whose
licences do not permit public MIT redistribution: AMASS (2,785 assets), LAFAN1 (158 including 2
unverified references), the AMASS-retargeted GMT motion library (15), HY-Motion / derivative (4),
FlowMDM (3), and DDC GPL-3.0 references (2); the LAFAN1-derived demo clip (`demo/assets/skills/sm_ce6a8d60ac06`)
and 9 third-party source audio files are also withheld. Each withheld asset keeps only `metadata.yaml`,
`validation_report.json`, `tracker_audit.json` and `admission_report.json`.

- `assets/actions/release_manifest.json` lists all 3,217 records. Each has its distribution status
  (`public`, `withheld`, `not_in_release`), source, licence basis and the SHA-256 of every withheld
  payload file.
- To rebuild a withheld payload, obtain the original dataset under its own licence and run
  `scripts/tools/regenerate_withheld_assets.py` (see its `--help`), for example
  `python scripts/tools/regenerate_withheld_assets.py --gmt-root <GMT_REPO> --license-basis GMT`
  (or `--lafan1-root`, `--openhe-root`, `--amass-root` / `--gmr-root` / `--smplx-model-root`,
  and `--only <asset_id>` for individual assets). The script
  reports each rebuilt file as `identical`, `equivalent_within_tolerance` or `different`. Without
  the original files it compares summary statistics, so it can miss small differences.
- Rebuilding was tried on 16 assets for this release and compared with the originals. Of the 14
  from the GMT motion library, 13 match within tolerance and `sm_22f9b3815376` (`crouch_down`)
  differs slightly in `qvel`; both LAFAN1 assets tried match. The AMASS recipes are untested, and
  the main one (GMR retargeting, 2,753 assets) is probably not exact. Seven withheld assets have
  no automated recipe.
- Withheld actions remain in `configs/skills.yaml` and in the planner's catalogue, but they cannot
  execute until they are regenerated. All 400 paper sequences use at least one withheld asset, and
  all 7 bridge actions are withheld.

**How the asset counts relate.**

| Count | Meaning |
| ---: | --- |
| 3,102 | The paper's frozen scope, `experiments/trajectory_scope/assets_3102.json`: 2,953 withheld, 49 public, and 100 not in this checkout (the `source_study_20261024_v2` RL and generated clips; none of them is used by the 400 sequences) |
| 3,117 | Asset directories in `assets/actions/skills/`: 2,967 withheld + 150 public. 115 of them are outside the paper scope |
| 3,115 | Assets referenced by `configs/skills.yaml`. The tree's `sm_ec593759be0c` (public, retired wave fixture) and `sm_a7f5bdc4093b` (withheld) are not referenced |
| 3,217 | Records in `release_manifest.json`: the 3,117 in the tree plus the 100 not in this checkout |

32 paper-scope assets have edits made after the scope was frozen. Per the manifest, these touch
bookkeeping files only (`metadata.yaml`, `validation_report.json`, `tracker_audit.json`,
`admission_report.json`); no motion array differs from its hash in `assets_3102.json`. Asset
metadata keeps the provenance paths of the original workspace as recorded.

**No tracker weights.** Each `configs/trackers/<id>.yaml` names its `checkpoint` path and
`checkpoint_sha256`. Obtain each checkpoint from the tracker's official release under its own
terms; for GMT see `assets/trackers/gmt_g1/README.md`. The profiles also declare a
`runtime_python` in an isolated upstream environment, which is not distributed either. Until both
are in place, resource preflight filters every profile out, and `--tracker auto` stops with
`segment 0 has no eligible tracker for category ...`. This is expected, not a defect.
`docs/BASELINE_STATUS.md` records the pinned upstream revisions.

**Not distributed.**

| Omitted | Consequence |
| --- | --- |
| Withheld motion payloads | Regenerate them as above before running any sequence that uses them, including the default stand-ready stabilisation (`stable_stand_bridge`, asset `sm_5108426ae30e`) |
| Tracker checkpoints and runtimes (`external_baselines/`, `external/`, `third_party/`, `assets/trackers/*/`) | No real tracking runs until they are installed at the paths of each profile |
| Frozen run directories (`$CHOREO_OUTPUTS`, default `outputs/`) | The original raw-run analysis scripts under `scripts/tools/` have nothing to read. Compact per-episode records are exported in `experiments/paper_results/` and verified with `python scripts/tools/recompute_paper_tables.py --check` (580 values, 0 mismatches; see `experiments/paper_results/README.md` for non-exported runs) |
| LLM planner outputs for the 400 instructions | The paper's statement that the planner recovers all 400 action sequences cannot be checked from this release |
| `archive/`, `external_assets/` | Local research-workspace material; never part of the artifact |

**The 23-DOF GMT policy is inspection-only.** The main runtime enforces a 29-joint requirement and
rejects it with `tracker gmt_g1 must reference and control 29 joints`. It is not one of the eight
Eq. (2) trackers. Do not use it as a fallback to make `--tracker auto` succeed.

### Deployment example (`deploy/`)

`deploy/` is a standalone Unitree G1 SDK2 deployment example. It is not the paper's §4.6 /
Tab. S14 real-robot pipeline.

- `deploy run` replays a reference timeline that is fixed before control starts. Transitions must
  already be in the prepared bundle; it rejects unplanned seams. It applies one global yaw alignment
  and an entry-posture check, and it does not build transitions from the robot's measured state.
- It allows per-segment tracker changes along explicitly listed routes. The paper uses one tracker
  per instruction.
- It has live adapters only for `gmt_g1` and `sonic_g1`. Eq. (2) assigns MimicLite or HoloMotion to
  7 of the 9 Tab. S14 instructions (frozen group-0 assignment), and `deploy/` cannot run either.
- No real-robot trial logs ship. The 45/45 result is reported in the paper and cannot be reproduced
  from this release. See `deploy/README.md`.

## Reproducibility levels

"Tested" means the command was run on this release tree (Python 3.13.12, CPU, 2026-12-15).
"Described" means the steps are documented here but were not run for this release.

| Level | What | Needs | Status |
| --- | --- | --- | --- |
| **(a) Clean clone, no downloads** | `python demo.py` (benchmark-harness contracts on synthetic inputs); `reproduce_eq2_assignment.py --check` (400/400; split 302/79/18/1); `recompute_paper_tables.py --check` (580 paper values from `experiments/paper_results/`); `python -m pytest tests -q`; `validate_tracker_dimensions.py`; `run_harness_sequence.py --list-trackers`; `experiments/ablation/run.py --self-check`; `experiments/transition/run.py --self-check` (skips its withheld fixture); `scripts/tools/check_release_tree.py`; the scope count in `experiments/TRAJECTORY_SCOPE_3102.md` | Python environment only | Tested, all exit 0 (`pytest`: 305 passed, 12 skipped, 19 subtests passed; `recompute_paper_tables.py --check`: 580 values checked, 0 mismatches; `check_release_tree.py`: PASS) |
| **(b) Needs downloads** | Paper-config smoke run: `python demo.py --config configs/harness.yaml --tracker auto --sequence configs/sequences/reviewer_smoke.yaml`; MimicLite demo `python demo/demo.py --tracker mimiclite_g1 --skills stable_stand_bridge --headless`; any sequence with withheld actions | The withheld `stable_stand_bridge` asset `sm_5108426ae30e`, regenerated from the official GMT repository's motion library (`python scripts/tools/regenerate_withheld_assets.py --gmt-root <GMT_REPO> --only sm_5108426ae30e`); the selected trackers' checkpoints and runtimes; for `--tracker auto`, all eight | Described, not tested |
| **(c) Full paper evaluation** | 400 sequences × 5 seeds (2,000 trials per method), all eight trackers | (b), plus the 94 withheld assets used by the 400 sequences and the bridge pool, the eight tracker runtimes, and a CUDA GPU. The drivers under `scripts/tools/` write run directories under `$CHOREO_OUTPUTS` | Described, not tested |
| **(d) Not reproducible from this release** | The real-robot 45/45 (§4.6, Tab. S14): no logs, no pipeline. The planner's outputs on the 400 instructions: no records ship. Simulation items whose source runs were not archived: Tab. 2 fixed-tracker MPJPE & velocity error, Tabs. S5–S6 / App. E (124,080 rollouts), and the full validation rollout set (24,240 rollouts); all other 580 simulation values in Tabs. 2–4, Figs. 4–5, and appendix tables recompute under Level (a) via `experiments/paper_results/` | — | — |

Paper sequences also need a file that is not in this release. With the shipped
`configs/transitions.yaml`, `run_harness_sequence.py --tracker auto` stopped with
`Missing transition spec from … to …` on all three paper sequences tried. They ran only with the
paper run's own `transitions.yaml`.

## Paper configuration

`configs/harness.yaml` is the configuration of the frozen paper run
`outline_transition_nogmt_20261105_v3`:

- `tracker_routing.mode: evidence_lexicographic` (Eq. (2)), reading
  `experiments/tracker_assignment/assignment_evidence_v3_group0.json`, with
  `max_switches_per_sequence: 0`.
- `tracker_routing.evidence_overlays: []`. The single-action overlay
  `assets/trackers/single_action_auto_evidence_20261104.json` is not applied; its wave-asset record
  is already inside the evidence file.
- `execution_monitor.recovery.executable: false`: recovery is logged, never executed.
- `transition_planner.transition_library` is pinned to the 7 bridge actions that formed the paper
  run's bridge pool (same members and order as `bridge_candidates` in
  `experiments/tracker_assignment/frozen_v3/manifest.json`).
- `transition_control` is set as in the paper run.

**Non-paper engineering options.** These are not the paper configuration, and results obtained
with them are not comparable to the paper's:

- Add `assets/trackers/single_action_auto_evidence_20261104.json` to
  `tracker_routing.evidence_overlays` to apply the single-action evidence overlay.
- Set `execution_monitor.recovery.executable: true` to insert recovery skills at run time.
- `--tracker risk_aware` selects the older score-based router.

## Environment

Python 3.11–3.13 is supported: numpy 2.4.3 and scipy 1.17.1 need Python ≥ 3.11, and torch 2.6.0,
onnxruntime 1.23.2 and mujoco 3.3.7 have no Python 3.14 wheels. The pinned packages installed
cleanly (`pip check` clean) on Python 3.13.12.

Recorded for the paper runs (not re-verified for this release):

| Component | Version |
| --- | --- |
| Python | 3.13.12 |
| PyTorch | 2.6.0+cu124 |
| CUDA runtime | 12.4 |
| MuJoCo | 3.3.7 |
| GPU | NVIDIA RTX 4060 Laptop GPU, 8 GB |
| NVIDIA driver | 560.94 |

Level (a) runs on CPU. Full paper experiments and CUDA tracker workers need an NVIDIA GPU with a
PyTorch-compatible CUDA driver. Trackers with incompatible upstream stacks run in their own isolated
environments (each profile's `runtime_python`); these are not merged into the core environment and
are not distributed.

## Installation

```bash
conda env create -f environment.yml   # env "choreo": Python 3.13.12, requirements.txt + requirements-dev.txt
conda activate choreo
python -m pip check
```

With another Python 3.11–3.13 interpreter, use `python -m pip install -r requirements.txt` instead.
For the CUDA 12.4 build used in the paper, install the matching PyTorch wheel before running GPU
experiments:

```bash
python -m pip install "torch==2.6.0" --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
```

Run all commands from the repository root. No editable package installation is required.

Development tools are pinned in `requirements-dev.txt` (pytest 9.2.0, ruff 0.17.7):

```bash
python -m pip install -r requirements-dev.txt
python -m ruff check .
python -m pytest tests -q
```

### Model preparation

No tracker weights ship. For each tracker you want to run, download its checkpoint from the official
release under its own terms. Place it at the `checkpoint` path of `configs/trackers/<id>.yaml`,
check it against `checkpoint_sha256`, and prepare the isolated environment named by
`runtime_python`. For GMT see `assets/trackers/gmt_g1/README.md`. Upstream revisions, availability
and blockers are summarised in `docs/BASELINE_STATUS.md`.

```bash
python scripts/validation/validate_tracker_dimensions.py          # config contract; no downloads
python scripts/validation/validate_tracker_dimensions.py --real   # needs the GMT checkpoint
```

`--real` is a known failure in this release. It asserts that every shipped `qpos.npy` has GMT's
23-joint width, and the public assets mix 23- and 29-joint payloads, so it stops with
`AssertionError: {29, 23}` before it loads the checkpoint.

### Dataset and motion preparation

The 400 sequence prompts and the action ontology are frozen under `experiments/main_table/data/`.
The same directory also holds an earlier 500-prompt benchmark (100 atomic prompts plus the 400
sequences). Its check, `python scripts/benchmarks/finalize_benchmark.py --check`, verifies the
prompt-file hashes but then fails in this release: `configs/skills.yaml` no longer matches the
registry hash frozen in `benchmark_manifest.json`.

To regenerate withheld motion payloads, see
[Release scope](#release-scope-and-known-limitations). To inspect new Qpos, RL, or diffusion inputs
without modifying the library:

```bash
python scripts/onboard_motion_assets.py --help
python scripts/onboard_motion_assets.py <motion-file>
```

`--execute` performs conversion and admission and is therefore not part of artifact setup.

## Quick start

Inspect the tracker catalogue and check one policy's resources. This works without downloads and
reports what is missing:

```bash
python scripts/run_harness_sequence.py --list-trackers
python scripts/run_harness_sequence.py --tracker sonic_g1 --check-trackers
```

Run the bundled Unitree G1 MuJoCo sequence with Eq. (2) tracker assignment. This needs the
regenerated `stable_stand_bridge` asset and all eight tracker runtimes (level (b)):

```bash
python demo.py \
  --config configs/harness.yaml \
  --tracker auto \
  --sequence configs/sequences/reviewer_smoke.yaml
```

Add `--render` for the interactive reference/tracker viewer. The default is headless and writes
runtime evidence under `outputs/`.

`--tracker auto` is the paper's assignment rule, Eq. (2) (Sec. 3.2, App. C); see
[Tracker selection](#tracker-selection-eq-2). `--tracker <id>` pins one of the eight enabled 29-DOF
trackers in `configs/harness.yaml` for the complete task. FRoM-W1's H-ACT component uses `hact_g1`;
the separate `from_w1_g1` profile remains a candidate. Omitting `--tracker` keeps `tracker_routing`
from `configs/harness.yaml`. Resource checks do not certify tracking quality. See
[Tracker configuration](docs/CONFIGURATION.md#tracker-profiles).

MimicLite uses the official frozen G1 ONNX policy and its deployment configuration from
[MimicLite sim2real](https://github.com/EGalahad/sim2real), in an isolated local CPU runtime. The
adapter converts the G1 23-joint SkillMotion reference into the native 29-joint reference. Both
commands need the MimicLite checkpoint and runtime; the second also needs the regenerated
`stable_stand_bridge` asset:

```bash
python scripts/run_harness_sequence.py --tracker mimiclite_g1 --check-trackers
python demo/demo.py --tracker mimiclite_g1 --skills stable_stand_bridge --headless
```

This interface does not establish tracking quality across the motion library or admit live
handoffs to other policies.

Natural-language planning uses a live external LLM and is separate from the offline demo:

```bash
python scripts/plan_choreo_task.py \
  --config configs/harness.yaml \
  --tracker auto \
  --text "walk forward and kick" \
  --llm-live \
  --dry-run
```

Set the API key with `ANTHROPIC_API_KEY` or a local, git-ignored `configs/local_llm_credentials.py`;
never commit credentials. The planner's catalogue includes withheld actions (`walk_forward` and
`kick_leg` in this example are both withheld), so executing such a plan with `--execute` needs the
regenerated assets. `--list-trackers` and `--check-trackers` also work here without an LLM call.

## Paper experiments

Fast checks with no downloads:

```bash
python scripts/benchmarks/validate_main_table_framework.py   # same check as `python demo.py`
python experiments/transition/run.py --self-check
python experiments/ablation/run.py --self-check
```

`experiments/transition/` and `experiments/ablation/` contain earlier benchmark runners and their
historical records (130-task and 500-prompt protocols, GMT-based), not the paper's Tables 2–4. The
drivers of the paper runs are in `scripts/tools/` (for example `run_outline_study.py`,
`run_mainline400_ablation.py`, `run_tracker_selection_baselines.py`). The matching analysis scripts
read their frozen run directories through `scripts/tools/choreo_paths.py`: set
`CHOREO_OUTPUTS=/path/to/outputs` (default `<repo>/outputs`). Those raw run directories are not
distributed; instead, compact per-episode simulation records ship under
`experiments/paper_results/` and are checked by
`python scripts/tools/recompute_paper_tables.py --check` (580 paper values, 0 mismatches).

The minimal smoke runs below need level (b) or (c) resources: regenerated assets, tracker runtimes
and a GPU.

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

Formal runs are resumable and append one JSONL record per episode. Configs use `${CHOREO_OUTPUTS}`,
`${CHOREO_ROOT}`, `${CHOREO_POLICY_ASSETS}` and `${CHOREO_HOME}`, which are expanded at load time.

## Tracker selection (Eq. 2)

`--tracker auto` (also the shipped default, `tracker_routing.mode: evidence_lexicographic`)
implements Eq. (2) in `execution_runtime/tracker/evidence_assignment.py`:

1. For each asset `a`, `K_a = {k : s_ak >= 1}` from frozen validation evidence.
2. Candidates for an instruction are the intersection of `K_a` over its assets.
   An empty intersection rejects the instruction.
3. `k* = argmin(-p̂_k, ε̄_k)`, where `p̂_k = Σs / Σn` is pooled success and
   `ε̄_k` is mean MPJPE. Remaining ties break on mean velocity error and then
   tracker id. Comparisons are exact.
4. One tracker per instruction (`max_switches = 0`); no online updates.

Evidence is read from `experiments/tracker_assignment/assignment_evidence_v3_group0.json`
(`registry.DEFAULT_ASSIGNMENT_EVIDENCE`): 808 asset–tracker records for 102 assets. Override it
with `tracker_routing.assignment_evidence`. Other modes: `--tracker <id>` pins one fixed tracker;
`risk_aware` is the older score-based router, kept for comparison and **not used in the paper**.

Check the 400 frozen group-0 assignments and the App. C split (302 decided by MPJPE, 79 by pooled
success, 18 single-eligible, 1 rejected):

```bash
python scripts/tools/reproduce_eq2_assignment.py --check  # exit 0 iff 400/400 match
```

`--check` reads only shipped files: the evidence file and the copies in
`experiments/tracker_assignment/frozen_v3/`. `tests/test_eq2_reproduction.py` gates it. Without
`--check`, the script rebuilds the evidence file from the paper's run directories under
`$CHOREO_OUTPUTS`, which are not distributed. The group-0 records it starts from ship as
`frozen_v3/evidence_group0_records.json` (810 records: 800 v4 validation, 8 v3 re-validation, 2 wave
overlay; SHA-256 `aa364053…`, as recorded in the evidence file's `provenance`).

**Disclosure: test outcomes in the assignment evidence.** The paper (Sec. 4.1) states that the
validation evidence "comes only from running each asset alone and is never updated with test
outcomes." The shipped files show two departures from this:

- **Post-hoc tracker exclusions.**
  - `experiments/tracker_assignment/frozen_v3/assignments.json` records `test_outcomes_used: 275`,
    with `test_outcome_use: "post hoc sonic_g1 exclusion for g15/g19 only; …"`.
  - Its `post_hoc_tracker_exclusions` removes `sonic_g1` from the eligible trackers of two assets:
    `sm_6144c829310d` (roundhouse) and `sm_c653b4e63830` (reverse spin crescent).
  - Per `post_hoc_evidence`, this followed test-seed falls on the SONIC-assigned kick tasks. Both
    assets had 3/3 group-0 validation successes with `sonic_g1` (`frozen_v3/evidence_group0_records.json`).
  - The shipped evidence file already omits both records (`provenance.post_hoc_exclusions_removed`),
    so `--check` reproduces the paper run's assignment exactly.
  - Restoring the two records changes 21 of 400 assignments, all from `holomotion_g1` to `sonic_g1`
    (3 at L=3, 6 at L=5, 12 at L=8), i.e. 105 trials at 5 seeds. The split becomes
    302/79/18/1 → 308/78/13/1.
  - To reproduce this: `python scripts/tools/reproduce_eq2_assignment.py --restore-post-hoc-exclusions`.
- **Wave asset evidence.**
  - `sm_ed99b7c46f84` (`wave_right_hand`, used by 12 instructions) has no group-0 validation records.
    Its only evidence is the single-action overlay record (`source: single_action_overlay`, from
    `assets/trackers/single_action_auto_evidence_20261104.json`), for `hact_g1` and `holomotion_g1`.
  - These records have `runs: 5`, where the paper describes n = 3. Their `velocity_error_mps` is set
    equal to the overlay's `tracking_error_mean`, the same value as `mpjpe_m`.

The paper's simulation results were produced with this assignment. Re-running them with the
restored evidence needs level (c) resources.

## Paper claims and where they live

| Claim (paper) | Code / artifact | Check from this release |
| --- | --- | --- |
| Eq. (2) assignment, 400/400; split 302/79/18/1 | `execution_runtime/tracker/evidence_assignment.py`, `experiments/tracker_assignment/` | `reproduce_eq2_assignment.py --check` (note the disclosure above) |
| 3,102-asset library scope (2,950 motion / 76 RL / 76 generated) | `experiments/trajectory_scope/assets_3102.json`, `experiments/TRAJECTORY_SCOPE_3102.md` | `tests/test_trajectory_scope.py` (manifest only; 2,953 payloads withheld, 49 public, 100 not in this checkout) |
| 400 instructions (100 per length) | `experiments/main_table/data/sequence_{2,3,5,8}_prompts.jsonl` | SHA-256 values in `experiments/tracker_assignment/frozen_v3/manifest.json` |
| Rotation interpolation via quaternion de Casteljau | `execution_runtime/reference_ops.py::quaternion_de_casteljau_xyzw` | `tests/test_de_casteljau_rotation.py` |
| Tracker I/O dimensions (Tab. S3) | `configs/trackers/*.yaml` | `docs/TRACKER_DIMENSIONS.md`, `tests/test_table_s3.py` |
| Transition planner with static-registry fallback | `execution_runtime/transition/planner.py` | `tests/test_transition_*` |
| Simulation results (Tabs. 2–4, Figs. 4–5, appendix) | `experiments/paper_results/`, `scripts/tools/recompute_paper_tables.py`, and `scripts/tools/` drivers | `python scripts/tools/recompute_paper_tables.py --check` (580 values, 0 mismatches; non-archived items listed in `experiments/paper_results/README.md`) |
| Planner recovers all 400 action sequences | `task_plan/` | Not checkable: no planner outputs ship |
| 45/45 real-robot trials (§4.6, Tab. S14) | not included | Not reproducible from this release |

**Trial denominator.** Eq. (2) admits 399 instructions; 399 × 5 = 1,995 executed trials. The
rejected instruction counts as a failure for every method, so reported rates use 400 × 5 = 2,000.

**GMT.** The 23-DOF GMT checkpoint (not distributed) was used only for the qvel convention and
historical reports. It is not one of the eight 29-DOF trackers in Eq. (2).

## Validation

```bash
python demo.py                                              # no downloads
python scripts/tools/reproduce_eq2_assignment.py --check    # no downloads
python scripts/tools/recompute_paper_tables.py --check      # no downloads
python scripts/validation/validate_tracker_dimensions.py    # no downloads
python experiments/transition/run.py --self-check           # no downloads
python experiments/ablation/run.py --self-check             # no downloads
python scripts/tools/check_release_tree.py                  # no downloads
```

`python scripts/validate_project.py` is a development-workspace check and does not pass on this
release: it stops with an `AssertionError` because it expects the undistributed `archive/`
directory. Its asset check also needs the GMT checkpoint.

## Reproducibility notes

- Models, motion generators, policies, controllers, and trackers are frozen
  during evaluation; test-time gradient updates are zero.
- `configs/skills.yaml` is the action/source/asset source of truth;
  `assets/actions/release_manifest.json` records what this release distributes.
- Raw JSONL preserves successful, failed, runtime, and resource-failure trials.
- Formal runners support deterministic keys, resume, sharding, and worker-local logs.
- Downloaded datasets, baseline repositories and checkpoints keep their upstream licences.
  Do not redistribute gated or separately licensed assets, including regenerated payloads.

## Citation

```bibtex
@article{sun2026choreo,
  title   = {CHOREO: From Single Skill to Continuous Humanoid Execution},
  author  = {Sun, Ziyi and Chen, Jingwen and Wang, Yuxi and Xia, Xiuze and
             Cheng, Long and Zhang, Zhaoxiang and Dong, Junyu},
  journal = {arXiv preprint arXiv:2609.22274},
  year    = {2026}
}
```

## Acknowledgements

We build on the open-source trackers SONIC, MimicLite, TWIST2, OpenTrack, FRoM-W1 (H-ACT), HoloMotion,
ProtoMotions, Humanoid-GPT, and GMT; on Unitree's G1 model; on the AMASS and LAFAN1 motion datasets
and the GMT motion library; and on the RL policies and motion generators listed in
`THIRD_PARTY_LICENSES`. Trajectories derived from AMASS, LAFAN1 and the GMT motion library are
not redistributed here. Their code, data and checkpoints keep their upstream licences (see
`THIRD_PARTY_LICENSES` and `docs/BASELINE_STATUS.md`).

## License

The CHOREO code is released under the [MIT License](LICENSE). The MIT licence does not cover
third-party material in this repository or referenced by it. The Unitree G1 model, motion assets
produced with third-party models or datasets, licence texts, and any downloaded datasets, weights
or upstream code keep their own terms. See [`THIRD_PARTY_LICENSES`](THIRD_PARTY_LICENSES).
