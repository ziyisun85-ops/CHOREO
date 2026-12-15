# Artifact contents

This release is the source-and-evidence artifact of the CHOREO paper (arXiv 2609.22274v2). It is a
subset of the research repository, not a turnkey execution environment. `configs/skills.yaml` is
the action-to-asset registry; `assets/actions/release_manifest.json` records what this release
distributes.

## Included

- The CHOREO pipeline: language planner (`task_plan/`), source adapters (`source_adapter/`), runtime,
  transitions and tracker adapters (`execution_runtime/`), and the CLIs, validation and benchmark
  scripts (`scripts/`).
- Runtime, source, tracker, sequence and experiment configurations. `configs/harness.yaml` is the
  paper configuration (see the README, "Paper configuration").
- The Unitree G1 MuJoCo model (`assets/robots/g1/`).
- 150 SkillMotion assets with their motion payloads, plus `metadata.yaml`, `validation_report.json`,
  `tracker_audit.json` and `admission_report.json` for 2,967 assets whose payloads are withheld.
- Tracker metadata and frozen single-action validation evidence (`assets/trackers/`). No tracker
  weights.
- The frozen Eq. (2) evidence and copies of the paper run's assignment inputs
  (`experiments/tracker_assignment/`), the 3,102-asset scope manifest (`experiments/trajectory_scope/`),
  and the 400 sequence prompts and action ontology (`experiments/main_table/data/`).
- Earlier benchmark code and historical records under `experiments/main_table/`,
  `experiments/transition/` and `experiments/ablation/`. These are not the paper's tables.
- Paper result records: compact per-episode simulation records under `experiments/paper_results/`
  (10 gzip files, 25.8 MB), verified with `python scripts/tools/recompute_paper_tables.py --check`
  (580 paper values checked, 0 mismatches).
- `deploy/`, a standalone G1 SDK2 deployment example. It is not the paper's real-robot pipeline.
- `demo/`, the reviewer demo and web UI.
- The paper PDF and figures, configuration and tracker documentation, and archived licence texts
  (`docs/`); Figure 1 panels (`fig1_assets/`).

## Not included

| Omitted | Consequence or how to obtain it |
| --- | --- |
| Motion payloads of 2,967 assets derived from AMASS (2,785), LAFAN1 (158), AMASS-retargeted GMT motion library (15), HY-Motion/derivative (4), FlowMDM (3), and DDC GPL-3.0 (2), plus the LAFAN1-derived demo clip and 9 third-party audio files; their licences do not permit public MIT redistribution | Regenerate them from the original datasets with `python scripts/tools/regenerate_withheld_assets.py` (see `--help`). The README says which recipes were tested and which assets have none |
| 100 paper-scope assets (the `source_study_20261024_v2` RL and generated clips) | Not in this checkout; listed as `not_in_release` in the manifest. None is used by the 400 sequences |
| Tracker checkpoints, including the GMT `pretrained.pt`, and their isolated runtimes | Download from each official release under its own terms. Paths and SHA-256 values are in `configs/trackers/*.yaml`; for GMT see `assets/trackers/gmt_g1/README.md`; revisions are in `docs/BASELINE_STATUS.md` |
| Frozen run directories (`outputs/`) | The original raw-run analysis scripts have nothing to read. Compact per-episode records ship under `experiments/paper_results/` (`python scripts/tools/recompute_paper_tables.py --check`: 580 values, 0 mismatches; see `experiments/paper_results/README.md` for unarchived runs) |
| LLM planner outputs for the 400 instructions | The planner claim cannot be checked from this release |
| Real-robot trial logs and videos (paper §4.6) | The 45/45 result cannot be reproduced from this release |
| Downloaded baseline repositories, datasets, body models and runtimes (`external/`, `external_assets/`, `external_baselines/`, `third_party/`), and `archive/` | Third-party or local workspace material, never part of the artifact; see `docs/BASELINE_STATUS.md` |
| API credentials (`configs/local_llm_credentials.py`), virtual environments, caches and Git-ignored files | Never distributed; start from `configs/local_llm_credentials.py.example` |

Missing external assets must not be read as zero-valued benchmark outcomes.

## Reviewer verification

No downloads needed:

```bash
conda env create -f environment.yml
conda activate choreo
python demo.py
python scripts/tools/reproduce_eq2_assignment.py --check
python scripts/tools/recompute_paper_tables.py --check
python scripts/validation/validate_tracker_dimensions.py
python experiments/transition/run.py --self-check
python experiments/ablation/run.py --self-check
python scripts/tools/check_release_tree.py
python -m pytest tests -q
```

Needs the regenerated `stable_stand_bridge` asset (`sm_5108426ae30e`) and the checkpoints and
runtimes of all eight trackers:

```bash
python demo.py --config configs/harness.yaml --tracker auto \
  --sequence configs/sequences/reviewer_smoke.yaml
```

`python scripts/validation/validate_tracker_dimensions.py --real` stops with
`AssertionError: {29, 23}` in this release; see the README. Verification status of these commands:
all zero-download commands above were tested on Python 3.13.12 CPU (2026-12-15) and exit 0
(`pytest`: 305 passed, 12 skipped, 19 subtests passed; `recompute_paper_tables.py --check`: 580
values checked, 0 mismatches; `check_release_tree.py`: PASS). The Level (b) smoke command above is
described, not tested.
