# AAAI-27 artifact contents

The anonymous review archive is a source-and-evidence subset of the working
research repository.

## Included

- CHOREO planner, source adapters, Runtime, transitions, tracker adapters, and
  validation/benchmark scripts.
- Runtime, source, tracker, sequence, and paper experiment configurations.
- Unitree G1 MuJoCo model, frozen GMT checkpoint, and the admitted
  `stable_stand_bridge` SkillMotion used by the reviewer smoke.
- Frozen Table 1 ontology/prompt data, schemas, aggregate results, and CHOREO
  and OMG raw JSONL records.
- Table 3 and Table 4 runners, aggregate reports, manifests, validation reports,
  and raw JSONL records for the paper configurations.
- Dependency declarations, reviewer commands, and configuration documentation.
- The tracked paper under `docs/paper/` and audit manifests for local-only
  media/reference material under `docs/manifests/`.

## Intentionally excluded

- API credentials and `configs/local_llm_credentials.py`.
- Virtual environments, caches, temporary files, local editor settings, and
  Git history.
- Full generated runtime directories, videos, frame dumps, and superseded
  experiment outputs.
- The full 2,950-asset development motion library; the review archive contains
  the representative SkillMotion required by the smoke test.
- Downloaded baseline repositories, gated checkpoints, licensed body assets,
  raw source datasets, and other files that are too large or not licensed for
  redistribution.

The omitted baseline revisions, availability states, and blockers are recorded
in `docs/BASELINE_STATUS.md`. Missing external assets must not be interpreted
as zero-valued benchmark outcomes.

## Reviewer verification

```bash
conda env create -f environment.yml
conda activate choreo-aaai27
python demo.py
python demo.py --config configs/harness.yaml \
  --sequence configs/sequences/reviewer_smoke.yaml
python scripts/validation/validate_tracker_dimensions.py --real
python experiments/transition/run.py --self-check
python experiments/ablation/run.py --self-check
```
