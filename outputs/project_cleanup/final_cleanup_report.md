# HumaSkill Repository Cleanup Report

Date: 2026-08-02

## Recovery point

- Remote snapshot branch: `codex/pre-cleanup-20260802`
- Snapshot commit: `db356638cf66a4f647f36003544ac067afce1a31`
- Local and remote commit SHA were verified equal.
- Cleanup work remains uncommitted on `codex/repository-cleanup-20260802`.

Restore the complete pre-cleanup code snapshot with:

```text
git switch codex/pre-cleanup-20260802
```

## Cleanup result

- Pre-cleanup inventory: 137,410,233,723 bytes.
- Final inventory: 71,284,720,797 bytes.
- Inventory delta: 66,125,512,926 bytes (about 66.13 GB / 61.59 GiB).
- Removed 2,011 initial Python cache directories, then cleared regenerated
  caches again at finalization.
- Removed 295 audited generated/runtime directories; the exact list is in
  `generated_cleanup_result.json`.
- Removed nine reprovisionable external source, model, download, and
  environment targets; provenance remains in baseline manifests and the exact
  list is in `external_cleanup_result.json`.
- Removed 7,954 explicitly rejected generated candidates after preserving
  aggregated failure reasons in `rejected_candidate_cleanup_result.json`.
- Git status entries dropped from 5,873 to 105; remaining entries are owned
  source/config/result changes, deliberate deletions, and compact evidence.

## Preserved evidence and assets

- Main Table CHOREO and OMG raw JSONL, Table 1 CSV/Markdown, acceptance report,
  Table 3 v7 raw/result, final Ablation raw result, and tracker-only result.
- `outputs/aaai27/`, the final recorded reviewer demo, paper-facing compact
  reports, failure summaries, manifests, and provenance.
- Formal Unitree G1, GMT, transition, and SkillMotion assets needed by current
  runs.
- UniAct and OMG local changes as validated patch files under
  `experiments/main_table/baseline_patches/`.
- The horse-squat demo SkillMotion was rematerialized from the retained official
  OpenHE/RoboJuDo-derived source, passed real GMT validation, and now lives at
  `demo/assets/skills/sm_ce6a8d60ac06/` rather than a generated output tree.
- Unknown pending candidates and unique/licensed `external_assets/` content
  were not deleted.

## Structure and code

- Renamed `experiments/Ablation` to `experiments/ablation` through an
  intermediate Windows directory; historical progress text was not rewritten.
- Added `.editorconfig`, minimal Ruff/pytest configuration, and
  `requirements-dev.txt`.
- Added ignore rules for local IDE state, generated runs, runtimes, videos,
  external environments, optional tracker trees, and local motion libraries;
  canonical small results remain visible.
- New runtime trial/segment directories use deterministic 16-hex SHA-256
  tokens and write original identifiers to manifests. Observed maximum new
  smoke path length: 118 characters.
- Extracted compiler data types to `execution_runtime/plan_types.py` with
  compatibility re-exports from `plan_compiler.py`.
- Extracted onboarding report serialization to
  `source_adapter/onboarding/reporting.py`; the public onboarding entry remains
  unchanged.

## Verification

```text
Ruff critical checks                         PASS
compileall                                   PASS
pytest                                       PASS (1 test)
git diff --check                             PASS
Task Plan validator                          PASS (1,992 actions)
Source Adapter validator                     PASS (2,950 Skill assets)
Execution Runtime validator                  PASS
Main Table framework                         PASS
Transition self-check                        PASS
Ablation self-check                          PASS
reviewer demo self-check                     PASS
independent real G1 reviewer smoke            PASS
real two-action G1/MuJoCo adaptive smoke      PASS
formal artifact SHA-256 comparison            PASS
Table 1 regeneration                         PASS, CSV/Markdown byte-identical
```

The full project validator retains one pre-existing strict asset-audit failure:
`sm_a7f5bdc4093b` declares action `0006_normal_walk2_stageii` but is not
referenced by `configs/skills.yaml`. The asset was not deleted and the check was
not weakened.

Optional external tracker/model copies such as SONIC are now reprovisioned from
their pinned manifests. Demo preflight still hard-fails when a selected/default
tracker checkpoint is absent; unavailable unselected trackers are reported but
do not block an unrelated GMT run.
