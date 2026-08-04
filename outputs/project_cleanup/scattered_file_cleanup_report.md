# HumaSkill Scattered-File Cleanup Report

Date: 2026-08-02

## Recovery and Git policy

- Remote recovery branch: `codex/pre-cleanup-20260802`
- Verified recovery commit: `db356638cf66a4f647f36003544ac067afce1a31`
- Working branch: `codex/repository-cleanup-20260802`
- The cleanup is committed locally as `HEAD`; no push is authorized or performed.

## Relocation result

- Planned and verified 1,259 files totaling 1,232,522,345 bytes.
- Moved 672 historical Git videos to
  `archive/media/github_videos_20260802/` without deduplication.
- Moved 18 academic reference files to
  `external_assets/references/academic/`.
- Moved 487 AAAI Demo input files to
  `external_assets/demo_assets/aaai27/`.
- Moved the tracked paper to `docs/paper/AAAI2027_CHEROE.pdf`.
- Archived 11 loose Demo media files, 48 Transition probe logs, and nine
  unreferenced root output files.
- Moved ten internal Demo utilities to `scripts/demo/`; stable public Demo
  entry points retain their original paths.
- Removed three interrupted Tracker temporary files totaling 12,900,821 bytes,
  33 regenerated cache directories, seven allowlisted empty leaf directories,
  and four verified empty directory trees.
- Final inventory: 71,273,189,272 bytes and zero cache/delete candidates.
  Compared with the previous cleanup inventory, the net reduction is
  11,531,525 bytes after adding manifests and validation evidence.

## Audit evidence

```text
outputs/project_cleanup/scattered_file_plan.json
outputs/project_cleanup/scattered_file_result.json
docs/manifests/github_videos_20260802.csv
docs/manifests/reference_assets.csv
```

Every moved file was checked against its pre-move SHA256. Protected formal
raw/result/config files were verified after each batch and after final
inventory generation.

## Validation

```text
Ruff critical checks                              PASS
compileall                                        PASS
pytest                                            PASS (1 test)
git diff --check                                  PASS
Task Plan validator                               PASS (1,992 actions)
Source Adapter validator                          PASS (2,950 Skill assets)
Execution Runtime validator                       PASS
Main Table framework                              PASS
Transition self-check                             PASS
Ablation self-check                               PASS
Demo self-check                                   PASS
reviewer real G1/MuJoCo smoke                     PASS
two-action adaptive G1/MuJoCo smoke               PASS
formal artifact SHA256 comparison                 PASS
Table 1 CSV/Markdown/LaTeX regeneration           byte-identical
new smoke output path length                      below 220 characters
```

The complete-project validator still stops only at the pre-existing strict
asset finding: `sm_a7f5bdc4093b` declares action
`0006_normal_walk2_stageii` but is not referenced by `configs/skills.yaml`.
The asset and the strict check were both preserved.

## Restore

Use `git switch codex/pre-cleanup-20260802` to inspect the pre-cleanup code
snapshot. Local-only archived media and references remain under `archive/` and
`external_assets/`; their original paths and hashes are recorded in the
manifests above.
