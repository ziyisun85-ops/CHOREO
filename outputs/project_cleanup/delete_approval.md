# Delete Approval

Last updated: 2026-06-15
Branch: `20260613`

Only clearly-regenerable cache directories are approved for deletion. The full
list is in `delete_candidates.csv`.

## Approved for deletion

| pattern | count | size | justification |
| --- | --- | --- | --- |
| `**/__pycache__/` | 97 dirs | ~1–2 MB total | Python bytecode cache. Untracked, gitignored, regenerated automatically on next import. Deleting cannot lose source or data. |

## Explicitly NOT deleted

- Raw datasets (`external/.../datasets/`).
- Real MDM diffusion assets (checkpoints, `clip_cache`, repo, venv).
- Semantic SkillMotion assets (`skillmotion_library_semantic/`).
- Core SkillMotion assets (`skillmotion_library/`).
- Archived fixed-8s baseline (`archive/fixed_8s_lafan1_segments_before_semantic/`).
- Any report/manifest/index needed for reproducibility.
- Any file referenced by current demos or validation.

## Process

1. Pre-cleanup validation: PASS (all six CHOREO validations).
2. Archive obsolete files (done) -> `archive/project_cleanup_before_llm_planner/`.
3. Delete approved `__pycache__/` directories.
4. Post-cleanup validation: must PASS. If not, restore from archive and report.

Restore note: `__pycache__/` regenerates automatically; no restore needed.
Archived files restore by moving them back from the archive folder.
