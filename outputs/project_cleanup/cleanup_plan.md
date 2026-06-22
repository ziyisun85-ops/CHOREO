# Project Cleanup Plan

Last updated: 2026-06-15
Branch: `20260613`

Local cleanup only. No `main` changes, no commit/push. Prefer ARCHIVE over
DELETE. Archive target: `archive/project_cleanup_before_llm_planner/`.

## Principles

- KEEP anything required by current code, demos, validation, or reproducibility.
- ARCHIVE (move, reversible) anything obsolete/uncertain but worth keeping.
- DELETE only clearly regenerable junk (caches), and only after validation.
- Touch only gitignored/untracked items where possible, so the tracked working
  tree is unchanged by cleanup.

## Actions

### KEEP (no change)
All source code (`scripts/`, `middle_architecture/`, `task_plan/`,
`low_level_execution/`), `configs/` (incl. `semantic_planner_skills.yaml`),
validation scripts, `skillmotion_library/`, `skillmotion_library_semantic/`,
raw LAFAN1 data, real MDM diffusion assets (checkpoints, clip_cache, repo),
`assets/`, `outputs/` reports/manifests, `archive/` (existing rollback store),
and all current root reports/specs/summaries.

### ARCHIVE -> `archive/project_cleanup_before_llm_planner/`
| item | size | reason | gitignored |
| --- | --- | --- | --- |
| `claude_choreo_project_summary_architecture_prompt.md` | 8K | local prompt scaffolding, superseded by reports | yes |
| `claude_code_choreo_docs_prompt.md` | 8K | local prompt scaffolding | yes |
| `claude_external_motion_source_discovery_prompt.md` | 9K | local prompt scaffolding | yes |
| `outputs/demo_walk_kick_crouch_stand/current_effect_split_skill.mp4` | 16M | demo render, unreferenced, regenerable | yes |

### DELETE (after validation) — see `delete_candidates.csv` / `delete_approval.md`
| item | count | reason |
| --- | --- | --- |
| `**/__pycache__/` | 97 dirs | Python bytecode cache; regenerated automatically; untracked. |

### ARCHIVE-CANDIDATE (deferred, NOT performed)
| item | size | why deferred |
| --- | --- | --- |
| `external/.../mdm/venv/` | 23M | MDM-preservation constraint; needs explicit approval. |
| `external/.../mdm/checkpoints/humanml_enc_512_50steps/opt000750000.pt` | 136M | optimizer state, unreferenced, but it is an MDM checkpoint asset; needs approval. |

## Restore

Everything archived is a plain move. To restore, move the item back from
`archive/project_cleanup_before_llm_planner/<path>` to its original location.
Deleted `__pycache__/` regenerates automatically when Python re-imports modules.

## Validation Gate

Run the six CHOREO validations before and after. If anything fails after
archive/delete, restore from the archive and re-run.
