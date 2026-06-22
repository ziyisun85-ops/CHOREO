# Project Asset Inventory

Last updated: 2026-06-15
Branch: `20260613`

Generated with `scripts/inventory_project_assets.py`. Machine-readable detail:
`outputs/project_cleanup/file_inventory.csv`, `large_files.csv`,
`delete_candidates.csv`. This is a local-only inventory; nothing on `main` and
no commits are involved.

## Top-Level Assets (by size)

| path | size | class | purpose |
| --- | --- | --- | --- |
| `external/` | 879M | KEEP | Raw/downloaded sources: LAFAN1 datasets + real MDM diffusion assets. |
| `skillmotion_library_semantic/` | 159M | KEEP | 2446 variable-length semantic SkillMotion segments. |
| `archive/` | 110M | KEEP | Rollback store: archived fixed-8s baseline + this cleanup's archive. |
| `skillmotion_library/` | 108M | KEEP | 52 core runnable SkillMotion assets (qpos/RL/MDM/full LAFAN1 clips). |
| `assets/` | 66M | KEEP | G1 robot model, GMT checkpoint, source motion `.pkl` clips. |
| `outputs/` | 28M | KEEP | Generated reports, indexes, manifests, demo run logs. |
| `scripts/` | 797K | KEEP | Conversion, segmentation, promotion, validation, report scripts. |
| `middle_architecture/` | 792K | KEEP | Runtime: adapters, segmentation, matcher, transitions, recovery. |
| `low_level_execution/` | 156K | KEEP | GMT tracker / MuJoCo execution layer. |
| `configs/` | 100K | KEEP | Skill registry, trackers, sources, semantic planner skills YAML. |
| `task_plan/` | 80K | KEEP | Rule-based task planner + skill registry. |
| `docs/` | 20K | KEEP | Supplementary documentation. |
| `memory/` | 5K | KEEP | Project memory notes. |

## Root Documents

KEEP (current reports / specs / summaries):
`README.md`, `Documentation.md`, `Plan.md`, `Implement.md`,
`CHOREO_Current_Report.md`, `CHOREO_Report.md`, `CHOREO_Interface_Contract.md`,
`CHOREO_Project_Summary.md`, `CHOREO_Project_Summary_zh.md`,
`CHOREO_Motion_Library_Report.md`, `CHOREO_Motion_Library_Curation_Report.md`,
`CHOREO_Semantic_Segmentation_Report.md`,
`CHOREO_Semantic_Skill_Promotion_Report.md`,
`Claude_Context_Summary.md`, `Codex_Context_Summary.md`,
`PROJECT_STRUCTURE.md`, `PROJECT_ASSET_INVENTORY.md`, `Prompt.md`.

ARCHIVE (local prompt scaffolding, gitignored, only referenced by `.gitignore`):
`claude_choreo_project_summary_architecture_prompt.md`,
`claude_code_choreo_docs_prompt.md`,
`claude_external_motion_source_discovery_prompt.md`.

## External Sources (`external/motion_sources/`)

| path | size | class | note |
| --- | --- | --- | --- |
| `datasets/` (LAFAN1 G1 CSV + LICENSE) | 87M | KEEP | Raw LAFAN1; CC BY-NC-ND 4.0 — license notes preserved. |
| `diffusion_models/mdm/checkpoints/` | 412M | KEEP | Real MDM checkpoints. `humanml_enc_512_50steps/model000750000.pt` is used by `configs/sources/diffusion_mdm_wave_real.yaml`. |
| `diffusion_models/mdm/clip_cache/ViT-B-32.pt` | 338M | KEEP | CLIP weights required by MDM (hard to re-download; pip TLS blocked). |
| `diffusion_models/mdm/repo/` + `clip_repo/` | 19M | KEEP | MDM / CLIP source code. |
| `diffusion_models/mdm/venv/` | 23M | ARCHIVE-CANDIDATE (deferred) | MDM virtualenv; not needed for CHOREO validation/demos. |
| `diffusion_models/mdm/checkpoints/.../opt000750000.pt` | 136M | ARCHIVE-CANDIDATE (deferred) | MDM optimizer state; not referenced by any config/script. |

## Large Files (> 5 MB)

See `outputs/project_cleanup/large_files.csv`. All `.pt` model weights and robot
meshes are KEEP. The only non-checkpoint large file is the 16 MB demo render
`outputs/demo_walk_kick_crouch_stand/current_effect_split_skill.mp4` (ARCHIVE).

## Classification Summary

- KEEP: all source code, configs, validation scripts, core + semantic SkillMotion
  assets, curated semantic skill config, raw LAFAN1 data, real MDM diffusion
  assets, current reports/manifests, generated outputs.
- ARCHIVE (performed): 3 local prompt-scaffolding markdowns + 1 demo mp4.
- ARCHIVE-CANDIDATE (deferred, not performed): MDM venv (23M) and MDM optimizer
  state (136M) — left in place to honor the "preserve MDM diffusion assets"
  constraint; listed for optional future archival.
- DELETE (performed after validation): 97 `__pycache__/` directories.
