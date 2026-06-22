# Project Structure

Last updated: 2026-06-16
Branch: `20260613`

A map of the HumaSkill / CHOREO project after local cleanup. Local-only; no
`main` changes and no commits were made.

## Top-Level Layout

| folder / file | purpose | belongs here |
| --- | --- | --- |
| `middle_architecture/` | Runtime core | SkillMotion schema, source adapters, feature extraction, `motion_segmentation/`, matcher, transition planner/builder, recovery, orchestrator. |
| `low_level_execution/` | Tracker layer | GMT tracking runner / MuJoCo execution wrappers. |
| `task_plan/` | Planning | Rule-based task planner MVP + skill registry. |
| `scripts/` | Tools | Conversion, segmentation (`segment_motion_semantic.py`), promotion (`promote_semantic_skills.py`), inventory, and `scripts/validation/` checks. |
| `configs/` | Configuration | `skills.yaml`, trackers, sources, and the FINAL authoritative skill configs `final_callable_skills.yaml` (51) + `final_planner_skills.yaml` (50, only stand→skill→stand-validated). Superseded: `validated_callable_skills.yaml`, `validated_planner_skills.yaml`, `semantic_planner_skills.yaml`. |
| `skillmotion_library/` | Single active usable library | 51 validated active SkillMotion entries (12 core/runtime/demo + 39 promoted semantic). Each = `metadata.yaml`, `qpos.npy`, `qvel.npy`, `features.npz`, `tracker_audit.json` (+ optional `local_body_pos.npy`). `metadata.yaml`'s `tracking:` block carries `primary_tracker` (tracker the motion was produced/validated with) and `recommended_tracker` (best-fit tracker for execution when several exist; `null` ⇒ use primary). All planner/runtime configs point only here. |
| `skillmotion_library_semantic/` | Semantic retrieval assets | 2407 non-promoted heuristic semantic segments (the 39 validated ones graduated into `skillmotion_library/`). |
| `assets/` | Robot + motion sources | G1 robot model, GMT checkpoint, source `.pkl` motion clips. |
| `external/` | Raw downloaded sources | `motion_sources/datasets/` (LAFAN1 G1 CSV, CC BY-NC-ND 4.0) and `motion_sources/diffusion_models/mdm/` (real MDM checkpoints, CLIP cache, repo, venv). |
| `outputs/` | Generated artifacts | Demo run logs, generated task plans, validation outputs, indexes, manifests, `semantic_segmentation/`, `semantic_skill_promotion/`, `skill_validation/` (callable-skill GMT/MuJoCo results), `skill_library_merge/` (merge plan + final manifest), `stand_transition_validation/` (stand→skill→stand results), `project_cleanup/`, and historical report artifacts. |
| `archive/` | Rollback store | `fixed_8s_lafan1_segments_before_semantic/`, `project_cleanup_before_llm_planner/`, `unusable_skillmotions_after_validation/` (failed-validation traceability), `non_callable_skillmotions_removed_from_main_library/` (40 full LAFAN1 material clips removed from the active library), and `superseded_after_final_configs/` (validated_* configs + old builder + unused compare utility, replaced by the final_* config pair). |
| `docs/` | Extra docs | Supplementary documentation. |
| `memory/` | Notes | Project memory notes. |
| root `*.md` | Reports / specs / summaries | See list below. |

## Where Things Live

- Primary offline gate: `python scripts/validation/validate_choreo_suite.py`
  (full SkillMotion suite, ends in a real MuJoCo harness run; no network).
- Live language planning (needs an external LLM API key, not in the offline gate):
  `python scripts/plan_choreo_task.py --text "<task>" --llm-live --dry-run`
  (no `--task` flag; `--llm-live` required). Runtime execution:
  `python scripts/run_harness_sequence.py`.
- Single active usable library: `skillmotion_library/` (51 validated entries).
- Authoritative skill configs (all point to `skillmotion_library`):
  `configs/final_callable_skills.yaml` (51, pass single-skill GMT execution) and
  `configs/final_planner_skills.yaml` (50, pass stand→skill→stand).
- **Single authoritative library-rebuild chain** (linear pipeline, one terminal):
  `scripts/promote_semantic_skills.py` → `configs/semantic_planner_skills.yaml`
  (curated semantic candidate set = rebuild INPUT, not a runtime config) →
  `scripts/validate_callable_skills.py` (GMT/MuJoCo) →
  `outputs/skill_validation/validated_callable_skills.json` →
  `scripts/merge_skill_library.py` → `outputs/skill_library_merge/merge_plan.json` →
  `scripts/validate_stand_transitions.py` →
  `outputs/stand_transition_validation/stand_transition_results.json` →
  `scripts/build_final_skill_configs.py` → the `final_*_skills.yaml` pair.
  The old alternate terminal `build_validated_skill_configs.py` (→ `validated_*`)
  is archived under `archive/superseded_after_final_configs/`.
- Semantic retrieval segments: `skillmotion_library_semantic/` (2407).
- Archived superseded: `configs/validated_*_skills.yaml` +
  `scripts/build_validated_skill_configs.py` +
  `scripts/compare_registry_vs_skillmotion.py` →
  `archive/superseded_after_final_configs/` (see its ARCHIVE_MANIFEST.txt).
  `outputs/semantic_skill_promotion/` is a superseded record.
- Reports: `docs/reports/CHOREO_*.md` (manually maintained) + historical
  `outputs/choreo_report/` artifacts.
- Real MDM diffusion assets: `external/motion_sources/diffusion_models/mdm/`.

## Key Root Documents

Core docs at root: `README.md`, `Documentation.md`, `Plan.md`, `Implement.md`,
`Prompt.md`, `PROJECT_STRUCTURE.md`.

Organized under `docs/`:
- `docs/reports/`: CHOREO_Current_Report.md, CHOREO_Report.md,
  CHOREO_Motion_Library_Report.md, CHOREO_Motion_Library_Curation_Report.md,
  CHOREO_Semantic_Segmentation_Report.md, CHOREO_Semantic_Skill_Promotion_Report.md,
  CHOREO_Callable_Skill_Validation_Report.md, CHOREO_Final_SkillMotion_Library_Report.md,
  CHOREO_Stand_Transition_Validation_Report.md
- `docs/contracts/`: CHOREO_Interface_Contract.md
- `docs/summaries/`: CHOREO_Project_Summary.md, CHOREO_Project_Summary_zh.md
- `docs/context/`: Claude_Context_Summary.md, Codex_Context_Summary.md
- `docs/project_cleanup/`: PROJECT_ASSET_INVENTORY.md

## What Was Archived (2026-06-15 cleanup)

Moved to `archive/project_cleanup_before_llm_planner/` (reversible):
- `claude_choreo_project_summary_architecture_prompt.md`
- `claude_code_choreo_docs_prompt.md`
- `claude_external_motion_source_discovery_prompt.md`
- `outputs/demo_walk_kick_crouch_stand/current_effect_split_skill.mp4`

(Earlier archive, unrelated to this cleanup:
`archive/fixed_8s_lafan1_segments_before_semantic/` = 952 old fixed-8s segments.)

Deferred ARCHIVE candidates (NOT moved, to preserve MDM assets):
`external/.../mdm/venv/` (23M) and
`external/.../mdm/checkpoints/humanml_enc_512_50steps/opt000750000.pt` (136M).

## What Was Deleted

- 97 `__pycache__/` directories (~7.7 MB). Regenerable; recreated automatically
  on next Python import. Nothing else was deleted.
- Final-scope cleanup removed future-only/deprecated code that is not part of
  the current target: `middle_architecture/source_adapters/fullbody/`,
  `middle_architecture/transition_inpainting/`,
  `scripts/diffusion/run_fullbody_retarget.py`,
  full-body/transition-inpainting validation scripts,
  `scripts/compare_registry_vs_skillmotion.py`,
  `scripts/generate_choreo_report.py`, and
  `scripts/render_choreo_report_assets.py`.

## How To Restore

- Archived files: move them back from
  `archive/project_cleanup_before_llm_planner/<original/path>` to their original
  location (see `ARCHIVE_MANIFEST.txt` there).
- Deleted `__pycache__/`: no action needed; Python regenerates them.

## Reproduce The Inventory

```bash
python scripts/inventory_project_assets.py
```
Writes `outputs/project_cleanup/{file_inventory,large_files,delete_candidates}.csv`.

## Constraints Preserved

- LAFAN1 remains CC BY-NC-ND 4.0; license notes preserved in metadata/reports.
- Real MDM diffusion demo assets preserved.
- Semantic segmentation + promotion results preserved.
- The active CHOREO validation suite passes after cleanup.
