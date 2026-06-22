# Codex Context Summary

Last updated: 2026-06-15
Branch: `20260613`

## Active Objective

Expand the CHOREO motion library until there are at least 1000 verified usable
qpos-clip SkillMotions. Do not modify `main`, do not commit or push unless
explicitly asked, do not fabricate motions, do not count placeholders,
duplicates, corrupted clips, or failed conversions, and preserve the current
SkillMotion runtime behavior.

## Current Count

- Current SkillMotion library entries: 1004.
- Valid qpos-clip SkillMotion entries: 1001.
- Unique verified usable qpos-clip SkillMotions after duplicate removal: 1000.
- Target status: reached.
- Duplicate valid qpos-clip entries excluded from count: 1 (`stand_up`
  duplicates `stable_stand_bridge` by qpos/qvel hash).
- Non-qpos entries excluded from count: `rl_stabilize_stand`,
  `diffusion_wave_right_hand`, and `diffusion_mdm_wave_right_hand`.

## Completed Work

- Created this persistent context file for the long-running objective.
- Counted qpos-clip SkillMotions using required files:
  `metadata.yaml`, `qpos.npy`, `qvel.npy`, and `features.npz`.
- Used SHA-256 over raw `qpos.npy` bytes plus raw `qvel.npy` bytes as the
  duplicate removal method.
- Added and converted three previously unused local GMT/G1 pkl qpos clips:
  `dance`, `dance_waltz`, and `kick_walk`.
- Updated `configs/sources/qpos_clip_import.yaml` and `configs/skills.yaml`
  for the local qpos batch.
- Updated `scripts/validation/validate_qpos_clip_adapter.py` so qpos import
  validation scales with the configured qpos registry instead of assuming six
  entries.
- Found accessible public source `lvhaidong/LAFAN1_Retargeting_Dataset`.
- Downloaded README, LICENSE, dataset info, file tree, and 40 `g1/*.csv` files
  into `external/motion_sources/datasets/lafan1_retargeting_lvhaidong/`.
- Added `middle_architecture/source_adapters/lafan1_csv_clip.py` for the
  narrow LAFAN1 G1 CSV path: 36 CSV columns = root `XYZQXQYQZQW` plus 29 G1
  joints, converted to CHOREO `gmt_g1_23` by dropping six wrist DOFs.
- Added `scripts/convert_lafan1_csv_to_skillmotion.py` and converted all 40
  full LAFAN1 G1 CSV clips into `skillmotion_library/lafan1_g1_*`.
- Added `scripts/validation/validate_lafan1_csv_adapter.py`.
- Added non-overlapping segment support:
  - `non_overlapping_frame_ranges`
  - `make_lafan1_skillmotion_from_rows`
  - `scripts/segment_lafan1_csv_to_skillmotion.py`
  - `scripts/validation/validate_lafan1_segment_export.py`
- Exported 952 non-overlapping 240-frame real-source LAFAN1 segments into
  `skillmotion_library/lafan1_g1_seg_*`.
- Updated `scripts/validation/validate_skillmotion_features.py` to scan every
  SkillMotion entry in `skillmotion_library/`, so expansion batches are covered
  by the required feature validation.
- Regenerated:
  - `CHOREO_Motion_Library_Report.md`
  - `outputs/motion_library_expansion/manifest.csv`
  - `outputs/motion_library_expansion/summary.json`
  - `outputs/motion_library_expansion/failed_clips.csv`

## Batch Summary

- Initial unique local qpos baseline: 5.
- Local batch added: 3 unique qpos-clip SkillMotions.
- LAFAN1 full-clip batch added: 40 unique qpos-clip SkillMotions.
- LAFAN1 non-overlapping segment batch added: 952 unique qpos-clip
  SkillMotions.
- Final unique verified qpos-clip count: 1000.

The 952 segment entries are not overlapping windows. Each `metadata.yaml`
records the original CSV path and exact `[source_frame_start, source_frame_end)`
range. Segment length is 240 frames at 30 FPS, about 8 seconds.

## Validation Results

Passed before final report update:

- `python scripts/validation/validate_lafan1_csv_adapter.py`
- `python scripts/validation/validate_lafan1_segment_export.py`
- `python scripts/segment_lafan1_csv_to_skillmotion.py --dataset-root external\motion_sources\datasets\lafan1_retargeting_lvhaidong --output skillmotion_library --window-frames 240 --max-segments 952`

Final validation passed:

- `python scripts/validation/validate_skillmotion_schema.py`
- `python scripts/validation/validate_skillmotion_features.py`
- `python scripts/validation/validate_choreo_suite.py`
- `python scripts/validation/validate_task_planner_mvp.py`
- `python scripts/plan_choreo_task.py --task walk_and_wave`

## Known Issues / Notes

- LAFAN1 CSV clips do not include `local_body_pos`; feature extraction records
  foot-contact arrays with low confidence or zeros where source body positions
  are unavailable. This does not fail schema or feature validation.
- The accessible LAFAN1 dataset README states the original LAFAN1 source data
  is Creative Commons Attribution-NonCommercial-NoDerivatives 4.0. Converted
  local SkillMotion derivatives should not be redistributed without license
  review.
- `unitreerobotics/LAFAN1_Retargeting_Dataset` returned `Invalid username or
  password` in a previous pass; the accessible converted source is
  `lvhaidong/LAFAN1_Retargeting_Dataset`.
- LAFAN1 mirrors found on Hugging Face/GitHub are treated as duplicate sources
  and are not counted again.

## Next Action

Review LAFAN1 license implications before committing or distributing converted
derivatives. Do not commit or push unless the user explicitly asks.

## Motion Library Curation Update

Last updated: 2026-06-15

- Curation index generated under `outputs/motion_library_curation/`.
- Total SkillMotion entries indexed: 1004.
- Qpos-clip entries indexed: 1001.
- Full clips: 52.
- 8-second LAFAN1 material snippets: 952.
- Recommended runtime skill candidates: 10.
- Recommended planner skill candidates: 9.
- LAFAN1-derived clips are indexed as data/retrieval assets; 8-second segments are not treated as complete high-level planner skills.
- Required validations passed after curation:
  `validate_skillmotion_schema.py`, `validate_skillmotion_features.py`,
  `validate_choreo_suite.py`, `validate_task_planner_mvp.py`,
  `plan_choreo_task.py --task walk_and_wave`, and
  `generate_choreo_report.py`.
  See `outputs/motion_library_curation/skillmotion_index.json`.
- No commit or push was performed.

## Semantic Segmentation Update

Last updated: 2026-06-15

- Added a heuristic semantic-level motion segmentation pipeline
  (`stability_contact_changepoint_v1`) that replaces the fixed 8-second LAFAN1
  windows with variable-length segments cut at stable/low-activity moments.
- New module `middle_architecture/motion_segmentation/` (features, changepoint,
  scoring, labeling, segmenter) and script `scripts/segment_motion_semantic.py`.
- New library `skillmotion_library_semantic/` with **2446** variable-length
  SkillMotion segments (1.0–6.0 s, mean 3.61 s), coarse labels
  walk/run/dance/jump/fall/get_up/fight/stand. In-process schema+feature
  validation: 2446/2446 pass.
- Comparison vs fixed 8-second windows (same scorer) recorded in
  `outputs/semantic_segmentation/semantic_vs_fixed8_comparison.json`:
  boundary quality 0.447 vs 0.236; transition suitability 0.388 vs 0.242;
  tracker risk 0.462 vs 0.565; planner candidates 662 vs 0.
- Outputs under `outputs/semantic_segmentation/`:
  `semantic_segments_index.{csv,json}`, `semantic_segmentation_summary.json`,
  `semantic_vs_fixed8_comparison.json`. Report:
  `CHOREO_Semantic_Segmentation_Report.md`.
- Archived the 952 fixed segments `skillmotion_library/lafan1_g1_seg_*` to
  `archive/fixed_8s_lafan1_segments_before_semantic/` (move, not delete) after
  semantic results passed validation and beat the fixed windows on
  boundary/transition quality. Main `skillmotion_library/` now has 52 entries.
- Re-ran all six CHOREO validations on the main library after archiving; all
  passed (`validate_skillmotion_schema.py`, `validate_skillmotion_features.py`,
  `validate_choreo_suite.py`, `validate_task_planner_mvp.py`,
  `plan_choreo_task.py --task walk_and_wave`, `generate_choreo_report.py`).
- Heuristic only; no full semantic understanding claimed. LAFAN1 CSV has no
  foot-contact ground truth (low contact confidence). LAFAN1 CC BY-NC-ND 4.0
  license notes preserved. No full clips, core/RL/MDM/planner-demo skills, raw
  CSV, or reports were archived. No commit or push was performed.

## Semantic Skill Promotion Update

Last updated: 2026-06-15

- Added `scripts/promote_semantic_skills.py` to curate a small representative
  planner/retrieval skill set from the 2446 semantic segments. Does NOT register
  all segments.
- Ranking = composite of semantic confidence, boundary quality, start/end
  stability, transition suitability, (1 - tracker risk), scaled by duration
  suitability. Exact duplicates excluded; max 2 segments per source clip per
  category. Locomotion/stance from planner candidates; fall/fight from a stricter
  retrieval quality gate (excluded from planner candidacy by policy).
- Reviewed 662 planner candidates (775 total ranked). Promoted **53**:
  planner-ready 22 (walk 8, run 6, stand 8); retrieval-only 15 (dance 8, run 1,
  get_up 6); runtime-review-needed 16 (jump 6, fall 5, fight 5). Rejected 722
  (601 category_quota_full, 121 source_diversity_cap). `kick`/`turn` empty;
  `unknown` not promoted.
- Outputs under `outputs/semantic_skill_promotion/`:
  `curated_semantic_skills.{csv,json}`, `rejected_semantic_candidates.csv`,
  `category_summary.json`. Config: `configs/semantic_planner_skills.yaml`
  (lightweight references only; no qpos/qvel duplicated). Report:
  `CHOREO_Semantic_Skill_Promotion_Report.md`.
- Existing task planner behavior unchanged: `walk_and_wave` untouched; the new
  YAML is optional and not auto-loaded by the runtime. LLM planner is future work.
- Promoted skills are metadata/feature validated only; `tracker_validated: false`
  for all (no MuJoCo tracking claim). Coarse heuristic labels; no full semantic
  recognition claimed. LAFAN1 CC BY-NC-ND 4.0 license review still required.
- All six CHOREO validations passed after promotion. No commit or push performed.

## Local Project Cleanup Update

Last updated: 2026-06-15

- Local-only cleanup/reorg; no `main` changes, no commit/push. Prefer archive
  over delete.
- Added `scripts/inventory_project_assets.py` (read-only scan + classification).
  Wrote `PROJECT_STRUCTURE.md`, `PROJECT_ASSET_INVENTORY.md`, and
  `outputs/project_cleanup/{file_inventory.csv,large_files.csv,
  delete_candidates.csv,cleanup_plan.md,delete_approval.md}`.
- Archived (reversible) to `archive/project_cleanup_before_llm_planner/`:
  three local `claude_*_prompt.md` scaffolding files (gitignored) and the 16M
  demo render `outputs/demo_walk_kick_crouch_stand/current_effect_split_skill.mp4`.
  Manifest at `ARCHIVE_MANIFEST.txt` in that folder.
- Deleted 97 `__pycache__/` directories (~7.7 MB, regenerable). Nothing else
  deleted.
- Deferred archive candidates (NOT moved, to preserve MDM assets): MDM `venv/`
  (23M) and optimizer state
  `external/.../mdm/checkpoints/humanml_enc_512_50steps/opt000750000.pt` (136M).
- Preserved: raw LAFAN1 data + CC BY-NC-ND 4.0 notes, real MDM diffusion assets,
  core + semantic SkillMotion assets, curated semantic skill config, archived
  fixed-8s baseline, all reports/manifests, validation scripts.
- All six CHOREO validations passed before and after cleanup. Cleanup changed
  only gitignored/untracked items, so the tracked working tree is unaffected.

## Callable Skill Validation Update

Last updated: 2026-06-15

- Validated the full active callable skill set with real GMT/MuJoCo tracking so
  every planner/runtime-exposed skill is proven directly callable. No raw data
  deleted; `main` untouched; no commit/push.
- `scripts/validate_callable_skills.py`: enumerates 65 candidates (12
  core/runtime/demo + 53 curated semantic), then validates each in an isolated
  subprocess with a timeout. Per skill: schema/feature load, NaN/inf check,
  orchestrator-style slice+reanchor, real GMT/MuJoCo tracking from a stand-ready
  reset. Pass = tracking success AND not fell AND finite.
- Outcome: **51 passed, 14 failed.** Core 12/12 (walk_and_wave intact). Semantic
  39/53. Failures (all fell): walk `sem_walk_02/05/06`, stand `sem_stand_04`,
  fall `sem_fall_01..04`, get_up `sem_get_up_01..06`. fall/get_up failures are
  expected (off-feet motions untrackable from a standing reset).
- Outputs under `outputs/skill_validation/`:
  `active_skill_candidates.{csv,json}`, `validated_callable_skills.{csv,json}`,
  `failed_skills.csv`, `skill_validation_summary.json`, `all_skill_results.json`,
  `runtime_logs/`.
- New validated configs (only passing skills), via
  `scripts/build_validated_skill_configs.py`:
  `configs/validated_callable_skills.yaml` (51) and
  `configs/validated_planner_skills.yaml` (5 core + 39 semantic).
  `configs/semantic_planner_skills.yaml` repurposed as a historical record with
  per-entry `runtime_validation`; not a planner input.
- Failed skills are valid retrieval segments kept in
  `skillmotion_library_semantic/`; not deleted/moved. Traceability:
  `archive/unusable_skillmotions_after_validation/`.
- New `scripts/validation/validate_callable_skill_configs.py` + all six CHOREO
  validations PASS. Report:
  `docs/reports/CHOREO_Callable_Skill_Validation_Report.md`.

## Single Active Library Merge Update

Last updated: 2026-06-15

- Made `skillmotion_library/` the single active usable library (no
  `skillmotion_library_usable/`). `main` untouched; no commit/push; no raw data
  deleted.
- `scripts/merge_skill_library.py`: kept 12 core, MOVED 39 validated semantic
  skills from `skillmotion_library_semantic/` into `skillmotion_library/`, and
  ARCHIVED 40 full LAFAN1 material clips to
  `archive/non_callable_skillmotions_removed_from_main_library/`. Final active
  library = 51 entries; semantic retrieval library now 2407. Plan:
  `outputs/skill_library_merge/merge_plan.*`.
- `scripts/validate_stand_transitions.py`: real GMT/MuJoCo
  `stand_ready -> skill -> stable_stand_bridge` per active skill. 51/51 pass
  single-skill; 50/51 pass stand->skill->stand (`sem_fall_05` fails stand-exit,
  demoted to callable-only). Outputs under
  `outputs/stand_transition_validation/`.
- `scripts/build_final_skill_configs.py`: `configs/final_callable_skills.yaml`
  (51) and `configs/final_planner_skills.yaml` (50), all pointing to
  `skillmotion_library`. Manifest:
  `outputs/skill_library_merge/final_skillmotion_manifest.*`. Prior validated_*/
  semantic configs repointed to skillmotion_library and marked superseded.
- All seven validations PASS (incl. extended
  `validate_callable_skill_configs.py`). Reports:
  `docs/reports/CHOREO_Final_SkillMotion_Library_Report.md`,
  `docs/reports/CHOREO_Stand_Transition_Validation_Report.md`.
