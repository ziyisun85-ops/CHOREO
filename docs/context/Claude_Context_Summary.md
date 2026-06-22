# Claude Context Summary

Last updated: 2026-06-15
Branch: `20260613`

## Latest: General DiffusionMotionAdapter Refactor (COMPLETE / ADAPTER LAYER)

`DiffusionMotionAdapter` has been refactored from an MDM-only human-motion
adapter into a modular diffusion ingestion front end. The public MDM
upper-body-wave behavior is preserved, but raw outputs now pass through explicit
format detection, parser selection, canonical motion objects, and either
human-to-G1 retargeting or direct robot-qpos normalization.

- New modules:
  - `middle_architecture/source_adapters/diffusion_formats.py`
  - `middle_architecture/source_adapters/diffusion_parsers.py`
  - `middle_architecture/source_adapters/diffusion_retarget_registry.py`
  - `middle_architecture/source_adapters/robot_motion_normalizer.py`
- `diffusion_motion.py` now exposes `load_canonical_motion()` and
  `convert_file()` while keeping backward-compatible `load_raw_motion()`,
  `export_raw()`, `convert()`, and `export_skillmotion()`.
- Detection categories: `human_joints`, `smpl_or_body_params`, `robot_qpos`,
  `robot_joint_targets`, `robot_actions_or_commands`, and `unknown`.
- Supported conversion paths:
  - HumanML3D/MDM 22-joint positions -> `upper_body_wave_v1` retargeter ->
    SkillMotion.
  - Direct G1 robot qpos `(N,30)` with `robot=g1`, `joint_order=gmt_g1_23`,
    finite values, root quaternion, root height, XML joint limits, and qvel
    present or derivable -> `RobotMotionNormalizer` -> SkillMotion.
- Blocked cases stay explicit: unknown formats, SMPL/body params without a
  body-model/full-body retargeter, robot joint targets without root state, and
  action/command trajectories without rollout reconstruction.
- New example configs:
  - `configs/sources/diffusion_humanml3d_fixture.yaml`
  - `configs/sources/diffusion_robot_qpos_example.yaml`
  - `configs/sources/diffusion_unsupported_full_body.yaml`
  - `configs/sources/diffusion_unknown_format_example.yaml`
- Validation completed in this refactor:
  - `G:\App\Miniconda\envs\gmt\python.exe -m py_compile middle_architecture\source_adapters\diffusion_formats.py middle_architecture\source_adapters\diffusion_parsers.py middle_architecture\source_adapters\diffusion_retarget_registry.py middle_architecture\source_adapters\robot_motion_normalizer.py middle_architecture\source_adapters\diffusion_motion.py` PASS
  - `G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_adapter_smoke.py` PASS
  - `G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_diffusion_retarget_upper_body.py` PASS
  - `G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_schema.py` PASS
  - `G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_skillmotion_features.py` PASS
  - `G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_choreo_suite.py` PASS
  - `G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_task_planner_mvp.py` PASS
  - `G:\App\Miniconda\envs\gmt\python.exe scripts\validation\validate_callable_skill_configs.py` PASS
  - `G:\App\Miniconda\envs\gmt\python.exe scripts\plan_choreo_task.py --task walk_and_wave` PASS
  - `G:\App\Miniconda\envs\gmt\python.exe scripts\generate_choreo_report.py` PASS
  - `G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --sequence configs\sequences\demo_diffusion_mdm_wave_real.yaml --skills configs\skills_diffusion_mdm_real.yaml --motion-source skillmotion` PASS
  - `G:\App\Miniconda\envs\gmt\python.exe scripts\compare_registry_vs_skillmotion.py` PASS
  - `G:\App\Miniconda\envs\gmt\python.exe scripts\run_harness_sequence.py --motion-source skillmotion` PASS
  - `G:\App\Miniconda\envs\gmt\python.exe scripts\plan_choreo_task.py --task walk_and_wave --execute` PASS
- Important limitation remains: general ingestion does not mean full-body
  diffusion support. Full-body human diffusion, SMPL/body params, joint-target
  outputs without root, and action/command trajectories remain blocked until a
  valid conversion path exists.

## Latest: Single Active Library Merge + Stand-Transition Validation (COMPLETE)

`skillmotion_library/` is now the **single active usable SkillMotion library**
(no `skillmotion_library_usable/` created). `main` untouched; no commit/push; no
raw data deleted.

- Merge (`scripts/merge_skill_library.py`,
  `outputs/skill_library_merge/merge_plan.*`): kept 12 core, MOVED the 39
  validated semantic skills from `skillmotion_library_semantic/` into
  `skillmotion_library/`, and ARCHIVED the 40 full LAFAN1 material clips to
  `archive/non_callable_skillmotions_removed_from_main_library/`. Final library:
  **51 entries** (12 core + 39 semantic). Semantic retrieval library now 2407.
- Post-merge re-validation (`scripts/validate_stand_transitions.py`): real
  GMT/MuJoCo `stand_ready -> skill -> stable_stand_bridge` per skill.
  **51/51 pass single-skill; 50/51 pass stand→skill→stand.** Only `sem_fall_05`
  fails stand-exit (a fall ends off-feet) → demoted to callable-only, NOT
  archived. 0 single-skill failures → nothing archived in this step.
- Final configs (`scripts/build_final_skill_configs.py`, all point to
  `skillmotion_library`): `configs/final_callable_skills.yaml` (51) and
  `configs/final_planner_skills.yaml` (50 = 12 core + 38 semantic + stand_ready
  alias). Manifest: `outputs/skill_library_merge/final_skillmotion_manifest.*`.
- Prior configs (`validated_callable_skills.yaml`, `validated_planner_skills.yaml`,
  `semantic_planner_skills.yaml`) repointed to `skillmotion_library` for moved
  entries and marked `superseded_by` the final configs.
- `scripts/validation/validate_callable_skill_configs.py` extended to also
  validate the final configs. All 7 validations PASS (schema, features, choreo
  suite, task planner mvp, callable configs, plan walk_and_wave, generate report).
- Reports: `docs/reports/CHOREO_Final_SkillMotion_Library_Report.md`,
  `docs/reports/CHOREO_Stand_Transition_Validation_Report.md`.

## Earlier: Callable Skill Validation (COMPLETE)

Made the active callable skill set fully usable: validated every planner/runtime
exposed skill with **real GMT/MuJoCo tracking**, removed the unusable ones, and
produced clean validated configs. No raw data deleted; `main` untouched; no
commit/push.

- Enumerated **65** active callable candidates (12 core/runtime/demo + 53 curated
  semantic). Driver `scripts/validate_callable_skills.py` validates each in an
  isolated subprocess (timeout) through real GMT/MuJoCo tracking from a
  stand-ready reset; pass = tracking success AND not fell AND finite arrays.
- **51 passed / 14 failed.** Core 12/12 passed (so `walk_and_wave` is unchanged).
  Semantic 39/53. All 14 failures are semantic and fell during tracking:
  3 walk (`sem_walk_02/05/06`), 1 stand (`sem_stand_04`), 4 fall, 6 get_up.
  Key finding: 4 of 22 heuristic "planner-ready" snippets were NOT executable.
- Results: `outputs/skill_validation/{active_skill_candidates,
  validated_callable_skills,failed_skills,skill_validation_summary,
  all_skill_results}.*` + per-skill `runtime_logs/`.
- New configs (only passing skills): `configs/validated_callable_skills.yaml`
  (51) and `configs/validated_planner_skills.yaml` (5 core + 39 semantic),
  generated by `scripts/build_validated_skill_configs.py`.
- `configs/semantic_planner_skills.yaml` repurposed as a HISTORICAL record (not a
  planner input); every entry annotated with a real `runtime_validation` block;
  failures marked `validated_callable: false`; points to the validated config.
- Failed skills NOT deleted/moved: they are valid LAFAN1-derived retrieval
  segments that stay in `skillmotion_library_semantic/`; only their callable
  promotion is revoked. Traceability record:
  `archive/unusable_skillmotions_after_validation/`.
- New check `scripts/validation/validate_callable_skill_configs.py` (no failed
  skill leaks; walk_and_wave primitives validated). All 6 CHOREO validations +
  this new one PASS. Report: `docs/reports/CHOREO_Callable_Skill_Validation_Report.md`.

## Earlier: Local Project Cleanup (COMPLETE)

Decluttered/organized local assets without touching `main` or committing.

- Docs: `PROJECT_STRUCTURE.md`, `PROJECT_ASSET_INVENTORY.md`; machine-readable
  inventory via `scripts/inventory_project_assets.py` ->
  `outputs/project_cleanup/{file_inventory,large_files,delete_candidates}.csv`,
  plus `cleanup_plan.md` and `delete_approval.md`.
- ARCHIVED (reversible) -> `archive/project_cleanup_before_llm_planner/`:
  3 local `claude_*_prompt.md` scaffolding files + the 16M demo mp4
  `outputs/demo_walk_kick_crouch_stand/current_effect_split_skill.mp4`.
- DELETED: 97 `__pycache__/` dirs (~7.7 MB, regenerable). Nothing else deleted.
- DEFERRED archive candidates (NOT moved, to preserve MDM assets): MDM `venv/`
  (23M) and optimizer state `opt000750000.pt` (136M).
- Cleanup touched only gitignored/untracked junk, so the tracked working tree is
  unchanged by it. All 6 CHOREO validations PASS before and after cleanup.

## Earlier: Semantic Skill Promotion (COMPLETE)

Curated a small representative planner/retrieval skill set from the 2446 heuristic
semantic segments. Did NOT register all segments.

- Script: `scripts/promote_semantic_skills.py` (reads
  `outputs/semantic_segmentation/semantic_segments_index.json`).
- Ranking: composite of semantic confidence, boundary quality, start/end
  stability, transition suitability, (1 - tracker risk), scaled by a
  duration-suitability factor; exact duplicates excluded; max 2 segments per
  source clip per category.
- Reviewed: 662 planner candidates (775 total ranked incl. fall/fight retrieval
  pool). **Promoted 53** (planner-ready 22 = walk8/run6/stand8; retrieval-only 15
  = dance8/run1/get_up6; runtime-review-needed 16 = jump6/fall5/fight5).
  Rejected 722 (601 category_quota_full + 121 source_diversity_cap).
- `kick`/`turn` categories empty (no LAFAN1 label maps; honest). `unknown` not promoted.
- Outputs: `outputs/semantic_skill_promotion/{curated_semantic_skills.csv,
  curated_semantic_skills.json, rejected_semantic_candidates.csv,
  category_summary.json}`, `configs/semantic_planner_skills.yaml` (lightweight
  references, no qpos/qvel copied), `CHOREO_Semantic_Skill_Promotion_Report.md`.
- Planner behavior UNCHANGED: `walk_and_wave` untouched; YAML is optional, not
  auto-loaded by the runtime; LLM planner is future work.
- Promoted skills are metadata/feature validated only, NOT MuJoCo tracking-tested
  (`tracker_validated: false` for all). All 6 CHOREO validations PASS.

## Earlier Goal: Semantic Segmentation (COMPLETE)

Implemented and ran a heuristic **semantic-level** motion segmentation pipeline
for LAFAN1 G1 material, compared it against the fixed 8-second segments, and
archived the old fixed segments after the semantic results passed validation and
beat them on boundary/transition quality.

This is heuristic (stability/contact/velocity/pose-change/heading-change)
segmentation. It does NOT claim full semantic understanding.

## Outcome

- Semantic library `skillmotion_library_semantic/`: **2446** variable-length
  segments (1.0–6.0 s, mean 3.61 s) across labels
  walk/run/dance/jump/fall/get_up/fight/stand. Validation pass rate **1.0**.
- Comparison vs fixed 8s windows (same scorer, 1082 windows):
  - boundary quality 0.4474 vs 0.2355
  - transition suitability 0.3881 vs 0.2416
  - start/end stability 0.355/0.338 vs 0.190/0.171
  - tracker risk 0.4621 vs 0.5653 (lower is better)
  - planner candidates 662 vs 0
- Archival executed: moved **952** `skillmotion_library/lafan1_g1_seg_*` to
  `archive/fixed_8s_lafan1_segments_before_semantic/`. Main library now 52 entries.
- All 6 CHOREO validations PASS on the main library after archiving.

## Decisions Made

- Semantic output dir `skillmotion_library_semantic/` is separate from the
  validated main `skillmotion_library/`.
- Reused `make_lafan1_skillmotion_from_rows` for honest CSV->qpos/qvel/features;
  only segmentation boundaries are new.
- Method id: `stability_contact_changepoint_v1`.
- Variable-length via rest-valley change points; min 1.0s, max 6.0s @ 30fps.
- `segmentation:` metadata injected as top-level key (load_skillmotion tolerates
  extra keys) and mirrored under `semantics.segmentation`.
- Fixed-8s comparison computed from the same CSVs + same scoring module
  (240-frame non-overlapping windows = 1082 windows) for an apples-to-apples
  comparison; stored fixed library was a 952-window capped subset.
- Archival authorized iff semantic better on boundary+transition AND pass
  rate >= 0.999. Both true.

## Files Created

- `middle_architecture/motion_segmentation/` (`__init__`, `features.py`,
  `changepoint.py`, `scoring.py`, `labeling.py`, `segmenter.py`)
- `scripts/segment_motion_semantic.py`
- `skillmotion_library_semantic/` (2446 entries)
- `outputs/semantic_segmentation/semantic_segments_index.csv`
- `outputs/semantic_segmentation/semantic_segments_index.json`
- `outputs/semantic_segmentation/semantic_segmentation_summary.json`
- `outputs/semantic_segmentation/semantic_vs_fixed8_comparison.json`
- `CHOREO_Semantic_Segmentation_Report.md`
- `archive/fixed_8s_lafan1_segments_before_semantic/` (952 archived segments)

## Validation Results (main library, after archiving)

```
validate_skillmotion_schema.py     PASS
validate_skillmotion_features.py   PASS
validate_choreo_suite.py           PASS
validate_task_planner_mvp.py       PASS
plan_choreo_task.py --task walk_and_wave   PASS
generate_choreo_report.py          PASS
```
Semantic library in-process schema+feature validation: 2446/2446 PASS.

## Constraints Honored

- Old segments archived (moved), never permanently deleted.
- Main library not overwritten before validation; only the fixed-8s seg subset
  was moved out after validation passed.
- No motions fabricated. `main` not modified. No commit / push.
- LAFAN1 CC BY-NC-ND 4.0 license notes preserved in metadata + report.
- No full clips, core skills, RL/MDM SkillMotion, planner demos, raw CSV, or
  reports archived.
- No claim of full semantic understanding; heuristic only.

## Current Blockers

None. Task complete.

## Next Required Actions (optional / future)

- Optional: run targeted MuJoCo/GMT tracking on top planner-candidate semantic
  segments before promoting any to runtime/planner skills.
- Optional: register selected semantic segments into the planner index.
- Restore path documented if fixed segments are ever needed back.
