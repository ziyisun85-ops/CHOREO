# CHOREO Motion Library Expansion Report

Last updated: 2026-06-15
Branch: `20260613`

## Executive Summary

The CHOREO qpos-clip motion library expansion target is reached.

Current verified usable qpos-clip SkillMotions:

- Unique counted qpos-clip SkillMotions: 1000
- Valid qpos-clip SkillMotion entries present: 1001
- Duplicate valid qpos-clip entries excluded from count: 1
- SkillMotion entries total: 1004
- Remaining gap to 1000: 0

No placeholders, RL rollout motions, diffusion-generated motions, corrupted
entries, mirrored duplicate sources, or duplicate qpos/qvel payloads are
counted.

## Current Branch and Git State

- Current branch: `20260613`
- `main` was not modified.
- No commit or push was performed.
- The worktree was dirty before this expansion pass and remains dirty.

## Count Policy

A SkillMotion is counted only if all of the following are true:

- `metadata.yaml`, `qpos.npy`, `qvel.npy`, and `features.npz` exist.
- `metadata.yaml` has `source.type: qpos_clip`.
- `qpos.npy` has shape `(N, 30)` with `N > 0`.
- `qvel.npy` has shape `(N, 29)` and the same frame count as `qpos.npy`.
- qpos and qvel arrays are finite.
- The entry passes the current SkillMotion schema/load and feature validation
  path.
- The qpos/qvel payload is not a duplicate of another counted entry.

Duplicate removal uses SHA-256 over the raw bytes of `qpos.npy` plus
`qvel.npy`. The first entry observed for a hash is counted; later entries with
the same hash remain usable runtime aliases but are not counted toward the
1000-motion target.

## Completed Batches

### Local Qpos Batch

Three previously unused local qpos clips were added:

- `dance` from `assets/motions/dance.pkl`
- `dance_waltz` from `assets/motions/dance_waltz.pkl`
- `kick_walk` from `assets/motions/kick_walk.pkl`

### LAFAN1 Full-Clip Batch

Accessible source:

- `lvhaidong/LAFAN1_Retargeting_Dataset`
- URL: `https://huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset`

Downloaded and converted:

- 40 `g1/*.csv` files
- 40 full-clip SkillMotion entries
- 40 unique counted qpos-clip SkillMotions

CSV conversion:

- Input format: 30 FPS, 36 columns, root `XYZQXQYQZQW` plus 29 G1 joints.
- Output format: CHOREO/GMT `qpos` `(N, 30)` and `qvel` `(N, 29)`.
- Joint mapping: keep the current `gmt_g1_23` joint order and drop the six
  wrist DOFs unsupported by the current GMT 23DOF model.

### LAFAN1 Non-Overlapping Segment Batch

To reach 1000 without fabricating or duplicating motions, long real LAFAN1 G1
CSV clips were split into non-overlapping 240-frame windows:

- Segment length: 240 frames at 30 FPS, about 8 seconds.
- Overlap: none.
- Segment entries generated: 952.
- Counted unique segment entries: 952.
- Naming pattern: `lafan1_g1_seg_*`.
- Provenance: every segment `metadata.yaml` records the original CSV plus exact
  `[source_frame_start, source_frame_end)` frame range.

These segments are real qpos clips derived from non-overlapping source frame
ranges, not placeholders or synthetic motions.

## Current Count

Counted unique qpos-clip SkillMotions:

- 5 original unique local qpos clips
- 3 newly added local qpos clips
- 40 LAFAN1 full-clip qpos clips
- 952 LAFAN1 non-overlapping qpos subclips

Total counted: 1000.

Valid but not counted because duplicate:

- `stand_up` duplicates `stable_stand_bridge` by qpos/qvel hash.

Not counted because they are not qpos-clip sources:

- `rl_stabilize_stand` (`source.type: rl_rollout`)
- `diffusion_wave_right_hand` (`source.type: diffusion_generated`)
- `diffusion_mdm_wave_right_hand` (`source.type: diffusion_generated`)

## Files Added or Updated

- `configs/sources/qpos_clip_import.yaml`
- `configs/skills.yaml`
- `middle_architecture/source_adapters/lafan1_csv_clip.py`
- `scripts/convert_lafan1_csv_to_skillmotion.py`
- `scripts/segment_lafan1_csv_to_skillmotion.py`
- `scripts/validation/validate_lafan1_csv_adapter.py`
- `scripts/validation/validate_lafan1_segment_export.py`
- `scripts/validation/validate_qpos_clip_adapter.py`
- `scripts/validation/validate_skillmotion_features.py`
- `skillmotion_library/dance/`
- `skillmotion_library/dance_waltz/`
- `skillmotion_library/kick_walk/`
- `skillmotion_library/lafan1_g1_*/`
- `skillmotion_library/lafan1_g1_seg_*/`
- `Codex_Context_Summary.md`
- `CHOREO_Motion_Library_Report.md`
- `outputs/motion_library_expansion/manifest.csv`
- `outputs/motion_library_expansion/summary.json`
- `outputs/motion_library_expansion/failed_clips.csv`

## Validation Results

Final validation commands passed:

```bash
python scripts/validation/validate_skillmotion_schema.py
python scripts/validation/validate_skillmotion_features.py
python scripts/validation/validate_choreo_suite.py
python scripts/validation/validate_task_planner_mvp.py
python scripts/plan_choreo_task.py --task walk_and_wave
```

Additional batch validation:

```bash
python scripts/validation/validate_lafan1_csv_adapter.py
python scripts/validation/validate_lafan1_segment_export.py
python scripts/segment_lafan1_csv_to_skillmotion.py --dataset-root external\motion_sources\datasets\lafan1_retargeting_lvhaidong --output skillmotion_library --window-frames 240 --max-segments 952
```

The final `summary.json` records these commands as passed.
`validate_choreo_suite.py` continues to cover the default CHOREO demo path,
qpos adapter validation, motion resolver, task planner MVP, full-library
feature validation, tracker adapter parity, execution monitor validation, and
default harness sequence.

## License and Source Notes

- The converted external source is `lvhaidong/LAFAN1_Retargeting_Dataset`.
- Its README states the original LAFAN1 source data is licensed under Creative
  Commons Attribution-NonCommercial-NoDerivatives 4.0.
- The converted local SkillMotion derivatives should not be redistributed
  without explicit license review.
- LAFAN1 mirrors found on Hugging Face/GitHub are treated as duplicate sources
  and are not counted again.

## Known Issues

- LAFAN1 CSV clips do not include `local_body_pos`; foot-contact features are
  lower confidence than existing GMT pkl clips.
- Many dynamic clips naturally have low-confidence entry or exit windows.
  Current validation records these as metadata warnings, not failures.
- The LAFAN1 segment library is useful for qpos-clip coverage, but semantic
  labels remain inherited from source filenames rather than task-level natural
  language descriptions.

## Next Actions

1. Review license implications before committing or distributing converted
   LAFAN1-derived SkillMotion files.
2. Do not commit or push unless explicitly asked.
