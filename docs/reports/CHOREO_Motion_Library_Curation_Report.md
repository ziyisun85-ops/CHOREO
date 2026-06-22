# CHOREO Motion Library Curation Report

Last updated: 2026-06-15
Branch: `20260613`

## Executive Summary

The existing 1000-scale SkillMotion library has been indexed and curated without expanding the library.
The curation separates reusable data assets from runtime or planner skill candidates.
Full LAFAN1 clips are treated as semantic motion assets; 8-second LAFAN1 windows are treated as material snippets, not complete high-level task skills.

## Counts

- Total SkillMotion entries: 1004
- Total qpos-clip SkillMotions: 1001
- Full clips: 52
- 8-second LAFAN1 segments: 952
- Full LAFAN1 semantic clips: 40
- Recommended runtime skill candidates: 10
- Recommended planner skill candidates: 9
- Duplicate motions: 1

Source type counts:
- `diffusion_generated`: 2
- `qpos_clip`: 1001
- `rl_rollout`: 1

Semantic coarse label counts:
- `crouch`: 2
- `dance`: 198
- `fight`: 155
- `get_up`: 122
- `jump`: 93
- `kick`: 2
- `run`: 192
- `stand`: 1
- `walk`: 237
- `wave`: 2

## Generated Artifacts

- `outputs/motion_library_curation/skillmotion_index.csv`
- `outputs/motion_library_curation/skillmotion_index.json`
- `outputs/motion_library_curation/recommended_runtime_skills.yaml`
- `outputs/motion_library_curation/recommended_planner_skills.yaml`

## Validation Results

The curation pass completed with these commands passing:

```bash
python scripts/validation/validate_skillmotion_schema.py
python scripts/validation/validate_skillmotion_features.py
python scripts/validation/validate_choreo_suite.py
python scripts/validation/validate_task_planner_mvp.py
python scripts/plan_choreo_task.py --task walk_and_wave
python scripts/generate_choreo_report.py
```

`skillmotion_index.json` records the same command statuses. No MuJoCo tracking
stability is claimed for entries whose tracker audit remains `not_run`.

## Recommendation Policy

- Every entry is indexed with duration, displacement, speed, heading, joint velocity, contact summary, stability, transition suitability, tracker risk, semantic label, and suitability flags.
- Data and retrieval candidates are broader than runtime candidates.
- Runtime candidates must be valid, non-duplicate, non-corrupted, non-segment entries with conservative risk and boundary scores.
- Planner candidates must also have a clear task-level semantic label and represent a complete primitive rather than an arbitrary middle segment.
- `tracker_risk_score` is a heuristic from reference statistics and metadata. It is not a MuJoCo tracking pass/fail result.
- `tracker_audit_status: not_run` means no tracking-stability claim is made.

## Top Recommended Runtime Skills By Category

- `crouch`: crouch_down, crouchwalk_bridge
- `dance`: dance_waltz, dance
- `kick`: kick_walk, kick_leg
- `stand`: rl_stabilize_stand
- `walk`: stable_stand_bridge, walk_forward
- `wave`: diffusion_mdm_wave_right_hand

## Top Recommended Planner Skills By Category

- `crouch`: crouch_down
- `dance`: dance_waltz, dance
- `kick`: kick_walk, kick_leg
- `stand`: rl_stabilize_stand
- `walk`: stable_stand_bridge, walk_forward
- `wave`: diffusion_mdm_wave_right_hand

## Recommended Runtime Skill Candidates
| name | semantic_coarse_label | source_type | duration_s | transition_suitability_score | tracker_risk_score | tracker_audit_status |
| --- | --- | --- | --- | --- | --- | --- |
| rl_stabilize_stand | stand | rl_rollout | 3.98 | 0.9966 | 0.0028 | generated_by_gmt_g1_rollout |
| crouch_down | crouch | qpos_clip | 5.0667 | 0.9486 | 0.0661 | validated_adapter_parity |
| dance_waltz | dance | qpos_clip | 8.0901 | 0.9045 | 0.1446 | not_run |
| diffusion_mdm_wave_right_hand | wave | diffusion_generated | 3.98 | 0.851 | 0.084 | not_run |
| stable_stand_bridge | walk | qpos_clip | 7.4167 | 0.8405 | 0.1178 | validated_adapter_parity |
| crouchwalk_bridge | crouch | qpos_clip | 7.5834 | 0.7014 | 0.2413 | validated_adapter_parity |
| kick_walk | kick | qpos_clip | 9.7084 | 0.6714 | 0.2985 | not_run |
| kick_leg | kick | qpos_clip | 6.6918 | 0.6637 | 0.222 | validated_adapter_parity |
| dance | dance | qpos_clip | 23.0 | 0.6109 | 0.2886 | not_run |
| walk_forward | walk | qpos_clip | 39.125 | 0.4926 | 0.3835 | validated_adapter_parity |

## Recommended Planner Skill Candidates
| name | semantic_coarse_label | source_type | duration_s | transition_suitability_score | tracker_risk_score | tracker_audit_status |
| --- | --- | --- | --- | --- | --- | --- |
| crouch_down | crouch | qpos_clip | 5.0667 | 0.9486 | 0.0661 | validated_adapter_parity |
| dance_waltz | dance | qpos_clip | 8.0901 | 0.9045 | 0.1446 | not_run |
| dance | dance | qpos_clip | 23.0 | 0.6109 | 0.2886 | not_run |
| kick_walk | kick | qpos_clip | 9.7084 | 0.6714 | 0.2985 | not_run |
| kick_leg | kick | qpos_clip | 6.6918 | 0.6637 | 0.222 | validated_adapter_parity |
| rl_stabilize_stand | stand | rl_rollout | 3.98 | 0.9966 | 0.0028 | generated_by_gmt_g1_rollout |
| stable_stand_bridge | walk | qpos_clip | 7.4167 | 0.8405 | 0.1178 | validated_adapter_parity |
| walk_forward | walk | qpos_clip | 39.125 | 0.4926 | 0.3835 | validated_adapter_parity |
| diffusion_mdm_wave_right_hand | wave | diffusion_generated | 3.98 | 0.851 | 0.084 | not_run |

## Risky Or Unstable Motions

Highest tracker-risk entries:
| name | semantic_coarse_label | clip_kind | tracker_risk_score | risk_notes |
| --- | --- | --- | --- | --- |
| lafan1_g1_fight1_subject2 | fight | full_clip | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; dynamic/high-risk semantic label: fight; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_fight1_subject3 | fight | full_clip | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; dynamic/high-risk semantic label: fight; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_fightandsports1_subject1 | fight | full_clip | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; dynamic/high-risk semantic label: fight; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_jumps1_subject2 | jump | full_clip | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; dynamic/high-risk semantic label: jump; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0003_dance1_subject1_000720_000960 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0004_dance1_subject1_000960_001200 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0005_dance1_subject1_001200_001440 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0007_dance1_subject1_001680_001920 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0009_dance1_subject1_002160_002400 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0010_dance1_subject1_002400_002640 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0011_dance1_subject1_002640_002880 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0012_dance1_subject1_002880_003120 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0013_dance1_subject1_003120_003360 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0014_dance1_subject1_003360_003600 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0015_dance1_subject1_003600_003840 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0021_dance1_subject2_001200_001440 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0025_dance1_subject2_002160_002400 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0029_dance1_subject2_003120_003360 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0051_dance2_subject1_000720_000960 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0052_dance2_subject1_000960_001200 | dance | 8s_segment | 1.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |

Lowest boundary-stability entries:
| name | semantic_coarse_label | clip_kind | start_state_stability_score | end_state_stability_score | risk_notes |
| --- | --- | --- | --- | --- | --- |
| lafan1_g1_seg_0005_dance1_subject1_001200_001440 | dance | 8s_segment | 0.2607 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0009_dance1_subject1_002160_002400 | dance | 8s_segment | 0.1619 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0058_dance2_subject1_002400_002640 | dance | 8s_segment | 0.1109 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0059_dance2_subject1_002640_002880 | dance | 8s_segment | 0.1945 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0061_dance2_subject1_003120_003360 | dance | 8s_segment | 0.0882 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0068_dance2_subject1_004800_005040 | dance | 8s_segment | 0.0 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0070_dance2_subject1_005280_005520 | dance | 8s_segment | 0.1031 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0094_dance2_subject2_004320_004560 | dance | 8s_segment | 0.0 | 0.1094 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0098_dance2_subject2_005280_005520 | dance | 8s_segment | 0.0 | 0.2236 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0150_dance2_subject4_004320_004560 | dance | 8s_segment | 0.2394 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0219_fallandgetup1_subject4_002400_002640 | get_up | 8s_segment | 0.0 | 0.4362 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0230_fallandgetup1_subject5_000000_000240 | get_up | 8s_segment | 0.6498 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0243_fallandgetup1_subject5_003120_003360 | get_up | 8s_segment | 0.0357 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0270_fallandgetup2_subject2_004560_004800 | get_up | 8s_segment | 0.3796 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0305_fight1_subject2_000480_000720 | fight | 8s_segment | 0.0 | 0.1069 | LAFAN1 CSV has no local_body_pos/contact confidence; dynamic/high-risk semantic label: fight; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0309_fight1_subject2_001440_001680 | fight | 8s_segment | 0.1093 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; dynamic/high-risk semantic label: fight; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0312_fight1_subject2_002160_002400 | fight | 8s_segment | 0.0346 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; dynamic/high-risk semantic label: fight; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0320_fight1_subject2_004080_004320 | fight | 8s_segment | 0.0864 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; dynamic/high-risk semantic label: fight; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0359_fight1_subject3_006240_006480 | fight | 8s_segment | 0.0394 | 0.0 | LAFAN1 CSV has no local_body_pos/contact confidence; dynamic/high-risk semantic label: fight; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |
| lafan1_g1_seg_0360_fight1_subject3_006480_006720 | fight | 8s_segment | 0.0 | 0.2617 | LAFAN1 CSV has no local_body_pos/contact confidence; dynamic/high-risk semantic label: fight; GMT tracker audit not run; recommendation is not a tracking-stability claim; high tracker risk score |

## Duplicate Motions

| name | duplicate_of | source_type | original_asset |
| --- | --- | --- | --- |
| stand_up | stable_stand_bridge | qpos_clip | assets/motions/walk_stand.pkl |

## LAFAN1 Curation Notes

- The LAFAN1-derived set contains 40 full semantic clips and 952 non-overlapping 8-second material snippets.
- Full clips include dance, walk, run, sprint, jump, fight, and fall/get-up categories.
- 8-second segments are useful for retrieval, training, statistics, and future matching, but they are not recommended as top-level planner primitives by default.
- LAFAN1 CSV clips do not include local body positions, so contact confidence is unavailable in the current feature extractor.
- lvhaidong/LAFAN1_Retargeting_Dataset README states the original LAFAN1 source data is CC BY-NC-ND 4.0; review before committing, publishing, or redistributing converted SkillMotion derivatives.

## Current Limitations

- Semantic labels are coarse filename/metadata heuristics, not general language understanding.
- The curation does not claim arbitrary natural-language planning.
- The curation does not claim MuJoCo tracking stability unless an entry has a specific tracker audit status from an actual validation.
- Full-body diffusion-to-G1 retargeting remains incomplete; the real MDM entry is upper-body right-hand wave only.
- Synthetic diffusion fixture remains validation-only.
- Planner integration should consume the recommended YAMLs selectively; do not blindly register all LAFAN1 segments.

## Next Steps Before LLM Planner Integration

1. Manually review and, where needed, render preview videos for the highest-value full LAFAN1 clips.
2. Run targeted MuJoCo/GMT tracking tests before promoting any LAFAN1-derived clip to runtime or planner skill status.
3. Add curated aliases only for complete task primitives with stable transition boundaries.
4. Keep LLM planner work downstream of this curated index so it retrieves from explicit skill metadata instead of raw filenames.
5. Resolve LAFAN1 license questions before committing or distributing converted derivatives.
