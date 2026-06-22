# CHOREO Report

> Manually maintained repository report. Reflects the verified architecture and
> the `demo_walk_kick_crouch_stand` runtime artifacts after the latest cleanup
> (2026-06-23). The figures below were captured from a real
> `scripts/run_harness_sequence.py` run; refresh them by re-running the harness
> (see §9) and updating this file by hand. Extended narrative lives in
> `Documentation.md`.

## 1. Header

- Snapshot captured: `2026-06-16T00:17:07` (harness run); report maintained `2026-06-23`
- Git branch: `20260613`
- Task: `demo_walk_kick_crouch_stand`
- Runtime source: `scripts/run_harness_sequence.py` (real GMT/MuJoCo)
- Data sources:
  - `outputs/demo_walk_kick_crouch_stand/execution_log.json` (skillmotion_run): 2026-06-16T00:16:33.744543
  - `skillmotion_library` (skillmotion_library): 2026-06-15T20:04:44.617983
  - `outputs/demo_walk_rl_stand_kick/execution_log.json` (rl_demo_run): 2026-06-14T14:37:34.110492

## 2. Executive Summary

- SkillMotion runtime success: **yes**
- SkillMotion runtime segments: **9**
- Warnings: 1 total (1 known baseline, 0 unexpected)
  - KNOWN: `skill_003_crouch_down` `low_success_margin` (value 0.2813 vs threshold 0.3000, motion_source=skillmotion) -- expected baseline warning; segment is above the 0.25 success criterion but below the conservative 0.30 warning threshold
- Recovery events recorded: 1
- RL SkillMotion demo (`demo_walk_rl_stand_kick`) success: **yes** (rows labeled `skillmotion_rl_demo` in sections 4-5)

## 3. SkillMotion-only Runtime

- Runtime log: `outputs/demo_walk_kick_crouch_stand/execution_log.json`
- Runtime source: `skillmotion_library` only.
- Legacy qpos/pkl clips are offline import sources, not runtime motion sources.

## 4. Per-Segment Results

| Segment | Path | Status | Success | Entry frame | Margin | MAJE | Max |pitch| | Contact consistency | Warnings |
|---|---|---|---|---|---|---|---|---|---|
| stabilization_000_stand_ready | skillmotion | OK | yes | 0 | 0.5694 | 0.0512 | 0.0652 | 1.0000 |  |
| skill_001_walk_forward | skillmotion | OK | yes | 60 | 0.5550 | 0.0667 | 0.1048 | 0.9649 |  |
| transition_001_walk_forward_to_kick_leg_body | skillmotion | OK | yes | 0 | 0.5495 | 0.0608 | 0.1277 | 0.9689 |  |
| transition_001_walk_forward_to_kick_leg_post | skillmotion | OK | yes | not_available | 0.5488 | 0.0524 | 0.1864 | 0.9605 |  |
| skill_002_kick_leg | skillmotion | OK | yes | 0 | 0.5040 | 0.0870 | 0.7147 | 0.9759 |  |
| transition_002_kick_leg_to_crouch_down | skillmotion | OK | yes | not_available | 0.5774 | 0.0607 | 0.1471 | 1.0000 |  |
| skill_003_crouch_down | skillmotion | WARN | yes | 60 | 0.2813 | 0.0959 | 0.1474 | 0.9950 | low_success_margin |
| transition_003_crouch_down_to_stand_up | skillmotion | OK | yes | not_available | 0.5813 | 0.0503 | 0.0975 | 0.9839 |  |
| skill_004_stand_up | skillmotion | OK | yes | 9 | 0.5514 | 0.0608 | 0.1232 | 0.9760 |  |
| stabilization_000_stand_ready | skillmotion_rl_demo | OK | yes | 0 | 0.5694 | 0.0512 | 0.0652 | 1.0000 |  |
| skill_001_walk_forward | skillmotion_rl_demo | OK | yes | 60 | 0.5568 | 0.0693 | 0.1048 | 0.9621 |  |
| transition_001_walk_forward_to_rl_stabilize_stand_body | skillmotion_rl_demo | OK | yes | 0 | 0.5491 | 0.0613 | 0.1286 | 0.9714 |  |
| transition_001_walk_forward_to_rl_stabilize_stand_post | skillmotion_rl_demo | OK | yes | not_available | 0.5721 | 0.0319 | 0.1161 | 0.9737 |  |
| skill_002_rl_stabilize_stand | skillmotion_rl_demo | OK | yes | 60 | 0.5742 | 0.0299 | 0.0701 | 0.9781 |  |
| transition_002_rl_stabilize_stand_to_kick_leg | skillmotion_rl_demo | OK | yes | not_available | 0.5518 | 0.0511 | 0.1660 | 0.9737 |  |
| skill_003_kick_leg | skillmotion_rl_demo | OK | yes | 0 | 0.5017 | 0.0882 | 0.7090 | 0.9759 |  |

Full columns: `outputs/choreo_report/segment_table.csv`

## 5. Transition Diagnostics

| Segment | Path | Plan decision | Interp | Frames | Seam vel Δ | Peak jerk | AUJ | Phase compat |
|---|---|---|---|---|---|---|---|---|
| transition_001_walk_forward_to_kick_leg_body | skillmotion | keep_bridge_not_stand_ready | not_available | not_available | not_available | not_available | not_available | not_available |
| transition_001_walk_forward_to_kick_leg_post | skillmotion | keep_bridge_not_stand_ready | hermite | 24 | 0.0127 | 2.7643 | 1.8449 | 0.9968 |
| transition_002_kick_leg_to_crouch_down | skillmotion | keep_config_interpolation | hermite | 24 | 0.0170 | 3.9028 | 1.2891 | 0.9958 |
| transition_003_crouch_down_to_stand_up | skillmotion | keep_config_interpolation | hermite | 20 | 0.0356 | 2.6930 | 1.4383 | 0.9911 |
| transition_001_walk_forward_to_rl_stabilize_stand_body | skillmotion_rl_demo | keep_bridge_not_stand_ready | not_available | not_available | not_available | not_available | not_available | not_available |
| transition_001_walk_forward_to_rl_stabilize_stand_post | skillmotion_rl_demo | keep_bridge_not_stand_ready | hermite | 24 | 0.0059 | 1.1084 | 0.7335 | 0.9985 |
| transition_002_rl_stabilize_stand_to_kick_leg | skillmotion_rl_demo | keep_config_interpolation | hermite | 24 | 0.0100 | 2.0289 | 1.3503 | 0.9975 |

Full columns: `outputs/choreo_report/transition_table.csv`

## 6. SkillMotion Metadata

| Entry | Source | Asset | Skill type | Recovery tag | Safe state | Frames | DOF | Entry window | Exit window | Low confidence |
|---|---|---|---|---|---|---|---|---|---|---|
| crouch_down | qpos_clip | assets/motions/squat.pkl | locomotion | normal | not_available | 304 | 23 | 0-30 | 252-304 | no |
| crouchwalk_bridge | qpos_clip | assets/motions/crouchwalk_stand.pkl | stabilization | normal | not_available | 227 | 23 | 0-10 | 217-227 | yes |
| dance | qpos_clip | assets/motions/dance.pkl | locomotion | normal | not_available | 690 | 23 | 0-10 | 680-690 | yes |
| dance_waltz | qpos_clip | assets/motions/dance_waltz.pkl | locomotion | normal | not_available | 269 | 23 | 0-32 | 218-269 | no |
| diffusion_mdm_wave_right_hand | diffusion_generated | external\motion_sources\diffusion_models\mdm\generated\results.npy | upper_body_gesture | normal | not_available | 199 | 23 | 0-10 | 178-199 | yes |
| diffusion_wave_right_hand | diffusion_generated | synthetic_fixture://humanml3d_wave_right_hand_v1 | upper_body_gesture | normal | not_available | 149 | 23 | 0-129 | 143-149 | no |
| kick_leg | qpos_clip | assets/motions/airkick_stand.pkl | locomotion | dynamic | not_available | 200 | 23 | 0-10 | 192-200 | yes |
| kick_walk | qpos_clip | assets/motions/kick_walk.pkl | locomotion | normal | not_available | 291 | 23 | 0-10 | 260-291 | yes |
| lafan1_g1_sem_0074_dance1_subject3_000043_000084 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\dance1_subject3.csv | full_body | normal | not_available | 41 | 23 | 0-41 | 0-41 | no |
| lafan1_g1_sem_0075_dance1_subject3_000084_000152 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\dance1_subject3.csv | full_body | normal | not_available | 68 | 23 | 0-7 | 39-68 | no |
| lafan1_g1_sem_0114_dance2_subject1_000339_000393 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\dance2_subject1.csv | full_body | normal | not_available | 54 | 23 | 0-54 | 0-54 | no |
| lafan1_g1_sem_0173_dance2_subject2_000055_000150 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\dance2_subject2.csv | full_body | normal | not_available | 95 | 23 | 0-95 | 0-95 | no |
| lafan1_g1_sem_0235_dance2_subject3_000126_000206 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\dance2_subject3.csv | full_body | normal | not_available | 80 | 23 | 0-80 | 0-80 | no |
| lafan1_g1_sem_0303_dance2_subject4_000142_000191 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\dance2_subject4.csv | full_body | normal | not_available | 49 | 23 | 0-49 | 0-49 | no |
| lafan1_g1_sem_0366_dance2_subject4_006701_006771 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\dance2_subject4.csv | full_body | normal | not_available | 70 | 23 | 0-70 | 0-70 | no |
| lafan1_g1_sem_0367_dance2_subject5_000000_000108 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\dance2_subject5.csv | full_body | normal | not_available | 108 | 23 | 0-10 | 22-108 | yes |
| lafan1_g1_sem_0574_fallandgetup2_subject2_001363_001494 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\fallAndGetUp2_subject2.csv | full_body | dynamic | not_available | 131 | 23 | 0-12 | 121-131 | yes |
| lafan1_g1_sem_0801_fight1_subject5_000000_000052 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\fight1_subject5.csv | full_body | dynamic | not_available | 52 | 23 | 0-6 | 12-52 | no |
| lafan1_g1_sem_0869_fightandsports1_subject1_000000_000079 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\fightAndSports1_subject1.csv | full_body | dynamic | not_available | 79 | 23 | 0-10 | 22-79 | yes |
| lafan1_g1_sem_0870_fightandsports1_subject1_000079_000187 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\fightAndSports1_subject1.csv | full_body | dynamic | not_available | 108 | 23 | 0-19 | 78-108 | no |
| lafan1_g1_sem_0937_fightandsports1_subject4_000000_000081 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\fightAndSports1_subject4.csv | full_body | dynamic | not_available | 81 | 23 | 0-10 | 27-81 | yes |
| lafan1_g1_sem_0938_fightandsports1_subject4_000081_000205 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\fightAndSports1_subject4.csv | full_body | dynamic | not_available | 124 | 23 | 0-8 | 112-124 | no |
| lafan1_g1_sem_0999_jumps1_subject1_000000_000044 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\jumps1_subject1.csv | full_body | dynamic | not_available | 44 | 23 | 0-10 | 20-44 | yes |
| lafan1_g1_sem_1000_jumps1_subject1_000044_000155 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\jumps1_subject1.csv | full_body | dynamic | not_available | 111 | 23 | 0-7 | 101-111 | yes |
| lafan1_g1_sem_1065_jumps1_subject2_000031_000149 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\jumps1_subject2.csv | full_body | dynamic | not_available | 118 | 23 | 0-38 | 73-118 | no |
| lafan1_g1_sem_1067_jumps1_subject2_000188_000284 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\jumps1_subject2.csv | full_body | dynamic | not_available | 96 | 23 | 0-8 | 90-96 | no |
| lafan1_g1_sem_1129_jumps1_subject5_000000_000049 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\jumps1_subject5.csv | full_body | dynamic | not_available | 49 | 23 | 0-10 | 23-49 | yes |
| lafan1_g1_sem_1188_jumps1_subject5_006463_006501 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\jumps1_subject5.csv | full_body | dynamic | not_available | 38 | 23 | 0-38 | 0-38 | no |
| lafan1_g1_sem_1197_run1_subject2_000044_000178 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\run1_subject2.csv | locomotion | normal | not_available | 134 | 23 | 0-29 | 113-134 | no |
| lafan1_g1_sem_1240_run1_subject2_005013_005071 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\run1_subject2.csv | locomotion | normal | not_available | 58 | 23 | 0-6 | 51-58 | no |
| lafan1_g1_sem_1320_run1_subject5_007088_007135 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\run1_subject5.csv | locomotion | normal | not_available | 47 | 23 | 0-10 | 30-47 | yes |
| lafan1_g1_sem_1322_run2_subject1_000047_000126 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\run2_subject1.csv | stabilization | normal | not_available | 79 | 23 | 0-21 | 47-79 | no |
| lafan1_g1_sem_1500_sprint1_subject2_004130_004256 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\sprint1_subject2.csv | locomotion | normal | not_available | 126 | 23 | 0-14 | 114-126 | no |
| lafan1_g1_sem_1509_sprint1_subject2_005181_005264 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\sprint1_subject2.csv | stabilization | normal | not_available | 83 | 23 | 0-83 | 0-83 | no |
| lafan1_g1_sem_1532_sprint1_subject2_007349_007450 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\sprint1_subject2.csv | locomotion | normal | not_available | 101 | 23 | 0-39 | 93-101 | no |
| lafan1_g1_sem_1557_sprint1_subject4_001783_001901 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\sprint1_subject4.csv | stabilization | normal | not_available | 118 | 23 | 0-118 | 0-118 | no |
| lafan1_g1_sem_1567_sprint1_subject4_002844_002915 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\sprint1_subject4.csv | stabilization | normal | not_available | 71 | 23 | 0-71 | 0-71 | no |
| lafan1_g1_sem_1569_sprint1_subject4_002972_003044 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\sprint1_subject4.csv | locomotion | normal | not_available | 72 | 23 | 0-26 | 57-72 | no |
| lafan1_g1_sem_1576_sprint1_subject4_003592_003664 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\sprint1_subject4.csv | locomotion | normal | not_available | 72 | 23 | 0-18 | 50-72 | no |
| lafan1_g1_sem_1914_walk2_subject3_000067_000152 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\walk2_subject3.csv | locomotion | normal | not_available | 85 | 23 | 0-11 | 60-85 | no |
| lafan1_g1_sem_1915_walk2_subject3_000152_000211 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\walk2_subject3.csv | stabilization | normal | not_available | 59 | 23 | 0-59 | 0-59 | no |
| lafan1_g1_sem_2044_walk2_subject4_007079_007146 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\walk2_subject4.csv | stabilization | normal | not_available | 67 | 23 | 0-16 | 48-67 | no |
| lafan1_g1_sem_2215_walk3_subject3_003376_003456 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\walk3_subject3.csv | locomotion | normal | not_available | 80 | 23 | 0-14 | 47-80 | no |
| lafan1_g1_sem_2249_walk3_subject3_006670_006757 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\walk3_subject3.csv | stabilization | normal | not_available | 87 | 23 | 0-43 | 73-87 | no |
| lafan1_g1_sem_2251_walk3_subject3_006917_007046 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\walk3_subject3.csv | locomotion | normal | not_available | 129 | 23 | 0-7 | 102-129 | no |
| lafan1_g1_sem_2391_walk3_subject5_006600_006672 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\walk3_subject5.csv | locomotion | normal | not_available | 72 | 23 | 0-14 | 51-72 | no |
| lafan1_g1_sem_2401_walk4_subject1_000277_000423 | qpos_clip | external\motion_sources\datasets\lafan1_retargeting_lvhaidong\g1\walk4_subject1.csv | locomotion | normal | not_available | 146 | 23 | 0-70 | 101-146 | no |
| rl_stabilize_stand | rl_rollout | assets/pretrained_checkpoints/pretrained.pt | stabilization | safe_reentry | stand_ready | 199 | 23 | 0-199 | 0-199 | no |
| stable_stand_bridge | qpos_clip | assets/motions/walk_stand.pkl | stabilization | safe_reentry | stand_ready | 222 | 23 | 0-11 | 195-222 | no |
| stand_up | qpos_clip | assets/motions/walk_stand.pkl | stabilization | normal | not_available | 222 | 23 | 0-11 | 195-222 | no |
| walk_forward | qpos_clip | assets/motions/basic_walk.pkl | locomotion | normal | not_available | 1173 | 23 | 0-10 | 1163-1173 | yes |

## 7. Recovery Monitor Warnings

| Segment | Path | Event | Severity | Value | Threshold | Status |
|---|---|---|---|---|---|---|
| skill_003_crouch_down | skillmotion | low_success_margin | warning | 0.281279 | 0.3000 | known baseline |

Aggregated events: `outputs/choreo_report/recovery_events.json`

## 8. Visual Artifacts

- `outputs/choreo_report/visuals/choreo_research_architecture.pdf`
- `outputs/choreo_report/visuals/choreo_research_architecture.png`
- `outputs/choreo_report/visuals/choreo_research_architecture_philosophy.md`
- `outputs/choreo_report/visuals/crouch_down_contact_sheet.png`
- `outputs/choreo_report/visuals/crouchwalk_bridge_contact_sheet.png`
- `outputs/choreo_report/visuals/dance_contact_sheet.png`
- `outputs/choreo_report/visuals/dance_preview.mp4`
- `outputs/choreo_report/visuals/kick_leg_contact_sheet.png`
- `outputs/choreo_report/visuals/stable_stand_bridge_contact_sheet.png`
- `outputs/choreo_report/visuals/stand_up_contact_sheet.png`
- `outputs/choreo_report/visuals/walk_forward_contact_sheet.png`

## 9. Reproduction

The automated report generator (`scripts/generate_choreo_report.py`) and the
asset renderer (`scripts/render_choreo_report_assets.py`) were retired in the
2026-06-15 cleanup (the cleanup-scope guard now forbids them). Regenerate the
underlying runtime artifacts with the harness, then refresh the figures in this
report by hand.

```powershell
# refresh SkillMotion runtime output (writes outputs/demo_walk_kick_crouch_stand/)
python scripts\run_harness_sequence.py

# RL SkillMotion demo run (adds skillmotion_rl_demo rows)
python scripts\run_harness_sequence.py --sequence configs\sequences\demo_walk_rl_stand_kick.yaml --skills configs\skills_rl_demo.yaml --transitions configs\transitions_rl_demo.yaml --motion-source skillmotion
```
```
