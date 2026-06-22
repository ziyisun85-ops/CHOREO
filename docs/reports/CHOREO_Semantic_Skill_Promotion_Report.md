# CHOREO Semantic Skill Promotion Report

Last updated: 2026-06-15
Branch: `20260613`

## Executive Summary

Curated a small, representative planner/retrieval skill set out of the 2446 heuristic semantic segments in `skillmotion_library_semantic/`. Selection is conservative and diversity-aware; it does NOT register all segments.

- Semantic planner candidates available: 662
- Total candidates ranked across categories (incl. dynamic retrieval pool for fall/fight): 775
- Promoted (curated skills): 53
- Rejected / not selected: 722
- Tier totals: {'planner-ready': 22, 'retrieval-only': 15, 'runtime-review-needed': 16}
- Max segments kept per source clip: 2

## Selection Criteria

- Composite quality score combining semantic confidence, boundary quality,
  start/end stability, transition suitability, (1 - tracker risk), scaled by
  a duration-suitability factor (peak 2.0-4.5 s).
- Exact qpos/qvel duplicates excluded.
- Source diversity: at most 2 segments per source LAFAN1 clip per category.
- Locomotion/stance categories drawn from planner candidates; dynamic
  categories (fall, fight) drawn from a stricter retrieval quality gate
  because policy excludes them from planner candidacy.

## Tiers

- `planner-ready`: stable walk/run/stand primitives with strong boundaries;
  may be offered to a future planner for sequencing.
- `runtime-review-needed`: dynamic or higher-risk; requires a MuJoCo tracking
  test before any runtime use.
- `retrieval-only`: useful for retrieval/matching/training; not flagged for
  direct execution.

## Promoted Skills By Category

### walk (8 promoted, pool 327)

| alias | entry | dur s | bound | start | end | trans | risk | tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sem_walk_01 | lafan1_g1_sem_1914_walk2_subject3_000067_000152 | 2.8333 | 0.9694 | 0.958 | 0.96 | 0.9156 | 0.1508 | planner-ready |
| sem_walk_02 | lafan1_g1_sem_2312_walk3_subject4_006034_006093 | 1.9667 | 0.9323 | 0.9258 | 0.9041 | 0.8843 | 0.1525 | planner-ready |
| sem_walk_03 | lafan1_g1_sem_2251_walk3_subject3_006917_007046 | 4.3 | 0.9224 | 0.8267 | 0.9714 | 0.8346 | 0.1774 | planner-ready |
| sem_walk_04 | lafan1_g1_sem_2215_walk3_subject3_003376_003456 | 2.6667 | 0.9087 | 0.877 | 0.9002 | 0.86 | 0.1734 | planner-ready |
| sem_walk_05 | lafan1_g1_sem_2314_walk3_subject4_006221_006368 | 4.9 | 0.9636 | 0.9721 | 0.9302 | 0.8827 | 0.1969 | planner-ready |
| sem_walk_06 | lafan1_g1_sem_2099_walk3_subject1_005929_006055 | 4.2 | 0.9158 | 0.8941 | 0.8935 | 0.8446 | 0.2343 | planner-ready |
| sem_walk_07 | lafan1_g1_sem_2391_walk3_subject5_006600_006672 | 2.4 | 0.9006 | 0.8892 | 0.8677 | 0.8533 | 0.1766 | planner-ready |
| sem_walk_08 | lafan1_g1_sem_2401_walk4_subject1_000277_000423 | 4.8667 | 0.9411 | 0.9336 | 0.9084 | 0.885 | 0.1584 | planner-ready |

### run (7 promoted, pool 53)

| alias | entry | dur s | bound | start | end | trans | risk | tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sem_run_01 | lafan1_g1_sem_1576_sprint1_subject4_003592_003664 | 2.4 | 0.9558 | 0.9615 | 0.9303 | 0.8997 | 0.1525 | planner-ready |
| sem_run_02 | lafan1_g1_sem_1569_sprint1_subject4_002972_003044 | 2.4 | 0.9326 | 0.9735 | 0.8703 | 0.8573 | 0.1777 | planner-ready |
| sem_run_03 | lafan1_g1_sem_1197_run1_subject2_000044_000178 | 4.4667 | 0.916 | 0.9722 | 0.8229 | 0.8225 | 0.2014 | planner-ready |
| sem_run_04 | lafan1_g1_sem_1500_sprint1_subject2_004130_004256 | 4.2 | 0.9146 | 0.9457 | 0.835 | 0.8294 | 0.1988 | planner-ready |
| sem_run_05 | lafan1_g1_sem_1532_sprint1_subject2_007349_007450 | 3.3667 | 0.9027 | 0.9363 | 0.794 | 0.8129 | 0.1859 | planner-ready |
| sem_run_06 | lafan1_g1_sem_1240_run1_subject2_005013_005071 | 1.9333 | 0.8581 | 0.7884 | 0.831 | 0.7865 | 0.2339 | planner-ready |
| sem_run_07 | lafan1_g1_sem_1320_run1_subject5_007088_007135 | 1.5667 | 0.7383 | 0.4392 | 0.9431 | 0.5824 | 0.2776 | retrieval-only |

### dance (8 promoted, pool 102)

| alias | entry | dur s | bound | start | end | trans | risk | tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sem_dance_01 | lafan1_g1_sem_0173_dance2_subject2_000055_000150 | 3.1667 | 0.9908 | 0.99 | 0.9869 | 0.9583 | 0.0856 | retrieval-only |
| sem_dance_02 | lafan1_g1_sem_0366_dance2_subject4_006701_006771 | 2.3333 | 0.9881 | 0.9884 | 0.9818 | 0.9543 | 0.0884 | retrieval-only |
| sem_dance_03 | lafan1_g1_sem_0235_dance2_subject3_000126_000206 | 2.6667 | 0.9856 | 0.9856 | 0.9801 | 0.9533 | 0.0882 | retrieval-only |
| sem_dance_04 | lafan1_g1_sem_0303_dance2_subject4_000142_000191 | 1.6333 | 0.9914 | 0.9909 | 0.9885 | 0.9596 | 0.0845 | retrieval-only |
| sem_dance_05 | lafan1_g1_sem_0075_dance1_subject3_000084_000152 | 2.2667 | 0.9456 | 0.9039 | 0.9429 | 0.8816 | 0.1624 | retrieval-only |
| sem_dance_06 | lafan1_g1_sem_0114_dance2_subject1_000339_000393 | 1.8 | 0.9249 | 0.9117 | 0.9056 | 0.8986 | 0.1167 | retrieval-only |
| sem_dance_07 | lafan1_g1_sem_0074_dance1_subject3_000043_000084 | 1.3667 | 0.9845 | 0.9848 | 0.9779 | 0.9523 | 0.0878 | retrieval-only |
| sem_dance_08 | lafan1_g1_sem_0367_dance2_subject5_000000_000108 | 3.6 | 0.9018 | 0.7903 | 0.9819 | 0.8239 | 0.1534 | retrieval-only |

### jump (6 promoted, pool 67)

| alias | entry | dur s | bound | start | end | trans | risk | tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sem_jump_01 | lafan1_g1_sem_1065_jumps1_subject2_000031_000149 | 3.9333 | 0.9632 | 0.9794 | 0.9303 | 0.8625 | 0.2474 | runtime-review-needed |
| sem_jump_02 | lafan1_g1_sem_1067_jumps1_subject2_000188_000284 | 3.2 | 0.8623 | 0.85 | 0.8015 | 0.7767 | 0.2758 | runtime-review-needed |
| sem_jump_03 | lafan1_g1_sem_1000_jumps1_subject1_000044_000155 | 3.7 | 0.8899 | 0.9077 | 0.7945 | 0.7412 | 0.3626 | runtime-review-needed |
| sem_jump_04 | lafan1_g1_sem_1129_jumps1_subject5_000000_000049 | 1.6333 | 0.8811 | 0.7768 | 0.9449 | 0.7731 | 0.2586 | runtime-review-needed |
| sem_jump_05 | lafan1_g1_sem_1188_jumps1_subject5_006463_006501 | 1.2667 | 0.9175 | 0.8884 | 0.9075 | 0.8467 | 0.2231 | runtime-review-needed |
| sem_jump_06 | lafan1_g1_sem_0999_jumps1_subject1_000000_000044 | 1.4667 | 0.9021 | 0.7911 | 0.973 | 0.784 | 0.2544 | runtime-review-needed |

### get_up (6 promoted, pool 33)

| alias | entry | dur s | bound | start | end | trans | risk | tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sem_get_up_01 | lafan1_g1_sem_0615_fallandgetup2_subject3_001169_001303 | 4.4667 | 0.8143 | 0.865 | 0.6787 | 0.678 | 0.357 | retrieval-only |
| sem_get_up_02 | lafan1_g1_sem_0638_fallandgetup2_subject3_003681_003762 | 2.7 | 0.8054 | 0.9672 | 0.5311 | 0.6359 | 0.2754 | retrieval-only |
| sem_get_up_03 | lafan1_g1_sem_0515_fallandgetup1_subject4_004827_004979 | 5.0667 | 0.8681 | 0.6745 | 0.9677 | 0.6821 | 0.3549 | retrieval-only |
| sem_get_up_04 | lafan1_g1_sem_0495_fallandgetup1_subject4_002672_002775 | 3.4333 | 0.7825 | 0.9378 | 0.536 | 0.5945 | 0.3793 | retrieval-only |
| sem_get_up_05 | lafan1_g1_sem_0539_fallandgetup1_subject5_002514_002622 | 3.6 | 0.7251 | 0.6452 | 0.6822 | 0.6853 | 0.2746 | retrieval-only |
| sem_get_up_06 | lafan1_g1_sem_0575_fallandgetup2_subject2_001494_001641 | 4.9 | 0.7639 | 0.6516 | 0.7618 | 0.6759 | 0.3157 | retrieval-only |

### stand (8 promoted, pool 80)

| alias | entry | dur s | bound | start | end | trans | risk | tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sem_stand_01 | lafan1_g1_sem_1557_sprint1_subject4_001783_001901 | 3.9333 | 0.9819 | 0.9784 | 0.9781 | 0.9509 | 0.0909 | planner-ready |
| sem_stand_02 | lafan1_g1_sem_1567_sprint1_subject4_002844_002915 | 2.3667 | 0.9797 | 0.9759 | 0.9752 | 0.9492 | 0.0909 | planner-ready |
| sem_stand_03 | lafan1_g1_sem_1322_run2_subject1_000047_000126 | 2.6333 | 0.9773 | 0.9897 | 0.9539 | 0.922 | 0.1316 | planner-ready |
| sem_stand_04 | lafan1_g1_sem_2313_walk3_subject4_006093_006221 | 4.2667 | 0.9592 | 0.9205 | 0.9808 | 0.8973 | 0.1473 | planner-ready |
| sem_stand_05 | lafan1_g1_sem_1509_sprint1_subject2_005181_005264 | 2.7667 | 0.9392 | 0.8791 | 0.981 | 0.8853 | 0.1203 | planner-ready |
| sem_stand_06 | lafan1_g1_sem_1915_walk2_subject3_000152_000211 | 1.9667 | 0.9402 | 0.9324 | 0.9046 | 0.8958 | 0.1262 | planner-ready |
| sem_stand_07 | lafan1_g1_sem_2044_walk2_subject4_007079_007146 | 2.2333 | 0.9297 | 0.9183 | 0.9092 | 0.8879 | 0.149 | planner-ready |
| sem_stand_08 | lafan1_g1_sem_2249_walk3_subject3_006670_006757 | 2.9 | 0.9303 | 0.9565 | 0.8681 | 0.8688 | 0.1458 | planner-ready |

### fall (5 promoted, pool 46)

| alias | entry | dur s | bound | start | end | trans | risk | tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sem_fall_01 | lafan1_g1_sem_0659_fallandgetup3_subject1_001020_001176 | 5.2 | 0.9654 | 0.9723 | 0.9394 | 0.8045 | 0.4043 | runtime-review-needed |
| sem_fall_02 | lafan1_g1_sem_0662_fallandgetup3_subject1_001435_001583 | 4.9333 | 0.9278 | 0.9341 | 0.8989 | 0.7702 | 0.43 | runtime-review-needed |
| sem_fall_03 | lafan1_g1_sem_0576_fallandgetup2_subject2_001641_001766 | 4.1667 | 0.864 | 0.7165 | 0.9314 | 0.7067 | 0.3448 | runtime-review-needed |
| sem_fall_04 | lafan1_g1_sem_0614_fallandgetup2_subject3_001030_001169 | 4.6333 | 0.8336 | 0.7444 | 0.8377 | 0.7123 | 0.3583 | runtime-review-needed |
| sem_fall_05 | lafan1_g1_sem_0574_fallandgetup2_subject2_001363_001494 | 4.3667 | 0.8021 | 0.8497 | 0.6701 | 0.6595 | 0.3893 | runtime-review-needed |

### fight (5 promoted, pool 67)

| alias | entry | dur s | bound | start | end | trans | risk | tier |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| sem_fight_01 | lafan1_g1_sem_0870_fightandsports1_subject1_000079_000187 | 3.6 | 0.9777 | 0.9892 | 0.9557 | 0.8852 | 0.2259 | runtime-review-needed |
| sem_fight_02 | lafan1_g1_sem_0937_fightandsports1_subject4_000000_000081 | 2.7 | 0.9242 | 0.8325 | 0.9871 | 0.8126 | 0.2403 | runtime-review-needed |
| sem_fight_03 | lafan1_g1_sem_0938_fightandsports1_subject4_000081_000205 | 4.1333 | 0.9397 | 0.9334 | 0.9015 | 0.808 | 0.3417 | runtime-review-needed |
| sem_fight_04 | lafan1_g1_sem_0869_fightandsports1_subject1_000000_000079 | 2.6333 | 0.892 | 0.7515 | 0.9866 | 0.7574 | 0.2689 | runtime-review-needed |
| sem_fight_05 | lafan1_g1_sem_0801_fight1_subject5_000000_000052 | 1.7333 | 0.9006 | 0.848 | 0.9282 | 0.8202 | 0.2347 | runtime-review-needed |

### kick (no candidates available)

### turn (no candidates available)

### unknown (no candidates available)

## Empty / Unavailable Categories

- `kick`: no LAFAN1 G1 clip maps to a kick label in this heuristic; 0 segments.
- `turn`: not a label produced by the current heuristic labeler; 0 segments.
  Heading-change is captured as a per-frame signal but not yet a standalone
  `turn` class.
- `unknown`: intentionally not promoted (not a usable planner primitive).

## Validation Status Of Promoted Skills

- Promoted skills are metadata + feature validated only (they load through
  `load_skillmotion` and pass schema/feature checks).
- They are NOT MuJoCo tracking-validated. `tracker_validated: false` for every
  promoted skill. `tracker_risk_score` is a heuristic, not a tracking result.
- No promoted skill should be treated as guaranteed tracking-stable until it
  passes an actual GMT/MuJoCo tracking test.

## Planner Integration

- Curated set is written to `configs/semantic_planner_skills.yaml` as
  lightweight references (library_entry + library_root); no qpos/qvel copied.
- The existing rule-based task planner and `walk_and_wave` behavior are
  unchanged. This YAML is optional and not auto-loaded by the runtime.
- LLM planner remains future work and is not implemented here.

## Limitations

- Heuristic segmentation and coarse labels; no full semantic recognition.
- LAFAN1 CSV has no foot-contact ground truth; contact confidence is low.
- Scores are deterministic heuristics, not physical tracking guarantees.
- lvhaidong/LAFAN1_Retargeting_Dataset README states the original LAFAN1 source data is CC BY-NC-ND 4.0; review before committing, publishing, or redistributing converted SkillMotion derivatives.

## Next Step For LLM Planner With Curated Skill Retrieval

1. Run GMT/MuJoCo tracking on `planner-ready` and top `runtime-review-needed`
   skills; write real tracker audit status back into their metadata.
2. Expose `configs/semantic_planner_skills.yaml` to a retrieval layer keyed by
   semantic label + scores.
3. Let an LLM planner emit a Structured Skill Spec that selects curated skills
   by label/quality, then reuse the existing converter/resolver/tracker path
   (do not let the LLM drive the tracker directly).
