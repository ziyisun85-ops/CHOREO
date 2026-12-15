# Paper results: per-episode records

This directory holds compact per-episode records of the frozen simulation runs behind the
CHOREO paper (arXiv 2609.22274v2). `scripts/tools/recompute_paper_tables.py` recomputes the
paper's simulation tables from them.

## Recompute

Run from the repository root with the pinned requirements installed (the script needs numpy):

```bash
python scripts/tools/recompute_paper_tables.py           # each value next to the paper's value
python scripts/tools/recompute_paper_tables.py --check   # exit 1 if any value differs
pytest -p no:cacheprovider tests/test_paper_results.py   # file integrity and --check
```

The script first checks every data file against its sha256 in `provenance.json`. A value
matches when it rounds to the paper's printed value. On the shipped records `--check` checks
580 values with no mismatch. It also prints one wording note: Sec. 4.3 and App. H credit the
766 boundaries between motion data and RL or generated motion with 149 action pairs and 70
motion-data actions, but these counts include two planned pairs that no CHOREO trial reaches;
the 766 boundaries cover 147 pairs and 69 actions. The output ends with the paper numbers that
these records cannot reproduce:

- Tab. 2, velocity error and MPJPE of the eight fixed trackers, and the Sec. 4.2 comparison of CHOREO's MPJPE with SONIC's: only their outcomes survive (see below).
- Tabs. S5, S6 and App. E: the single-asset tracker comparison is not exported, and its SONIC/MimicLite run is not in the archive.
- Sec. 3.2, Fig. 2 and App. C validation volume ("1,010 assets", "24,240 rollouts"): the validation run is not in the archive; the shipped group-0 evidence covers 102 assets.
- Sec. 4.1 and App. B, planner accuracy on 400/400 instructions: no planner output records were found in the archive.
- Tab. S14, Sec. 4.6 and Fig. 3: real-robot trials, not simulation.

## Files

`data/` holds gzip JSON Lines files with one record per episode unless noted. Failed,
rejected and runtime-error trials are kept and count as failures. For each file,
`provenance.json` records the source run, the source files with sha256 and row counts, the
rows left out and why, the commit or manifest the run recorded, and whether the file depends
on the tracker assignment (`assignment`).

| File in `data/` | Rows | Size | Source run | Paper use | Frozen v3 assignment |
|---|---:|---:|---|---|---|
| `choreo_v3_episodes.jsonl.gz` | 2,000 | 2.1 MB | `outline_transition_nogmt_20261105_v3` | CHOREO rows of Tabs. 2-4 and S7-S13; Apps. H, J | yes |
| `transition_baselines_v3_table_episodes.jsonl.gz` | 8,000 | 7.2 MB | `transition_nogmt_study_20261105_v3`, view `v3_table` | baseline rows of Tabs. 3, 4 and S7-S13 | yes |
| `choreo_v3_fall_onsets.jsonl.gz` | 79 | 2 kB | `tracker_selection_analysis_20261115_v1` | App. F, Sec. 4.3 | yes |
| `tracker_selection_instructions.jsonl.gz` | 400 | 59 kB | `tracker_selection_baselines_20261115_v1` | Tab. 2 selection rows; Sec. 4.2; Apps. C, J | yes |
| `tracker_selection_matrix_episodes.jsonl.gz` | 7,340 | 1.7 MB | `tracker_selection_baselines_20261115_v1` | Tab. 2 selection rows; App. J | yes |
| `table2_fixed_trackers_v4_outcomes.jsonl.gz` | 16,000 | 53 kB | `source_coverage_20261115_v1` | Tab. 2 fixed-tracker SSR | no |
| `table2_fixed_trackers_v3_rerun_episodes.jsonl.gz` | 2,960 | 0.7 MB | `fixed_trackers_v3_changed_actions_20261115_v1` | none (disclosure) | no |
| `ablation_episodes.jsonl.gz` | 11,970 | 3.0 MB | `mainline400_choreov3_ablation_robustness_20261113_v1` | Fig. 4, Sec. 4.4 | yes |
| `robustness_episodes.jsonl.gz` | 31,920 | 7.9 MB | `mainline400_choreo_routing_ablation_robustness_20261114_v1` | Fig. 5, Sec. 4.5, App. G | yes |
| `source_file_manifest.tsv.gz` | 54,268 | 3.2 MB | all runs above | path, size and sha256 of every source file read | - |

- `choreo_v3_episodes`: 400 instructions x 5 seeds, including the five `assignment_reject`
  trials of `sequence_3_089_v0`, the instruction with no eligible tracker.
- `transition_baselines_v3_table_episodes`: Direct Concatenation, Fixed Hermite, Fixed Stand
  Bridge and Motion Matching, 2,000 trials each. The `v3_table` view combines trials of two
  runs, and `origin_run` names the run of each row: `outline_transition_nogmt_20261104_v2`
  (1,875 per method, 1,775 for Motion Matching) and `outline_transition_nogmt_20261105_v3`
  (125, and 225 for Motion Matching).
- `choreo_v3_fall_onsets`: one derived record per CHOREO fall. The archived analysis
  (`scripts/tools/analyze_tracker_selection_20261115.py`, section C) found the fall onset and
  the preceding boundary in frame-level telemetry, which is not shipped. From the episode
  records alone, the first failed segment is a transition in 63 falls and an action in 16,
  against the onset-based 54 and 25 of App. F.
- `tracker_selection_instructions`: per instruction, the eligible pool, CHOREO's pick, the tie
  sets of the selection baselines and each tracker's pooled group-0 validation scores.
- `tracker_selection_matrix_episodes`: every eligible non-CHOREO (instruction, tracker, seed)
  cell (`group` `matrix`, 7,240 rows) and 100 re-executions of CHOREO's picks (`recheck`).
  CHOREO's own cells are the `choreo_v3_episodes` rows.
- `table2_fixed_trackers_v4_outcomes`: success, status and failure category of 8 trackers x
  2,000 trials, without metrics. `fixed:from_w1_g1` is the checkpoint the v3 runs call `hact_g1`.
- `ablation_episodes`: the six ablated variants of Fig. 4, 1,995 trials each (399 assignable
  instructions x 5 seeds); `sequence_3_089_v0` counts as failed. `provenance.json` maps the
  arm codes to the figure labels.
- `robustness_episodes`: CHOREO, w/o measured state, Fixed Stand Bridge and Fixed Hermite at
  0, 0.3, 0.6 and 0.9 m/s, 1,995 trials each. One runtime error (`R_fixed_stand_bridge_0p9`,
  `sequence_8_004_v0`, seed 23) counts as failed.

## Caveat: post-hoc tracker exclusions

The files marked "yes" use the frozen v3 group-0 tracker assignment
(`experiments/tracker_assignment/frozen_v3/assignments.json`). That assignment applies
`post_hoc_tracker_exclusions`: `sonic_g1` was made ineligible for two kick assets
(`g15-_roundhouse_body_right_stageii`, `g19-_reverse_spin_cresent_left_stageii`) after falls
on test seeds (`test_outcomes_used: 275`). CHOREO's results, and every arm that runs CHOREO's
per-instruction trackers, are therefore not independent of test outcomes.

Without the two exclusions, Eq. (2) on the same validation evidence picks SONIC instead of
HoloMotion for 21 instructions (105 trials). CHOREO succeeds in 90 of these trials with the
published picks and would succeed in 11 with SONIC (outcomes of the fixed trackers on
CHOREO's inputs, below). Its SSR without the exclusions is 91.85% (1,837/2,000) instead of
95.80%. The script prints this under "Post-hoc tracker exclusions", and `post_hoc_dependence`
in `provenance.json` lists the instructions.

## Caveat: the fixed-tracker rows of Tab. 2

The eight fixed-tracker rows of Tab. 2 come from an earlier run, `outline_prepared_20261102_v4`,
not from the run behind the CHOREO row. That run lacked the generated wave asset (12
instructions; 60 trials per tracker were blocked as `resource` and count as failed) and used
an earlier entry rule for `squat_back` as the first action. The run is not in the archive.
`source_coverage_20261115_v1/episodes.csv` keeps one outcome per trial, so the SSR columns
reproduce, but the velocity-error and MPJPE columns cannot be recomputed.

`table2_fixed_trackers_v3_rerun_episodes` re-runs the 74 instructions that contain the wave
or `squat_back` with the v3 pipeline. Together with the v4 outcomes of the other 326
instructions, it gives the fixed trackers on CHOREO's inputs. The best fixed tracker is then
SONIC at 88.50% (Tab. 2: HoloMotion, 84.85%), and CHOREO's gain over it is +7.30 pp, 95% CI
[4.80, 9.95] (Sec. 4.2: +10.95 pp). The script prints this under "Fixed trackers on CHOREO's
inputs"; no paper number uses this file. The fixed-tracker files do not depend on the tracker
assignment, but comparisons with CHOREO inherit the CHOREO row's dependence on it.

## Run choices

Fig. 4 matches `mainline400_choreov3_ablation_robustness_20261113_v1`; Fig. 5 and Sec. 4.5
match `mainline400_choreo_routing_ablation_robustness_20261114_v1`. Each run also contains
the other experiment, which is not exported. The later run's ablation differs from Fig. 4 in
one trial (w/o adaptive decision, `sequence_8_002_v0`, seed 37 ends in a runtime error),
which would give -0.65 pp instead of the published -0.60 pp. `provenance.json` gives the
reason for every arm or row left out.

## What the records leave out

Only whitelisted scalar fields are exported. Prompts, planned action lists, motion and
reference frames, joint trajectories, telemetry, planner and tracker diagnostics, timestamps,
absolute paths, host names and user names are dropped. `gold_action_ids` are not exported
because no table needs them. `transformations` in `provenance.json` lists every change made to
the source values.

## Re-export

`export_paper_records.py` rebuilds `data/` and `provenance.json` from the archived run
directories, which are not part of this release:

```bash
python experiments/paper_results/export_paper_records.py \
    --source-root <archive>/CHOREO/outputs \
    [--source-root <second extraction>/CHOREO/outputs] \
    --forbid '<regex of the account names in the archived paths>'
```

Each run is looked up in the `--source-root` directories in order (`source_roots_used` in
`provenance.json`). The exporter only reads the runs, and it aborts if an exported string looks
like a path or matches a `--forbid` pattern. Rows are sorted and gzip timestamps are zeroed,
so the same sources give identical data files.