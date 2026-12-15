# Tracker assignment evidence (Eq. 2)

This directory holds the validation evidence that CHOREO's tracker assignment
reads (paper Sec. 3.2, Eq. (2), and App. C) and copies of the frozen paper run
whose assignment it reproduces.

- Rule: `execution_runtime/tracker/evidence_assignment.py` (`assign_instruction`)
- Runtime configuration: `configs/harness.yaml` (`tracker_routing.mode: evidence_lexicographic`,
  `tracker_routing.assignment_evidence`)
- Reproduction script: `scripts/tools/reproduce_eq2_assignment.py`
- Tests: `tests/test_eq2_reproduction.py`

The evidence of the paper run differs from the paper's description in two
places: two validation records were removed after test-seed falls
([post-hoc exclusion](#post-hoc-exclusion-of-two-sonic_g1-records)), and the
records of one asset come from a five-run single-action file
([wave asset](#wave-asset-record)).

## Files

| File | Content |
| --- | --- |
| `assignment_evidence_v3_group0.json` | Evidence read at runtime. `assets.<asset_id>.<tracker>` holds `runs`, `successes`, `mpjpe_m`, `velocity_error_mps` and `source`: 808 records for 102 assets and the 8 trackers in `trackers`. `provenance` names the inputs (`v3_run`, `group0_records`, `group0_records_sha256`), the re-validated asset (`revalidated_assets`), the wave file (`wave_overlay`), the `from_w1_g1` to `hact_g1` alias (`tracker_alias`) and the removed records (`post_hoc_exclusions_removed`). |
| `reproduction_report.json` | Output of the rebuild mode (no flag): tracker, pool and deciding criterion per instruction (`tasks`), `matches_frozen_group0`, `deciding_criterion_counts`, `evidence.sha256` and `frozen_inputs_sha256`. |
| `frozen_v3/assignments.json` | Assignment output of the frozen paper run `outline_transition_nogmt_20261105_v3`. `groups` holds one assignment per validation group; `groups[0]` is the executed one, with the pick (`tracker`) and the pool `scores` per instruction. The file also records the exclusion (`post_hoc_tracker_exclusions`, `post_hoc_evidence`, `test_outcomes_used`, `test_outcome_use`), the wave asset (`wave_evidence`), the re-validated asset (`revalidated_assets`), the group-0 changes since the v2 run (`group0_changed_from_v2`) and the rule (`assignment_rule`). |
| `frozen_v3/tasks.json` | The 400 instructions: `task_id`, `prompt`, `sequence_length`, `actions`. |
| `frozen_v3/assets.json` | The asset record, including `asset_id`, of each action key in `tasks.json` `actions` (103 keys, 102 assets). |
| `frozen_v3/manifest.json` | Run manifest, including `trackers`, `test_seeds` (`[11, 23, 37, 53, 71]`), `validation_seed`, `validation_groups` (10) and `validation_budget` (3). |
| `frozen_v3/evidence_group0_records.json` | The 810 group-0 records, keyed `<asset_id>\|<tracker>`, before the post-hoc exclusion. Its SHA-256 equals `assignment_evidence_v3_group0.json` `provenance.group0_records_sha256`, the hash recorded for `tracker_selection_baselines_20261115_v1/evidence_group0.json`. |

`reproduction_report.json` `frozen_inputs_sha256` hashes the original run files.
The committed copies of `assignments.json`, `assets.json` and `manifest.json`
contain `${CHOREO_HOME}` path placeholders and hash differently; `tasks.json`
matches. The reproduction does not compare these hashes.

## How the paper assignment was produced

1. **Evidence.** For each asset and tracker, a record counts the successful
   validation rollouts (`successes` of `runs`) and averages MPJPE (`mpjpe_m`)
   and velocity error (`velocity_error_mps`) over them. The `source` field of
   the 808 records gives their origin:
   - 798 `v4_independent_validation`: the three group-0 rollouts of the
     independent validation (`frozen_v3/manifest.json`: `validation_groups` 10,
     `validation_budget` 3; `frozen_v3/assignments.json` `assignment_rule` ends
     with "group 0 executes");
   - 8 `v3_revalidation`: the re-entered asset `sm_c77701d85f06`
     (`frozen_v3/assignments.json` `revalidated_assets`);
   - 2 `single_action_overlay`: the wave asset ([below](#wave-asset-record)).

   Records of `from_w1_g1` are stored as `hact_g1`.
2. **Exclusion.** Two (asset, `sonic_g1`) records were removed
   ([below](#post-hoc-exclusion-of-two-sonic_g1-records)).
3. **Rule.** For each instruction, `assign_instruction` keeps the trackers with
   `successes >= 1` on every asset of the instruction and orders them by pooled
   success (descending), mean MPJPE, mean velocity error and tracker id.
4. **Result.** Pick, pool and scores equal `frozen_v3/assignments.json`
   `groups[0]` for all 400 instructions. The deciding criterion is MPJPE for 302
   instructions, pooled success for 79 and a single eligible tracker for 18; one
   instruction (`sequence_3_089_v0`) has no eligible tracker. This is the split
   in paper App. C.

## Post-hoc exclusion of two `sonic_g1` records

**What.** `frozen_v3/assignments.json` `post_hoc_tracker_exclusions` lists two
(asset, tracker) pairs. Their group-0 records are in
`frozen_v3/evidence_group0_records.json` and absent from
`assignment_evidence_v3_group0.json`, which lists them in
`provenance.post_hoc_exclusions_removed`. The other 808 records are the same in
both files.

| Asset | Action | Tracker | `successes` / `runs` | `mpjpe_m` | `velocity_error_mps` |
| --- | --- | --- | --- | --- | --- |
| `sm_6144c829310d` | `g15-_roundhouse_body_right_stageii` | `sonic_g1` | 3 / 3 | 0.058916 | 0.366746 |
| `sm_c653b4e63830` | `g19-_reverse_spin_cresent_left_stageii` | `sonic_g1` | 3 / 3 | 0.069068 | 0.459598 |

**Why it was recorded.** `frozen_v3/assignments.json` gives the basis:

- `post_hoc_evidence.basis`: `post_hoc_test_seed_evidence`
- `post_hoc_evidence.v2_test_episodes_on_kick_tasks`: 275 (also `test_outcomes_used`: 275)
- `post_hoc_evidence.v2_choreo_sonic_kick_falls`: "50 of 55 recorded choreo
  episodes on the sonic-assigned kick tasks fell in the g15/g19 segment"
- `post_hoc_evidence.test_seed_rerun`:
  "${CHOREO_HOME}/choreo_dev/zanchor_regression_20261105_v1/holo_kicks (55/55
  succeeded with holomotion_g1)"; this directory is not part of the release
- `post_hoc_evidence.single_skill_validation`: "sonic_g1 and holomotion_g1 both
  30/30 on g15/g19 in v4 independent validation; the failure only appears after
  a preceding action"
- `test_outcome_use`: "post hoc sonic_g1 exclusion for g15/g19 only; all other
  admission and ranking uses independent validation seeds"

The exclusion therefore rests on test-seed outcomes (the v2 test episodes and a
test-seed rerun), not on validation rollouts. Paper Sec. 3.2 and App. C define
eligibility from validation rollouts, Sec. 4.1 states that the validation
evidence "is never updated with test outcomes", and the paper does not mention
the exclusion. The committed evidence, the frozen assignment and the App. C
split include it.

**Effect.** `--restore-post-hoc-exclusions` puts both records back and applies
Eq. (2) to all 400 instructions:

- Deciding criteria: MPJPE 302 → 308, pooled success 79 → 78, single eligible
  tracker 18 → 13, no eligible tracker 1 → 1.
- 23 instructions contain one of the two assets. Of these, 21 change from
  `holomotion_g1` to `sonic_g1`, and `sequence_8_052_v0` and
  `sequence_8_072_v0` keep `holomotion_g1`:
  - length 3 (3): `sequence_3_033_v0`, `sequence_3_053_v0`, `sequence_3_083_v0`
  - length 5 (6): `sequence_5_012_v0`, `sequence_5_026_v0`, `sequence_5_067_v0`,
    `sequence_5_068_v0`, `sequence_5_072_v0`, `sequence_5_098_v0`
  - length 8 (12): `sequence_8_009_v0`, `sequence_8_020_v0`, `sequence_8_058_v0`,
    `sequence_8_060_v0`, `sequence_8_065_v0`, `sequence_8_078_v0`,
    `sequence_8_082_v0`, `sequence_8_086_v0`, `sequence_8_088_v0`,
    `sequence_8_092_v0`, `sequence_8_096_v0`, `sequence_8_097_v0`
  - length 2: none
- With the five test seeds (`frozen_v3/manifest.json` `test_seeds`), 105 of the
  2,000 trials would run a different tracker. The mode re-runs only the
  assignment; it executes no trials.
- The deciding criterion changes for 8 instructions (`sequence_8_052_v0` and 7
  of the 21): pooled success → MPJPE for 3, single eligible tracker → MPJPE for
  3, single eligible tracker → pooled success for 2.
- None of the nine real-robot instructions of paper Tab. S14 changes.
- `frozen_v3/assignments.json` `group0_changed_from_v2` records the same 21
  instructions as moving from `sonic_g1` in v2 to `holomotion_g1` in v3. Its
  other 4 entries (`sequence_5_048_v0`, `sequence_5_052_v0`,
  `sequence_8_022_v0`, `sequence_8_048_v0`, from `holomotion_g1` to `sonic_g1`)
  contain the re-validated asset `sm_c77701d85f06`.

## Wave asset record

`frozen_v3/assignments.json` `wave_evidence` names the asset `sm_ed99b7c46f84`
(action `diffusion_wave_right_hand`), the file
`assets/trackers/single_action_auto_evidence_20261104.json` and the trackers
`hact_g1` and `holomotion_g1`. The evidence has no validation-rollout records
for this asset: the rebuild skips its group-0 rows and copies that file
(`scripts/tools/reproduce_eq2_assignment.py`, `build_evidence`). Its two
records in `assignment_evidence_v3_group0.json` `assets.sm_ed99b7c46f84` have
`source: single_action_overlay`:

| Tracker | `runs` | `successes` | `mpjpe_m` and `velocity_error_mps` |
| --- | --- | --- | --- |
| `hact_g1` | 5 | 5 | 0.3734198212623596 |
| `holomotion_g1` | 5 | 5 | 0.057027506083250044 |

Both precision fields copy `skills.sm_ed99b7c46f84.trackers.<tracker>.tracking_error_mean`
of the single-action file. `scripts/tools/admit_single_action_tracker_evidence.py`
writes that file (`OUTPUT`) from the single-action study
`outputs/source_all_trackers_20261027_v4`, which is not part of the release.
The script admits an (asset, tracker) pair only if all five runs succeed (seeds
11, 23, 37, 53 and 71, the same values as `frozen_v3/manifest.json`
`test_seeds`), and `tracking_error_mean` is the mean of the runs'
`native_metrics.maje`. In the runtime, `maje` is the mean absolute
joint-angle error, a `qpos` difference in radians
(`execution_runtime/tracker/worker.py`, `_tracking_metrics`). The field names and
paper App. C describe these two fields as MPJPE in metres (`mpjpe_m`) and
velocity error in m/s (`velocity_error_mps`).

Compared with the paper's description (Sec. 3.2 and App. C: three validation
rollouts per asset and tracker, with MPJPE and velocity error averaged over
them), this record differs in three ways:

- It has five runs, not three. App. C's statement that pooled success equals
  the mean per-asset success rate relies on three rollouts per asset and need
  not hold for the instructions that contain this asset.
- Both precision fields hold a joint-angle error.
- Only 2 of the 8 trackers have evidence for this asset. The 12 instructions
  that contain it (1 of length 2, 1 of length 3, 4 of length 5, 6 of length 8)
  can therefore only be assigned `hact_g1` or `holomotion_g1`; all 12 are
  assigned `holomotion_g1`. Three of them, `sequence_5_015_v0`,
  `sequence_5_075_v0` and `sequence_5_085_v0`, are real-robot instructions of
  paper Tab. S14.

Recording the two records as 3 of 3 runs, or giving both trackers the same
precision values on this asset, leaves all 400 picks and deciding criteria
unchanged (`tests/test_eq2_reproduction.py`,
`test_wave_overlay_values_decide_no_assignment`).

## Reproducing both variants

Run from the repository root:

```bash
# Paper run: Eq. (2) on the committed evidence, compared with frozen_v3/assignments.json groups[0]
python scripts/tools/reproduce_eq2_assignment.py --check

# Counterfactual: the two post-hoc exclusions restored (reads committed files, writes nothing)
python scripts/tools/reproduce_eq2_assignment.py --restore-post-hoc-exclusions

python -m pytest -p no:cacheprovider tests/test_eq2_reproduction.py
```

`--check` prints the number of instructions, the number that match the frozen
group-0 assignment (400) and the deciding-criterion counts. It exits 1 on any
mismatch.

`--restore-post-hoc-exclusions` first checks that the committed evidence equals
`frozen_v3/evidence_group0_records.json` minus exactly the two records
(`checks`). It then prints, as JSON, the restored records with their values
(`restored_records`), both splits (`paper_run`, `restored`), the changed
instructions with length and old and new tracker (`changed_instructions`,
`changed_by_length`), the number of affected trials (`affected_trials`) and the
Tab. S14 instructions (`table_s14`, `table_s14_changed`). It exits 1 if the
paper run does not reproduce or a check fails.

Without a flag, the script rebuilds `assignment_evidence_v3_group0.json` and
`reproduction_report.json` from the frozen run outputs under `$CHOREO_OUTPUTS`
(default `outputs/`), and it overwrites these two files and the four
`frozen_v3` copies (`assignments.json`, `assets.json`, `tasks.json`,
`manifest.json`). The run outputs are not part of the release; without them the
script stops with `FileNotFoundError` before writing anything. The test
`test_rebuild_from_frozen_copies_reproduces_committed_evidence` runs this mode
in a temporary directory on an outputs tree made from the `frozen_v3` copies:
the rebuilt evidence file is byte-identical to the committed one, and the
report differs only in `frozen_inputs_sha256`.
