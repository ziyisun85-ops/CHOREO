# CHOREO Transition Optimization Handoff

**Historical handoff (2026-07-29).** Its status, denominators, routing claims,
and proposed commands describe that development stage only. For current
results use [README.md](README.md) and [RESULTS_CURRENT_ZH.md](RESULTS_CURRENT_ZH.md);
for any new run, `agent.md` is the sole protocol authority.

Updated: 2026-07-29 14:08 JST

## Status at the historical handoff

- No transition experiment process is running.
- Evaluation remains CHOREO-only, with the frozen Table 1 action trajectories,
  zero LLM calls, and zero test-time updates. GMT-only remains the default;
  `--tracker-aware` enables compatibility-ranked routing.
- The 61 prompts without frozen trajectories remain raw resource-failure
  records and are excluded from every method denominator.
- The last fully validated result is `outputs_table3_v7`; the partial-bridge
  candidate failed broad validation and has been removed from
  `experiments/transition/run.py`.

## Requested persistent-tracking and strict-scope result

- GMT no longer terminates CHOREO after one bad height/tilt frame. It continues
  the frozen trajectory and only terminates after 25 consecutive bad control
  frames (0.5 s). The streak persists across transition/skill segment calls.
- A complete reference-only reachability audit now runs before MuJoCo. If the
  bounded search cannot reach every adjacent action pair after at most five
  distinct validated transition motions, the prompt is recorded as
  `scope_exclusion` and is not included in SR or boundary metrics.
- Full 400-prompt CHOREO result: 61 missing resources, 321 five-search scope
  exclusions, 18 eligible executions, zero runtime failures.
- All 18 eligible executions succeeded. Persistent tracking recovered
  `sequence_2_081_v0`, which v7 had stopped as `fall_detected`.

| Length | Eligible | Success | SR |
|---:|---:|---:|---:|
| 2 | 15 | 15 | 100.0% |
| 3 | 3 | 3 | 100.0% |
| 5 | 0 | 0 | N/A |
| 8 | 0 | 0 | N/A |

Across the 21 eligible boundaries: Delta q = 0.0618 rad, Delta qdot = 1.9057
rad/s, mean jerk = 205.6164 rad/s^3, foot slip = 0.0285 m/s, and fall rate =
0. The strict-scope row cannot replace the paper's complete 2/3/5/8 row
because the 5- and 8-action denominators are zero.

Evidence: `outputs_choreo_persistent_tracking_scope_full`.

## Last validated CHOREO row

| 2-Action SR | 3-Action SR | 5-Action SR | 8-Action SR | Delta q | Delta qdot | Mean Jerk | Foot Slip |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 95.8 | 88.6 | 74.7 | 57.9 | 0.1003 | 3.105 | 718.869 | 0.1294 |

Success counts and available-only denominators:

- 2 actions: 92/96
- 3 actions: 78/88
- 5 actions: 59/79
- 8 actions: 44/76

The remaining 66 eligible failures are real physical failures: 49 `fell` and
17 `fall_detected`. They are not missing assets, LLM failures, or tracker
admission failures.

## What is already retained

- Frozen trajectory reuse and full remaining target motion; there is no fixed
  one-second continuation.
- Live joint-position and joint-velocity matching after CHOREO's Hermite
  fallback.
- Contact-aligned target entry and root re-anchoring to the actual robot state.
- Fixed GMT-only physical-success admission: complete, finite, and no
  persistent fall. Jerk and foot slip remain metrics, not hidden success gates.
- The bounded transition search still inserts at most five distinct validated
  transition motions. A rejected search never generates a missing action.

## Rejected candidate: keep a safe partial bridge chain

`CachedPlanner` previously discarded every validated bridge already found when
the last bridge-to-target edge still exceeded a safety threshold. The candidate
executed that safe partial chain and then used Hermite for the remaining gap.

Thirteen-sequence discriminator result:

- Old v7: 5/13 successful
- Partial-chain candidate: 7/13 successful
- Recovered: `sequence_3_021_v0`, `sequence_3_022_v0`,
  `sequence_8_016_v0`
- Regressed: `sequence_5_047_v0`
- Net sequence gain: +2

However, the same sample's boundary metrics became worse:

| Variant | Delta q | Delta qdot | Mean Jerk | Foot Slip |
|---|---:|---:|---:|---:|
| v7 on the same 13 | 0.1191 | 3.7271 | 687.3071 | 0.1113 |
| Partial bridge | 0.1246 | 3.8830 | 713.1994 | 0.1199 |

The required broad replay included all 66 v7 physical failures plus 64
deterministic successful controls, 16 per sequence length:

| Result | v7 | Partial bridge |
|---|---:|---:|
| Successful episodes | 64/130 | 54/130 |
| 2-action successes | 16/20 | 17/20 |
| 3-action successes | 16/26 | 17/26 |
| 5-action successes | 16/36 | 13/36 |
| 8-action successes | 16/48 | 7/48 |

The candidate recovered 9 failures but regressed 19 successes, for a net loss
of 10. On the same 130 episodes, Delta q worsened from 0.1039 to 0.1064 rad and
Delta qdot worsened from 3.2108 to 3.2763 rad/s. Mean jerk improved from
804.173 to 564.957 rad/s^3 and foot slip improved from 0.1213 to 0.0859 m/s,
but the sequence-success regression is decisive.

The candidate is rejected and the v7 fallback is restored.

A follow-up candidate reused the existing compatibility-fallback reason so the
Runtime performed its already-validated live-state rematch after the partial
chain. On the identical 130 tasks it recovered 10 failures but regressed 21
successes. Its paired 2/3/5/8-action successes were 17/16/15/5, versus
16/16/16/16 for v7. Delta q and Delta qdot further worsened to 0.1075 rad and
3.3207 rad/s. This targeted-rematch variant is also rejected and removed.

Candidate evidence:

- `outputs_choreo_partial_bridge_probe_0`
- `outputs_choreo_partial_bridge_probe_1`
- `outputs_choreo_partial_bridge_broad_130`
- `outputs_choreo_partial_bridge_rematch_broad_130`

## Rejected changes

- Partial bridge chain plus final Hermite: the required 130-sequence replay
  recovered 9 failures but regressed 19 successes, including nine net
  8-action controls; fully reverted.
- Partial bridge chain plus targeted live-state rematch: the same replay
  recovered 10 failures but regressed 21 successes and retained only 5/48
  8-action successes; fully reverted.
- DOF-acceleration entry penalty: a 130-sequence test recovered 9 old failures
  but regressed 13 old successes, including eight 8-action controls. The code
  was fully reverted.
- Forced real-state rematch after every boundary: same 9 recoveries and 13
  regressions; reverted.
- Live correction seams: promising on 13 sequences but regressed stable kick
  sequences; not retained.
- Longer/shorter or mismatch-adaptive Hermite windows, fused correction
  prefixes, stand bridges, beam search, yaw-rate tuning, and rollback/recovery
  retries either reduced SR or found no additional valid path; not retained.
- Beam search was fully reverted to the original bounded greedy five-motion
  search.

## Required next step

Keep `outputs_table3_v7` as the complete paper row and report the strict-scope
result separately. A publishable strict-scope 5/8-action row requires expanding
the validated transition-motion library so that at least some complete
five-search paths exist; do not convert zero denominators into 100% SR.

## Verification commands

```powershell
python -m py_compile execution_runtime\matcher.py execution_runtime\orchestrator.py experiments\transition\run.py
python experiments\transition\run.py --self-check
python scripts\validation\validate_transition_planner.py
```

All three passed after restoring the v7 fallback.

Restored `run.py` SHA256:
`83f01bb6ec2d3fd10f17894ff5488d4003306486c274abf683dfe3de9eea506c`.

## Tracker-aware routing enabled

- `experiments/transition/run.py --tracker-aware` keeps the full Tracker
  registry instead of reducing it to GMT-only.
- Enabled candidates are `gmt_g1`, `opentrack_g1`, `sonic_g1`, and
  `twist2_g1`; HoloMotion and H-ACT retain their disabled profile state.
- The shared compatibility matrix is copied into the output directory before
  execution, so new evidence does not mutate the shared file.
- Raw records include `selected_tracker_ids`; manifests include the
  tracker-aware flag and loaded/enabled profiles.
- Real CUDA smoke `sequence_2_001_v0` passed with 2/2 actions, 1/1 boundary,
  and zero falls. Existing compatibility evidence ranked GMT first for all
  three tracked segments.
- Output: `outputs_tracker_aware_smoke_v1`.
