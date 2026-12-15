# Tracker-only comparison

This experiment supersedes the incomplete full-system baseline comparison. It
feeds the same 500 deterministic, approved CHOREO SkillMotion trajectories to
six frozen G1 trackers, one process at a time:

```text
GMT, OpenTrack, TWIST2, HoloMotion, SONIC, H-ACT
```

Each clip is capped at 3 seconds and resampled by the tracker adapter to 50 Hz.
No language model, motion generator, training, or test-time gradient update is
used.

| Metric | Definition |
|---|---|
| Tracking SR ↑ | Same as the Transition experiment: completed every reference frame with finite state and no fall; error and foot-slip thresholds do not affect success |
| Fall Rate ↓ | Root height below 0.20 m or body tilt above 120° |
| Joint MAE ↓ | Mean absolute angle error on the common 23 G1 joints, radians |
| Root Error ↓ | Mean Euclidean root-position error, meters |
| RTF ↑ | Reference duration divided by wall time |

`CHOREO (admission selector)` is not a fifth tracker. It reports the deployed
library mechanism: for each asset, admission evidence ranks success, fall,
Joint MAE, foot slip, then configured tracker priority. HoloMotion and H-ACT
are registered as supported opt-in profiles; GMT remains the default so
existing Runtime and transition behavior is unchanged.

Required output: 500 unique raw JSONL records per tracker plus one aggregate
CSV/JSON/Markdown table. Any resource or runtime failure remains in raw output.

The operator-requested reduced run uses the same first 30 deterministic
manifest entries for every tracker via `--all --count 30`. Its outputs use the
`tracker_only_n30` name and do not overwrite the existing 500-record evidence.
