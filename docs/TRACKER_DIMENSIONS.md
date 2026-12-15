# Tracker profiles vs. paper Table S3

Source of truth: `configs/trackers/<id>.yaml`. Gated by `tests/test_table_s3.py`.
All eight candidates reference and control 29 joints; native adapters map policy
outputs to those 29 joints (FRoM-W1 / H-ACT emits 21). `auto` = defined by model metadata.

| Paper name | Tracker id | Observation | Policy output | Control/Reference/Physics (Hz) | Match |
| --- | --- | --- | --- | --- | --- |
| SONIC | `sonic_g1` | 1,762 | 29 | 50/50/500 | ✓ |
| MimicLite | `mimiclite_g1` | 839 | 29 | 50/50/200 | ✓ |
| TWIST2 | `twist2_g1` | 1,432 | 29 | 100/50/1,000 | ✓ |
| OpenTrack | `opentrack_g1` | 162 | 29 | 50/50/500 | ✓ |
| FRoM-W1 | `hact_g1` | 1,821 | 21 | 50/50/1,000 | ✓ |
| HoloMotion | `holomotion_g1` | 604 | 29 | 50/50/500 | ✓ |
| ProtoMotions GTP | `protomotions_gtp_g1` | auto | 29 | 50/50/1,000 | ✓ |
| Humanoid-GPT | `humanoid_gpt_g1` | 136 | 29 | 50/50/250 | ✓ |

`gmt_g1` (2154 / 23 / 23 joints) is not a Table S3 candidate. It is kept only for
the qvel convention and historical reports; the runtime rejects it under the
29-joint requirement.

Eq. (2) tie-break order by ascending tracker id: `hact_g1`, `holomotion_g1`,
`humanoid_gpt_g1`, `mimiclite_g1`, `opentrack_g1`, `protomotions_gtp_g1`,
`sonic_g1`, `twist2_g1` — the order stated in App. C.
