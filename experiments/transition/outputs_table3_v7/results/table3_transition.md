# Table 3: Transition Comparison

| Method | 2-Action SR | 3-Action SR | 5-Action SR | 8-Action SR | Delta q (rad) | Delta qdot (rad/s) | Mean Jerk (rad/s^3) | Foot Slip (m/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Direct | 85.4% | 69.3% | 58.2% | 22.4% | 0.3113 | 10.015 | 840.860 | 0.1247 |
| Fixed Hermite | 77.1% | 73.9% | 65.8% | 36.8% | 0.0893 | 2.764 | 534.006 | 0.0853 |
| Fixed Stand Bridge | 83.3% | 73.9% | 51.9% | 34.2% | 0.0939 | 2.876 | 379.773 | 0.0967 |
| Motion Matching | 91.7% | 81.8% | 64.6% | 35.5% | 0.0915 | 2.840 | 509.281 | 0.0775 |
| CHOREO | 95.8% | 88.6% | 74.7% | 57.9% | 0.1003 | 3.105 | 718.869 | 0.1294 |

SR is the fraction of available frozen Table 1 sequences whose actions and switches all finish; prompts missing a frozen trajectory are excluded from every method's denominator.
Delta q and Delta qdot average each boundary route's maximum mean joint/frame discontinuity. Mean Jerk and Foot Slip use actual MuJoCo joint and contact traces in the transition window.
