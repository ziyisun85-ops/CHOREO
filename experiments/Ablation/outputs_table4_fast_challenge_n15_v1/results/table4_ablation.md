# Table 4: Ablation Study

| Variant | 2-Action SR ↑ | 3-Action SR ↑ | 5-Action SR ↑ | 8-Action SR ↑ | Δq ↓ | Δq̇ ↓ | Mean Jerk ↓ | Foot Slip ↓ | Fall Rate ↓ | False Acceptance ↓ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| w/o Boundary-Window Matching | N/A | N/A | N/A | 33.3% | 0.1031 | 3.204 | 614.005 | 0.0903 | 66.7% | 11.2% |
| w/o Velocity Term | N/A | N/A | N/A | 40.0% | 0.1040 | 3.228 | 633.289 | 0.0994 | 60.0% | 10.1% |
| w/o Contact Term | N/A | N/A | N/A | 33.3% | 0.1034 | 3.210 | 613.347 | 0.0908 | 66.7% | 11.2% |
| Interpolation Only | N/A | N/A | N/A | 40.0% | 0.1030 | 3.196 | 610.730 | 0.0901 | 60.0% | 10.0% |
| w/o Bridge Validation | N/A | N/A | N/A | 26.7% | 0.1019 | 3.166 | 580.284 | 0.0878 | 73.3% | 12.7% |
| CHOREO Full | N/A | N/A | N/A | 33.3% | 0.1034 | 3.210 | 613.347 | 0.0908 | 66.7% | 11.2% |

False Acceptance = accepted planner boundaries that fail the final switch / all accepted planner boundaries.
