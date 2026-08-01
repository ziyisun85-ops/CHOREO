# Official-paper metric comparison for unresolved Table 1 baselines

This note records only values reported by the official papers. These values are
useful as protocol and sanity references, but they are not substituted for the
prompt-only 500-trial Table 1 evaluation because the datasets, evaluators,
success definitions, repetitions, and execution stacks differ.

## Closest reported values

| Method/component | Official paper protocol | Reported value | Closest Table 1 concept | Directly insertable? |
|---|---|---:|---|---|
| UniAct | UA-Net text-to-motion, 80/20 split, one instruction per experiment, Unitree G1 in MuJoCo | Success 83.1% | E2E success | No: different prompts, denominator, evaluator, and success rule |
| UniAct | Same text protocol | FID 1.69; MM-dist 2.45; R@1/2/3 41.59/54.28/60.63 | Semantic quality | No: retrieval/generative metrics, not exact canonical action matching |
| UniAct tracker | Low-quality references / unseen motions / train reconstruction | Success 95.4% / 95.2% / 100.0% | Physical execution | No: reference tracking, not prompt-conditioned execution |
| ARDY | HumanML3D text plus joint constraint, no test-time optimization | R-Precision 0.729; FID 0.044; skate 6.28%; joint error 4.15 cm; latency 0.15 s | Semantic/motion-generation quality | No: kinematic generator without robot physics |
| ARDY | Four-step interactive generation | Mean latency 33 ms | Planning latency | No: no matching Table 1 latency column |
| SONIC tracker | MuJoCo test-content / test-repetition / PHUMA | Success 98.7% / 99.6% / 97.0% | Physical SR | No: pre-recorded reference tracking and different failure thresholds |
| SONIC tracker | 123 real Unitree G1 sequences | Success 99.2%; MPJPE-L 25.7 mm | Physical SR | No: real-world tracker test, not Table 1 prompts |
| SONIC VLA | Five loco-manipulation tasks, 10--20 trials each | Mean success 75% | Long-horizon E2E | No: GR00T VLA, not the ARDY + SONIC pair |
| FRoM-W1 H-GPT | HumanML3D-X, three runs | FID 0.255; R Top-1 0.332; MM Dist 4.513; DIV 9.383; MModality 3.256 | Semantic quality | No: generated human-motion benchmark, not canonical action accuracy |
| FRoM-W1 H-ACT RPT | AMASS references on Unitree G1 | Tracking SR approximately 80--90% | Physical SR | No: range read from a figure and not the full language pipeline |
| FRoM-W1 H-ACT RFT | 30 sampled AMASS motions | Improvement becomes significant around 500 RL steps; paper reports about 15% MPJPE improvement | Physical adaptation | No: test-time policy updates violate the frozen Table 1 protocol |

UniAct defines success as completing the instruction without a fall or
significant instruction deviation. SONIC instead declares tracking failure
from reference-deviation thresholds. Those percentages therefore do not share
the same event definition.

## Parameters that can be compared without changing their meaning

| Parameter | UniAct | ARDY + SONIC | FRoM-W1 |
|---|---|---|---|
| Natural-language input | Yes | ARDY: yes | Yes |
| Unitree G1 execution | Yes, 29 DoF | SONIC: yes, 29 actuated joints | Yes, 21 DoF in the reported RL setup |
| Physics evaluation | MuJoCo | SONIC: MuJoCo/Isaac Lab; ARDY itself is kinematic | IsaacGym and MuJoCo |
| Frozen inference compatible | Yes | Yes for released ARDY and SONIC checkpoints | RPT only; the paper's RFT performs test-time RL updates |
| Main language model | Qwen2.5-3B | ARDY uses a text encoder; SONIC is a tracker | Llama-3.1-8B base, reported as a 9B H-GPT system |
| Robot/control rate | 50 Hz client tracking; timing table reports 20 Hz generation/control evaluation | SONIC control 50 Hz, command writer 500 Hz, planner 10 Hz | Controller rate must be taken from released policy config for local reproduction |
| Paper-native semantic proxy | R-precision/MM-dist | ARDY R-precision/FID | R Top-k/MM Dist/FID |
| Paper-native physical proxy | No-fall/instruction-deviation success; tracker success | SONIC motion-tracking success/MPJPE-L | H-ACT tracking success/MPJPE |
| Paper-native switch metric | None matching Table 1 | Modality switches demonstrated but no matching boundary SR | Policy switching demonstrated but no matching boundary SR |
| Paper-native fall rate | Not separately reported | Not separately reported | Not separately reported |

## Decision for the main table

1. Do not copy any paper-native value into the existing Table 1 numeric cells.
2. Use the values above as sanity ranges after each official local smoke/formal run.
3. Keep a separate appendix column named `Official-paper native metric` if a
   paper comparison is desired before all local integrations become runnable.
4. For FRoM-W1, evaluate the frozen RPT controller in Table 1. Report the
   paper's RFT result separately because it performs test-time gradient updates.
5. ARDY semantic/generation values and SONIC physical tracking values must stay
   separate until the complete ARDY + SONIC pipeline is executed; multiplying
   their independent success rates would be unsupported.

## Verified local paper files

| Paper | Official arXiv ID | Pages | Bytes | SHA-256 |
|---|---:|---:|---:|---|
| UniAct | 2512.24321 | 21 | 9,523,120 | `fb44c99e161ab7be08fed1f133e1a5b157745af326b691555ac912a774572e23` |
| ARDY | 2607.08741 | 14 | 7,421,876 | `3978bbae52cad22f8937a2e70fedc18f5cdef444f631fdcb801beb3de8d2a758` |
| SONIC | 2511.07820 | 37 | 31,184,279 | `772a2b296d0c2b640950deafd658001b51058bc4b129ef56ce531504b8adc1e5` |

FRoM-W1 was checked directly from the official arXiv HTML version. The first
UniAct search result was a different paper with the same acronym; it was
renamed to `universal_actions_2501.10105.pdf` and excluded from this audit.

## Official sources

- UniAct paper: https://arxiv.org/abs/2512.24321
- UniAct project: https://jnnan.github.io/uniact/
- ARDY paper: https://arxiv.org/abs/2607.08741
- ARDY project: https://research.nvidia.com/labs/sil/projects/ardy/
- SONIC paper: https://arxiv.org/abs/2511.07820
- SONIC project: https://nvlabs.github.io/GEAR-SONIC/
- FRoM-W1 paper: https://arxiv.org/abs/2601.12799
- FRoM-W1 project: https://openmoss.ai/FRoM-W1/

AI-assisted search and table extraction were used. Every value above was
checked against the official paper or project page; no secondary-source value
is included.

## Publication-ready table

The LaTeX version is stored in
`experiments/main_table/results/official_paper_native_metrics.tex`. It uses
`booktabs`, spans a two-column layout, and deliberately labels the values as
paper-native reference results rather than unified-protocol Table 1 results.
The citation keys `uniact2025`, `ardy2026`, `sonic2025`, and `fromw12026`
should be mapped to the manuscript bibliography.
