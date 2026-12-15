# Tracker-Aware Skill Execution

> Paper-ready method text. The final “Evidence boundary” paragraph is an
> author note and should not be copied into the manuscript.
>
> Protocol status: this is an experimental, non-mainline design. New CHOREO
> execution is restricted by `agent.md` to `final_93p8_v1`, CPU, and single
> frozen `gmt_g1`; tracker-aware execution must not be used for a new run.

## Tracker-Aware Skill Execution

CHOREO represents every executable motion as a canonical SkillMotion
\(\mathcal{M}_i\) with trajectory
\(\boldsymbol{\tau}_i=\{(\mathbf p_t,\mathbf q_t,
\mathbf q^{\mathrm{dof}}_t)\}_{t=1}^{T_i}\), where root orientation uses
`xyzw` quaternions and the joint vector follows the canonical 23-DoF G1 order.
This representation is independent of the Tracker used for execution. For
each Tracker \(\mathcal{T}_k\) with frozen policy \(\pi_k\), a Model Profile
\(\mathcal{P}_k\) stores:

1. identity and provenance: Tracker ID and type, implementation revision,
   checkpoint path and SHA256, license, enabled/status flags, and deterministic
   tie-breaking priority;
2. embodiment and task support: robot and MuJoCo model, supported action
   categories, native joint names and ordering, root conventions, and
   entry/exit conditions;
3. execution contract: reference, observation, policy-output, controlled-joint,
   and actuator dimensions; reference, control, and simulation frequencies;
   reference, observation, and action types; action scale, PD gains, and
   normalization constants; and
4. adapter and validation data: the reference adapter
   \(\phi_k^{\mathrm{ref}}\), observation adapter
   \(\phi_k^{\mathrm{obs}}\), and the offline statistics
   \(\mathbf v_{ik}\) indexed by the exact SkillMotion fingerprint and
   checkpoint SHA256.

The static fields are stored in `configs/trackers/*.yaml`; the
SkillMotion-specific statistics are stored in the compatibility matrix. The
profile and its indexed validation record together constitute
\(\mathcal{P}_k\). Table~\(\ref{tab:tracker-profiles}\) should report the
following native contracts.

| Tracker \(\mathcal{T}_k\) | Ref. joints | Observation | Policy output | Ref./control/sim. rate (Hz) | \(\phi_k^{\mathrm{obs}}\) |
|---|---:|---:|---:|---:|---|
| GMT | 23 | 2154 | 23 | 50/50/1000 | proprioceptive history 20 + future mimic reference 20 |
| OpenTrack | 29 | 162 | 29 | 50/50/500 | official G1 general-tracking observation |
| TWIST2 | 29 | 1432 | 29 | 50/100/1000 | mimic 35 + proprioception 92 with history 10 and future reference 35 |
| HoloMotion | 29 | 604 | 29 | 50/50/500 | official history-and-future reference observation |
| SONIC | 29 | 1762/994 | 29 | 50/50/500 | official encoder input and 10-step decoder history |
| H-ACT | 29 | 1821 | 21 | 50/50/1000 | sparse-keypoint task features + history 25 |

### Compatibility and offline validation

We use a hard, non-learned compatibility indicator rather than a tuned
classifier. Let \(h_{ik}^{(m)}\in\{0,1\}\) denote the following predicates:

- \(\mathcal{T}_k\) is enabled and marked `supported`;
- its embodiment is Unitree G1 and the checkpoint SHA256 matches
  \(\mathcal{P}_k\);
- the category of \(\mathcal{M}_i\) belongs to the profile's supported action
  categories;
- \(\phi_k^{\mathrm{ref}}\) can map the canonical 23-DoF trajectory to the
  native joint order and reference frequency;
- runtime initialization verifies the declared reference, observation,
  policy-output, controlled-joint, and actuator dimensions; and
- immutable runtime resources pass a planning-time preflight.

We define

\[
\operatorname{Compat}(\mathcal{M}_i,\mathcal{T}_k)
= C_{ik}=\prod_m h_{ik}^{(m)},\qquad
\mathcal{K}_i=\{k\mid C_{ik}\ge \theta_C\},
\quad \theta_C=1.
\]

Thus all hard predicates must hold; \(\theta_C\) was fixed before evaluation
and is not estimated from test performance. An exact trajectory/checkpoint
record is preferred for utility estimation; frozen category and global priors
are used when the exact record is absent. In the historical opt-in runtime,
the enabled profiles are GMT, OpenTrack, TWIST2, and SONIC. HoloMotion and
H-ACT are historical validation entries, not current routing candidates.

The dedicated validation set contains the first 30 trajectories of the frozen
500-SkillMotion manifest after deterministic SHA256 ordering with seed
20260728. Every trajectory is approved by the admission gate, capped at
3.0 s, and evaluated once with each of the six frozen Trackers, giving
\(30\times6=180\) rollouts. Hence the current per-pair rollout count is
\(R_{ik}=1\); the corresponding success and fall rates are binary. We report
this single-rollout design as a limitation rather than implying repeated
initial-state coverage.

All Trackers receive the same initial state. The first reference root
translation is shifted to \(x=y=0\), while its height, root orientation, and
23 joint angles are retained. Root linear velocity, root angular velocity, and
all joint velocities are set to zero. No perturbation or randomized reset is
used in this validation set.

For rollout \(j\), let \(F_{ikj}\) be the number of executed control frames and
let \(T_{ikj}\) be the required number. The validation statistics
\(\mathbf v_{ik}=(r^{\mathrm{succ}}_{ik},r^{\mathrm{fall}}_{ik},
e^{\mathrm{track}}_{ik},e^{\mathrm{slip}}_{ik})\) are

\[
r^{\mathrm{succ}}_{ik}
=\frac{1}{R_{ik}}\sum_{j=1}^{R_{ik}}
\mathbb{1}[F_{ikj}=T_{ikj}\land\text{finite state}\land\neg\text{fall}],
\]

\[
r^{\mathrm{fall}}_{ik}
=\frac{1}{R_{ik}}\sum_{j=1}^{R_{ik}}
\mathbb{1}\!\left[\exists t:
z^{\mathrm{root}}_t<0.20\ {\rm m}\ \lor\
\operatorname{tilt}(\mathbf q_t)>120^\circ\right],
\]

\[
e^{\mathrm{track}}_{ik}
=\frac{\sum_j\sum_{t=1}^{F_{ikj}}\sum_{d=1}^{23}
\left|q^{\mathrm{robot}}_{jtd}-q^{\mathrm{ref}}_{jtd}\right|}
{23\sum_j F_{ikj}},
\]

and

\[
e^{\mathrm{slip}}_{ik}
=\frac{1}{|\mathcal C_{ik}|}
\sum_{(j,t,f)\in\mathcal C_{ik}}
\frac{\|\mathbf p^{f,xy}_{j,t}-\mathbf p^{f,xy}_{j,t-1}\|_2}
{\Delta t_k}.
\]

Here \(\mathcal C_{ik}\) contains consecutive frame pairs for which foot \(f\)
is in contact in both frames. Contact is defined as foot height within
0.03 m of that foot's minimum rollout height; if \(\mathcal C_{ik}\) is empty,
foot slip is zero. Tracking error uses the common 23 G1 joints even for
29-DoF Trackers. A validation fall is triggered by any violating control
frame; it must not be conflated with the persistent-fall rule used by the
long-sequence benchmark.

The runtime normalizes tracking error, foot slip, and joint-limit violation by
configured scales, then computes

\[
U_{ik}=w_s\operatorname{WilsonLCB}_{ik}
+w_c r^{\mathrm{completion}}_{ik}
-w_f r^{\mathrm{fall}}_{ik}
-w_t\bar e^{\mathrm{track}}_{ik}
-w_l\bar e^{\mathrm{slip}}_{ik}
-w_j\bar e^{\mathrm{joint}}_{ik}
-w_u u_{ik}.
\]

Here \(u_{ik}\) covers small-sample, missing-metric, and prior uncertainty.
The historical opt-in configuration uses weights
\((w_s,w_c,w_f,w_t,w_l,w_j,w_u)=(1.0,0.25,0.50,0.10,0.10,0.10,0.25)\), prior
strength 5.0, and unseen-asset penalty 0.35. Sequence routing uses dynamic
programming over these utilities and subtracts switch, boundary-state,
contact, pair-failure, high-dynamic, and uncertainty costs. For a single
segment we select

\[
k_i^\ast=\arg\max_{k\in\mathcal K_i}U_{ik},
\]

breaking an exact tie by default-Tracker preference, frozen profile priority,
and then Tracker ID. If
\(\mathcal K_i=\varnothing\), execution terminates with
`no_eligible_tracker`; the episode is retained as a compatibility/resource
failure, and an unvalidated GMT execution is not substituted.

### Tracker-specific closed-loop execution

The selected Tracker is fixed before the first control step of
\(\mathcal{M}_i\) and is not changed during that SkillMotion. Its reference
adapter resamples \(\boldsymbol{\tau}_i\) to the native reference rate, maps
the canonical 23 joints to the declared native order (including deterministic
23-to-29 expansion when required), converts quaternion convention, and
constructs any required future-reference window:

\[
\mathbf r_t=\phi_{k_i^\ast}^{\mathrm{ref}}
(\boldsymbol{\tau}_i,t).
\]

At control step \(t\), the observation adapter combines the current robot
state \(\mathbf x_t\), the native reference, and the Tracker-specific
proprioceptive/reference history:

\[
\mathbf o_t=\phi_{k_i^\ast}^{\mathrm{obs}}
(\mathbf x_t,\mathbf r_t).
\]

The frozen Tracker policy then produces the native control command,

\[
\mathbf a_t=\pi_{k_i^\ast}(\mathbf o_t),
\]

which is mapped through the profile's action scale, joint order, and PD gains
to MuJoCo actuator targets. Tracker checkpoints, policy parameters, adapters,
normalizers, scoring weights, compatibility thresholds, and the selected
\(k_i^\ast\) remain unchanged throughout execution; test-time gradient updates
are zero.

This mechanism is **per-SkillMotion Tracker selection**. A bridge that is
invoked as an ordinary registered SkillMotion with its own asset ID may be
validated and selected in the same way. In the current transition runtime,
however, sequence planning is computed over SkillMotion segments. Inserted
transition/bridge segments are limited to the active and pending Trackers and
do not have independent pairwise validation evidence. Accordingly, we do not
claim joint optimization of transition construction and Tracker compatibility.

## Evidence boundary (author note; exclude from the paper)

The offline tracker-only aggregates and unit-level routing evidence are
traceable, but preserved real end-to-end evidence does not demonstrate a
cross-Tracker handoff. The router now performs resource preflight, risk-aware
sequence scoring, and fail-closed one-shot execution. GMT, OpenTrack, TWIST2,
and SONIC expose canonical joint-position targets and apply the configured
linear/smoothstep handoff ramp in target space. This implementation has
unit/static coverage but no authorized real cross-Tracker replay. No new
tracker-aware run is authorized by the current repository protocol. Do not
present this mechanism as an evaluated mainline result without explicit
protocol authorization and pairwise closed-loop handoff validation.
