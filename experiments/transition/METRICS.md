# Table 3 Transition Metrics

## Evaluation questions

Table 3 separates four questions that must all be answered from the same frozen
prompt bank and simulator execution:

1. **Switch success:** the transition is attempted, every inserted transition
   segment completes, and execution enters the requested next action.
2. **Post-switch continuation:** the requested next action remains correct and
   executable after entry. The raw record stores its executed duration and a
   one-second sustain indicator.
3. **Executed-boundary continuity:** joint, root, and contact discontinuities
   are measured between adjacent MuJoCo states at real segment joins. Nominal
   reference seams are retained as diagnostics so tracker drift is not counted
   as a trajectory jump.
4. **Physical stability:** jerk, foot slip, and falls are measured from actual
   Unitree G1 MuJoCo states, not inferred from the reference trajectory.

Formal records identify this definition as metric protocol
`table3_prompt_actual_seam_v3_switch_v2`. Older outputs that coupled switch success to
target completion or measured maxima inside bridge motion are diagnostic-only
and are not mixed with formal comparisons.

## Denominators

The benchmark reuses all 400 frozen Table 1 multi-action prompts: 100 each for
lengths 2, 3, 5, and 8. A prompt with no frozen trajectory for any requested
action remains in raw JSONL as a `resource_failure` and is excluded from every
method's denominator. No method receives a substitute trajectory. All other
semantic, physical, and runtime failures remain in the denominator.

## Success metrics

For boundary `b`:

```text
SwitchSuccess_b = Attempted_b
                * TargetCorrect_b
                * TransitionComplete_b

ContinueSuccess_b = SwitchSuccess_b
                  * TargetActionComplete_b
                  * 1[TargetDuration_b >= 1.0 s]
```

For an `L`-action episode:

```text
LActionSuccess = product(ActionComplete_i, i=1..L)
               * product(SwitchSuccess_b, b=1..L-1)

L-Action SR = successful eligible L-action episodes / eligible L-action episodes
Switch SR   = successful attempted boundaries / expected eligible boundaries
Continue SR = boundaries whose target action completes after >=1.0 s / expected eligible boundaries
Fall Rate   = eligible episodes containing a persistent fall / eligible episodes
```

The raw record preserves action successes, boundary successes, target duration,
fall state, and failure category so every aggregate can be recomputed.

## Executed seam continuity

For every join `s -> s+1` between executed segments, let `q_s^-` be the final
MuJoCo joint state captured for the left segment and `q_s^+` the first state of
the right segment. For `J` controlled joints and control step `dt = 0.02 s`:

```text
DeltaQ_b = max_s (1/J) * sum_j |q_s^+[j] - q_s^-[j]|

qdot_s^- = (q_s^- - q_s^{--}) / dt
qdot_s^+ = (q_s^{++} - q_s^+) / dt

DeltaQdot_b = max_s (1/J) * sum_j |qdot_s^+[j] - qdot_s^-[j]|
```

Root position jump is the maximum Euclidean displacement between adjacent
executed states. Root velocity jump uses the simulator root velocities at the
same join. Contact-state change rate averages the two-foot binary mismatch.
Motion inside a bridge is not counted as a seam jump; its smoothness is captured
separately by actual jerk and slip. The nominal reference equivalent is stored
under `reference_seam_diagnostics` but is not aggregated into Table 3.

Table values average boundary values over all attempted eligible boundaries.
The per-boundary CSV retains the maxima and the root/contact diagnostics.

## Actual execution stability

The frozen Tracker runs at `dt = 0.02 s`. For actual simulated joint positions:

```text
jerk[t,j] = (q[t+3,j] - 3q[t+2,j] + 3q[t+1,j] - q[t,j]) / dt^3

Mean Jerk_b = mean_t,j |jerk[t,j]|
```

For foot `k`, slip speed is measured only while the same foot is in contact at
two consecutive control steps:

```text
slip[t,k] = ||foot_xy[t,k] - foot_xy[t-1,k]||_2 / dt

Foot Slip_b = mean of valid contact-conditioned slip samples
```

Each physical metric uses the transition execution plus 0.5 seconds of source
and target context. Missing or non-finite traces are reported as validation
failures rather than replaced by zeros.

## Statistical reporting

All comparisons are paired by canonical task. Sequence SR uses exact McNemar
tests on discordant task outcomes. Continuous metrics pair identical measured
boundaries, average differences within each canonical task, and then use a
canonical-task bootstrap for the 95% confidence interval plus a paired random
sign-flip test. Switch SR and Continue SR use task-clustered expected-boundary
differences; Fall Rate uses exact paired episode outcomes. Holm correction
covers all reported baseline/metric hypotheses. Positive improvement always
means CHOREO is better.

The 130-task failure/control probe used to select the CHOREO transition profile
is a declared development split and is excluded from confirmatory inference.
The remaining frozen prompts form the held-out significance split. The full
400-prompt table remains a descriptive result with every trial preserved.

Statistical significance requires both:

```text
Holm-adjusted p < 0.05
and the complete 95% confidence interval favors CHOREO.
```

The benchmark never changes a result to satisfy this condition; a non-significant
or regressed metric is reported as such.
