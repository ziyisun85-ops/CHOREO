# Table 4 Ablation Progress

## Status

```text
Phase: 6
Status: fast_challenge_complete
Updated: 2026-07-29T18:31:11+09:00
```

## Phase 1: audit and protocol freeze

- Reused all 400 frozen multi-action prompts from Table 3.
- Fixed prompt, action IDs, frozen asset IDs, SkillMotion, GMT Tracker,
  Unitree G1 MuJoCo, reference/control rates, bridge library, seed, initial
  state, and maximum five inserted bridge motions.
- Preserved the active formal Transition worker PID 19372 and its Tracker
  workers 31628 and 27400.
- Defined False Acceptance as an accepted planner boundary whose final switch
  fails, divided by all accepted planner boundaries.

## Phase 2: implementation

- Added `run.py` as a parameterized reuse of `experiments/transition/run.py`.
- Added eight exact variants, raw JSONL resume, worker-local logs, aggregation,
  trace hashes, validation, CSV, Markdown, LaTeX, and full JSON output.
- Python compilation and the runnable self-check pass.

## Phase 3: formal execution

- The preserved Transition v3 job completed 400/400 before the ablation smoke.
- Smoke v1 preserved one runtime failure caused by a stale temporary bridge
  asset selection.
- The runner now re-pins all bridge actions to frozen formal-snapshot assets at
  each episode boundary.
- Smoke v2 passed 32/32 trials with zero runtime failures, zero trace-hash
  failures, and eight consistent expected missing-trajectory resource failures.
- Formal PID 10928 is running all 3,200 episodes serially with fsync/resume.

## Next

Monitor formal execution, retry only terminal runtime/resource transients, then
aggregate and validate Table 4.

## Phase 4: Transition-parity pilot

- The first 3,200-trial run completed but is retained as invalid evidence:
  CHOREO Full stopped on compatibility rejection while Transition v7 used the
  live-state Hermite fallback, and 323 runtime failures remained.
- Added explicit `--transition-parity`; rejected planner pairs now use the same
  `match.start_frame` Hermite fallback as Transition.
- Success remains the shared Transition definition: complete execution with
  finite state and no persistent fall. The requested infrastructure failures
  remain excluded from the SR denominator but preserved in raw JSONL.
- Compilation and the runnable self-check pass.
- Started PID 25932 for 30 fixed stratified tasks per variant (8/8/7/7 for
  2/3/5/8 actions), 240 total trials, in
  `outputs_table4_transition_parity_n30`.
- Completed 240/240 trials with zero duplicate keys, zero runtime failures,
  16 preserved resource failures, and 224 valid trace hashes.
- The pilot validation passed. Its table is an equivalence check only: because
  Transition-parity always falls back after a planner rejection, the Full and
  `w/o Safe Rejection` rows cannot identify a safe-rejection effect.

## Next

Monitor the new 5/8-action rerun, then aggregate and validate its 400 records.

## Phase 5: requested 5/8-action rerun

- Started PID 30948 with the Table 3 v7 success predicate and Transition-parity
  Hermite fallback.
- Every variant receives the same 50 frozen inputs: 25 five-action continuous
  sequences (`sequence_5_000_v0` through `sequence_5_024_v0`) and 25 eight-action
  sequences (`sequence_8_000_v0` through `sequence_8_024_v0`), for 400 episodes.
- Missing trajectory/action and the previously agreed infrastructure causes remain
  in raw JSONL but are excluded from the corresponding SR denominator.
- Output: `experiments/Ablation/outputs_table4_transition_parity_5x25_8x25`.
- The first process stopped at 350 records on `MemoryError: bad allocation`;
  after memory recovered, PID 14048 resumed from fsynced trial keys and completed
  the remaining 50 without duplicates.
- Validation passed: 400/400 records, 400 unique keys, 97 preserved resource
  failures, zero runtime failures, 303 trace files with zero hash failures.

## Phase 6: one-hour activation-balanced challenge set

- Added the opt-in `--fast-challenge`, `--velocity-scale`, and
  `--contact-scale` path without changing the default Table 4 protocol.
- Reference-only preflight considered `sequence_8_025_v0` through
  `sequence_8_099_v0`, found 57 resource-complete candidates, and froze 15
  tasks without reading MuJoCo outcomes.
- Selected-task activation: window 15/15, velocity 15/15, bridge retrieval
  14/15, bridge validation 15/15, and contact 0/15. Contact also changed no
  selected plan across all 57 candidates, so the limitation is retained.
- Ran six paper-table variants serially with velocity scale 0.25, contact scale
  2.0, frozen GMT, and Transition-parity fallback. The 90 formal episodes
  completed from 17:53:44 to 18:15:05 JST.
- Validation and aggregate-only rerun passed: 90 unique keys, 15 tasks per
  variant, zero resource/runtime failures, 90 valid trace hashes, and zero
  test-time updates.
- Output:
  `experiments/Ablation/outputs_table4_fast_challenge_n15_v1`.
