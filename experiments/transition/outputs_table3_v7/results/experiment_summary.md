# Table 3 Transition Experiment

- Episodes: 2000/2000 (400 frozen prompts per method)
- Missing-asset prompts excluded from every SR denominator: 61
- Expected boundaries represented in SR denominators: 5600
- Planner calls: 0; prompts index the frozen Table 1 sequences and are never sent to an LLM.
- Frozen assets: the formal Table 1 skill snapshot; asset IDs are checked during every executed episode.
- Missing frozen trajectories: episodes are preserved as resource failures but excluded from every method's SR denominator.
- Models, tracker, controller, and transition parameters remain frozen; test-time gradient updates are zero.

## Methods

- Direct: the minimum executable two-point unsmoothed concatenation into the fixed target entry.
- Fixed Hermite: 24-frame Hermite interpolation into the fixed target entry.
- Fixed Stand Bridge: 24-frame Hermite seams around the fixed `stable_stand_bridge` clip.
- Motion Matching: actual-state pose search followed by 24-frame Hermite interpolation.
- CHOREO: the existing adaptive compatibility search and validated transition-motion chain.

## Metric scope

- L-Action SR requires every requested action and switch to succeed.
- Delta q and Delta qdot are per-boundary maximum mean joint/frame reference discontinuities, averaged over boundaries.
- Mean Jerk and Foot Slip use actual MuJoCo traces over each transition plus 0.5 s context on both sides.
