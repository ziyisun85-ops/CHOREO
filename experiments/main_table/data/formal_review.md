# Formal Benchmark Review

The validated draft is frozen unchanged: 100 behavior primitives, 500 canonical tasks, and one direct-command prompt per task.

OMG is integrated through its verified motion-only interface and frozen semantic evaluator. It therefore does not require a finite action-label adapter mapping. Other comparison baselines remain integration-unavailable and retain null mappings; unavailable methods report N/A rather than failures.

Transition- or composite-labelled CHOREO clips are retained as indivisible behavior primitives because each maps to one frozen action ID and one asset. The evaluator assigns one semantic label to the complete clip and does not count internal phases as action switches.

High-risk combat, dynamic, and low-posture actions remain in scope. Their stabilization, bridge, recovery, and tracker frames are part of the physical evaluation and Fall Rate.

`gold_action_ids` occur only in evaluator-owned JSONL and are not present in method config or adapter inputs.
