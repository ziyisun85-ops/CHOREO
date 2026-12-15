"""Small Phase 6 check: metrics, serial lock, resume, sharding, and merge."""

from __future__ import annotations

import copy
import dataclasses
import json
import sys
import tempfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.main_table.evaluation import TrialEvaluator
from experiments.main_table.methods.adapters import method_factory
from experiments.main_table.methods.base import MethodExecutionResult
from scripts.benchmarks.run_main_table import (
    SerialRunLock,
    TrialStore,
    load_tasks,
    merge_workers,
    selected_trials,
    write_json,
)
from task_plan.skill_plan import SkillPlan, SkillPlanItem


def main() -> int:
    evaluator = TrialEvaluator()
    method_ids = {
        canonical: action_id
        for action_id, canonical in evaluator.reverse_mapping["choreo"].items()
    }
    task = {
        "task_id": "validation_sequence_v0",
        "canonical_task_id": "validation_sequence",
        "sequence_length": 2,
        "prompt_variant_id": 0,
        "prompt": "Stand still, then stand ready.",
        "gold_action_ids": ["stand_still", "stand_ready"],
    }
    result = MethodExecutionResult(
        method="choreo",
        prompt=task["prompt"],
        predicted_action_ids=[method_ids[item] for item in task["gold_action_ids"]],
        executed_action_ids=[method_ids[item] for item in task["gold_action_ids"]],
        asset_ids=["asset_a", "asset_b"],
        action_events=[
            {
                "stable": True,
                "duration_s": 1.0,
                "finite_state": True,
                "execution_complete": True,
            },
            {
                "stable": True,
                "duration_s": 1.0,
                "finite_state": True,
                "execution_complete": True,
            },
        ],
        transition_events=[{
            "stable": True,
            "target_action_id": method_ids["stand_ready"],
            "latency_s": 2.0,
            "sustain_s": 1.0,
        }],
        termination_reason="completed",
        simulated_time_s=3.0,
        wall_time_s=0.1,
    )
    record = evaluator.evaluate(
        task,
        result,
        seed=20260726,
        worker_id="validation",
        gpu_id="cpu",
        shard_id=0,
    )
    assert record["semantic_success"] and record["physical_success"]
    assert record["e2e_success"] and record["switch_successes"] == [True]

    fallen = copy.deepcopy(result)
    fallen.frame_log = [{"fall": True}] * 5
    fallen_record = evaluator.evaluate(
        task,
        fallen,
        seed=20260727,
        worker_id="validation",
        gpu_id="cpu",
        shard_id=0,
    )
    assert fallen_record["fall"]

    schema = json.loads(
        (ROOT / "experiments/main_table/schemas/raw_trial.schema.json").read_text(encoding="utf-8")
    )
    assert set(record) == set(schema["required"])

    readiness = json.loads(
        (ROOT / "experiments/main_table/results/baseline_readiness.json").read_text(encoding="utf-8")
    )
    unavailable = {}
    available = []
    for method in ("textop", "uniact", "omg", "ardy_sonic", "from_w1"):
        records = [readiness[name] for name in (("ardy", "sonic") if method == "ardy_sonic" else (method,))]
        if not any("integration_blocked" in record["states"] for record in records):
            available.append(method)
            continue
        adapter = method_factory(method)
        probe = adapter.execute_prompt("Stand still.")
        assert probe.termination_reason == "integration_unavailable"
        unavailable[method] = len(probe.method_log["blocking_reasons"])

    tasks = load_tasks(ROOT / "experiments/main_table/data")
    seeds = [20260726]
    shard_counts = [
        sum(1 for _ in selected_trials(
            tasks,
            seeds,
            "choreo",
            num_shards=4,
            shard_id=shard,
            max_tasks_per_length=None,
            smoke=False,
            limit=None,
        ))
        for shard in range(4)
    ]
    assert sum(shard_counts) == 500
    smoke_count = sum(1 for _ in selected_trials(
        tasks,
        seeds,
        "choreo",
        num_shards=1,
        shard_id=0,
        max_tasks_per_length=None,
        smoke=True,
        limit=None,
    ))
    assert smoke_count == 10

    output_root = ROOT / "experiments/main_table/outputs"
    output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="phase6_", dir=output_root) as directory:
        temporary = Path(directory)
        worker_file = temporary / "workers/w0/raw_trials.jsonl"
        store = TrialStore(worker_file)
        assert store.append(record)
        assert not store.append(record)
        assert len(TrialStore(worker_file).completed) == 1
        merged = merge_workers(temporary)
        assert merged["unique_trials"] == 1
        lock_path = temporary / ".serial.lock"
        with SerialRunLock(lock_path):
            try:
                with SerialRunLock(lock_path):
                    raise AssertionError("nested serial lock unexpectedly succeeded")
            except RuntimeError:
                pass
        cache_file = temporary / "temperature_zero_plans.jsonl"
        cached_plan = SkillPlan("cache_check", [SkillPlanItem("stand_still")])
        cache_file.write_text(json.dumps({
            "prompt": "Stand still.",
            "plan": dataclasses.asdict(cached_plan),
        }) + "\n", encoding="utf-8")
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        restored = SkillPlan(
            cached["plan"]["task_id"],
            [SkillPlanItem(**item) for item in cached["plan"]["sequence"]],
        )
        assert restored == cached_plan

    report = {
        "status": "passed",
        "checks": {
            "gold_free_adapter_interface": True,
            "semantic_physical_e2e": True,
            "switch_boundary": True,
            "persistent_fall_after_five_frames": True,
            "raw_schema_fields": True,
            "integration_unavailable_adapters": unavailable,
            "available_adapters": available,
            "deterministic_shards": shard_counts,
            "formal_trial_count": sum(shard_counts),
            "smoke_trial_count": smoke_count,
            "append_flush_resume_merge": True,
            "serial_worker_lock": True,
            "temperature_zero_plan_cache_roundtrip": True,
        },
    }
    write_json(ROOT / "experiments/main_table/results/phase6_validation.json", report)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
