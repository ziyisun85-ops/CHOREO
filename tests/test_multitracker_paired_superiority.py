import json

import yaml

from scripts.benchmarks.validate_multitracker_paired_superiority import validate


def _record(*, task_id, length, success, trackers, fall=False):
    return {
        "protocol": "multi_tracker_v1",
        "execution_device": "cpu",
        "task_id": task_id,
        "sequence_length": length,
        "predicted_action_ids": ["source", "target"],
        "asset_ids": ["asset_source", "asset_target"],
        "sequence_success": success,
        "fall": fall,
        "failure_category": None if success else "physical_failure",
        "actual_tracker_path": trackers,
    }


def _write_case(tmp_path, *, regress=False):
    tasks = [
        ("two_a", 2),
        ("two_b", 2),
        ("three", 3),
        ("five", 5),
        ("eight", 8),
    ]
    manifest = tmp_path / "tasks.json"
    manifest.write_text(json.dumps({"task_ids": [task_id for task_id, _ in tasks]}), encoding="utf-8")
    config = tmp_path / "criteria.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "paired_superiority": {
                    "control_tracker_id": "gmt_g1",
                    "bootstrap_iterations": 200,
                    "bootstrap_seed": 7,
                    "alpha": 0.05,
                    "minimum_distinct_actual_trackers": 3,
                    "minimum_actual_cross_tracker_switches": 5,
                    "minimum_strict_task_improvements": 5,
                }
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "comparison_manifest.json").write_text(
        json.dumps({"multi_integration_validation": {"integration_validation_allowed": True}}),
        encoding="utf-8",
    )
    rows = []
    for index, (task_id, length) in enumerate(tasks):
        control = _record(
            task_id=task_id,
            length=length,
            success=bool(regress and index == 0),
            trackers=["gmt_g1"],
        )
        multi = _record(
            task_id=task_id,
            length=length,
            success=not (regress and index == 0),
            trackers=["gmt_g1", "sonic_g1", "hact_g1"],
        )
        rows.append(
            {
                "task_id": task_id,
                "sequence_length": length,
                "predicted_action_ids": ["source", "target"],
                "single_gmt": control,
                "multi_tracker": multi,
            }
        )
    (tmp_path / "raw_pairs.jsonl").write_text(
        "\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8"
    )
    return config, manifest


def test_paired_superiority_requires_all_strict_conditions(tmp_path):
    config, manifest = _write_case(tmp_path)
    result = validate(tmp_path, criteria_config=config, task_manifest=manifest)
    assert result["verdict"] == "superiority_proven"
    assert result["outcomes"]["multi_wins"] == 5
    assert result["outcomes"]["multi_losses"] == 0
    assert result["conditions"]["actual_switch_per_sequence_length"]
    assert result["conditions"]["exact_mcnemar_positive"]
    assert result["conditions"]["paired_bootstrap_lower_bound_positive"]


def test_paired_superiority_rejects_a_single_task_regression(tmp_path):
    config, manifest = _write_case(tmp_path, regress=True)
    result = validate(tmp_path, criteria_config=config, task_manifest=manifest)
    assert result["verdict"] == "superiority_not_proven"
    assert result["outcomes"]["multi_losses"] == 1
    assert not result["conditions"]["no_task_regressions"]
