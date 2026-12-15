import importlib.util
import json
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_gmt_sonic_protocol_has_a_separate_fail_closed_cli_contract(monkeypatch):
    run = load_module("transition_run_gmt_sonic", "experiments/transition/run.py")
    # Argument validation is independent of the archived workspace hashes.
    monkeypatch.setattr(run, "final_gmt_sonic_evidence_errors", lambda _config: [])
    monkeypatch.setattr(run, "enabled_pairwise_validation_errors", lambda _config, _ids: [])
    manifest = "experiments/transition/config/fair_transition_tasks_130.json"
    valid = run.parser().parse_args(
        [
            "--methods",
            "choreo",
            "--device",
            "cpu",
            "--protocol",
            "final_93p8_gmt_sonic_v1",
            "--tracker-aware",
            "--task-manifest",
            manifest,
        ]
    )
    run.validate_new_execution_args(valid)
    config = run.load_tracker_aware_config("final_93p8_gmt_sonic_v1")
    assert config["tracker"]["enabled_tracker_ids"] == ["gmt_g1", "sonic_g1"]
    for extra, reason in (
        ([], "requires --tracker-aware"),
        (["--tracker-aware", "--tracker-routing-mode", "asset_greedy"], "freezes its tracker routing configuration"),
        (["--tracker-aware", "--tracker-execution-protocol", "reset_and_retry"], "requires the one_shot execution protocol"),
    ):
        args = run.parser().parse_args(
            [
                "--methods",
                "choreo",
                "--device",
                "cpu",
                "--protocol",
                "final_93p8_gmt_sonic_v1",
                "--task-manifest",
                manifest,
                *extra,
            ]
        )
        with pytest.raises(SystemExit, match=reason):
            run.validate_new_execution_args(args)


def test_historical_gmt_sonic_evidence_rejects_current_mainline_hash():
    run = load_module("transition_run_gmt_sonic_frozen_evidence", "experiments/transition/run.py")
    config = run.load_tracker_aware_config("final_93p8_gmt_sonic_v1")
    assert run.sha256(ROOT / "configs/harness.yaml") != config["evidence"]["harness_sha256"]
    errors = run.final_gmt_sonic_evidence_errors(config)
    assert any(error.startswith("frozen_input_sha256_mismatch:harness_sha256:") for error in errors)
    args = run.parser().parse_args([
        "--methods", "choreo", "--device", "cpu",
        "--protocol", "final_93p8_gmt_sonic_v1", "--tracker-aware",
        "--task-manifest", "experiments/transition/config/fair_transition_tasks_130.json",
    ])
    with pytest.raises(SystemExit, match="frozen_input_sha256_mismatch:harness_sha256:"):
        run.validate_new_execution_args(args)


def _write_preflight(tmp_path: Path, validator):
    pairwise = tmp_path / "pairwise.json"
    pairwise.write_text(
        json.dumps({"integration_entry_allowed": True}), encoding="utf-8"
    )
    config = {
        "tracker_routing": {
            "validated_handoff_routes": [
                {
                    "source_asset_id": "asset_source",
                    "target_asset_id": "asset_target",
                    "source_tracker_id": "gmt_g1",
                    "target_tracker_id": "sonic_g1",
                    "pairwise_validation": "pairwise.json",
                    "pairwise_validation_sha256": validator.sha256(pairwise),
                }
            ]
        },
        "acceptance": {
            "expected_tasks": 130,
            "expected_by_length": {2: 20, 3: 26, 5: 36, 8: 48},
            "minimum_successes_overall": 125,
            "minimum_successes_by_length": {2: 20, 3: 26, 5: 32, 8: 47},
            "maximum_falls": 5,
            "minimum_sonic_requested_skill_segments": 1,
            "minimum_quality_admitted_cross_tracker_switches": 1,
        },
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config), encoding="utf-8")
    task_manifest = tmp_path / "tasks.json"
    task_manifest.write_text(json.dumps({"task_ids": ["task"]}), encoding="utf-8")
    trace = tmp_path / "trace.bin"
    trace.write_bytes(b"real trace")
    attempt_gmt = {
        "executed_tracker": "gmt_g1",
        "quality_admitted": True,
    }
    attempt_sonic = {
        "executed_tracker": "sonic_g1",
        "quality_admitted": True,
    }
    reports = [
        {
            "segment_type": "skill",
            "action_id": "source",
            "executed_tracker": "gmt_g1",
            "attempts": [attempt_gmt],
        },
        {
            "segment_type": "transition",
            "action_id": "target",
            "executed_tracker": "sonic_g1",
            "source_asset_id": "asset_source",
            "target_asset_id": "asset_target",
            "switch_requested": True,
            "switch_execution_started": True,
            "switch_executed": True,
            "switch_completed": True,
            "warm_start": {"committed": True},
            "attempts": [attempt_sonic],
        },
        {
            "segment_type": "skill",
            "action_id": "target",
            "executed_tracker": "sonic_g1",
            "attempts": [attempt_sonic],
        },
    ]
    row = {
        "trial_key": "choreo|task|20260726",
        "task_id": "task",
        "sequence_length": 2,
        "protocol": "final_93p8_gmt_sonic_v1",
        "execution_device": "cpu",
        "tracker_aware": True,
        "persistent_fall_frames": 25,
        "recovery_executable": False,
        "test_time_gradient_updates": 0,
        "action_ids": ["source", "target"],
        "action_successes": [True, True],
        "boundaries": [
            {
                "attempted": True,
                "target_correct": True,
                "transition_success": True,
            }
        ],
        "sequence_success": True,
        "fall": False,
        "failure_category": None,
        "actual_tracker_path": ["gmt_g1", "sonic_g1"],
        "tracker_segment_reports": reports,
        "trace_path": "trace.bin",
        "trace_sha256": validator.sha256(trace),
    }
    output = tmp_path / "output"
    (output / "results").mkdir(parents=True)
    (output / "raw_trials.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    (output / "run_status.json").write_text(
        json.dumps({"status": "complete", "completed": 1, "expected": 1}),
        encoding="utf-8",
    )
    (output / "run_manifest.json").write_text(
        json.dumps(
            {
                "protocol": "final_93p8_gmt_sonic_v1",
                "methods": ["choreo"],
                "device": "cpu",
                "tracker_aware": True,
                "enabled_tracker_profiles": ["gmt_g1", "sonic_g1"],
                "route_profiles_by_method": {"choreo": "final_93p8_v1"},
                "persistent_fall_frames_by_method": {"choreo": 25},
                "test_time_gradient_updates": 0,
                "gold_action_ids_read_by_method": False,
                "tracker_assignment_timing": "pre_execution_per_sequence",
                "tracker_online_outcome_updates": False,
                "execution_scope": "preflight",
                "input_hashes": {},
            }
        ),
        encoding="utf-8",
    )
    (output / "results/table3_transition_full.json").write_text(
        json.dumps([{"Method": "CHOREO", "Episodes": 1}]), encoding="utf-8"
    )
    return output, config_path, task_manifest


def test_gmt_sonic_preflight_validator_accepts_only_the_admitted_route(
    tmp_path, monkeypatch
):
    validator = load_module(
        "validate_final_gmt_sonic_test",
        "scripts/benchmarks/validate_final_gmt_sonic_run.py",
    )
    output, config, tasks = _write_preflight(tmp_path, validator)
    monkeypatch.setattr(validator, "ROOT", tmp_path)
    monkeypatch.setattr(validator, "CONFIG_PATH", config)
    monkeypatch.setattr(validator, "TASK_MANIFEST_PATH", tasks)
    monkeypatch.setattr(validator, "frozen_evidence_errors", lambda _config: [])
    result = validator.validate(output, preflight=True)
    assert result["status"] == "passed"
    assert result["promotion_status"] == "not_evaluated"
    assert result["actual_cross_tracker_switches"] == 1

    raw_path = output / "raw_trials.jsonl"
    row = json.loads(raw_path.read_text(encoding="utf-8"))
    row["tracker_segment_reports"][1]["source_asset_id"] = "not_admitted"
    raw_path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    rejected = validator.validate(output, preflight=True)
    assert rejected["status"] == "failed"
    assert rejected["route_failures"]
