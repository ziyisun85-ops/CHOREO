import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]


def load_transition_run():
    path = ROOT / "experiments/transition/run.py"
    spec = importlib.util.spec_from_file_location("transition_run_mainline", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_new_execution_requires_explicit_frozen_mainline_contract():
    run = load_transition_run()
    manifest = "experiments/transition/config/fair_transition_tasks_130.json"
    args = run.parser().parse_args(
        [
            "--methods", "choreo",
            "--device", "cpu",
            "--protocol", "final_93p8_v1",
            "--task-manifest", manifest,
        ]
    )
    run.validate_new_execution_args(args)

    for invalid in (
        [],
        ["--methods", "choreo", "--device", "cpu", "--task-manifest", manifest],
        [
            "--methods", "choreo", "--device", "cuda:0",
            "--protocol", "final_93p8_v1", "--task-manifest", manifest,
        ],
        [
            "--methods", "choreo", "--device", "cpu",
            "--protocol", "final_93p8_v1", "--task-manifest", manifest,
            "--tracker-aware",
        ],
    ):
        with pytest.raises(SystemExit):
            run.validate_new_execution_args(run.parser().parse_args(invalid))


def test_final_aggregate_labels_the_real_execution_contract(tmp_path):
    run = load_transition_run()
    row = {
        "trial_key": "choreo|sequence_2_test|20260726",
        "method": "choreo",
        "method_label": "CHOREO",
        "task_id": "sequence_2_test",
        "sequence_length": 2,
        "protocol": "final_93p8_v1",
        "persistent_fall_frames": 25,
        "action_successes": [True, True],
        "boundaries": [{
            "attempted": True,
            "target_correct": True,
            "transition_success": True,
            "switch_success": True,
            "target_sustain_success": True,
        }],
        "fall": False,
        "failure_category": None,
        "failure_message": None,
    }
    (tmp_path / "raw_trials.jsonl").write_text(
        json.dumps(row) + "\n", encoding="utf-8"
    )
    run.aggregate(
        tmp_path,
        protocol="final_93p8_v1",
        fall_frames_by_method={"choreo": 25},
    )
    report = (tmp_path / "results/table3_transition.md").read_text(
        encoding="utf-8"
    )
    assert "final single-method CHOREO system profile" in report
    assert "25-frame persistent-fall" in report
    assert "not the five-method `transition_only` fairness protocol" in report


def test_multitracker_integration_requires_exact_enabled_pairwise_evidence():
    run = load_transition_run()
    config = run.load_tracker_aware_config()
    baseline_errors = run.enabled_pairwise_validation_errors(
        config, ["gmt_g1", "sonic_g1"]
    )
    if baseline_errors and all(
        error.startswith("enabled_pairwise_validation_missing_file")
        for error in baseline_errors
    ):
        pytest.skip(
            "frozen GMT->SONIC pairwise evidence is not distributed with this "
            f"artifact: {baseline_errors[0]}"
        )
    assert baseline_errors == []
    mismatch = run.enabled_pairwise_validation_errors(
        config, ["gmt_g1", "sonic_g1", "twist2_g1"]
    )
    assert len(mismatch) == 1
    assert mismatch[0].startswith("enabled_pairwise_tracker_set_mismatch")


@pytest.mark.requires_skill_payload("sm_3dff979446cb", "sm_9a4fbc479ea2")
def test_stable_exit_separates_tracking_limited_and_slip_limited_assets():
    run = load_transition_run()
    config = run.load_final_93p8_config()["stable_exit"]

    tracking_limited_end, tracking_evidence = run.asset_stable_exit_frames(
        "sm_3dff979446cb", config
    )
    slip_limited_end, slip_evidence = run.asset_stable_exit_frames(
        "sm_9a4fbc479ea2", config
    )

    assert tracking_evidence["exit_window_start"] == 118
    assert tracking_evidence["exit_window_end"] == 144
    assert tracking_limited_end == 144
    assert tracking_evidence["decision"] == "complete_stable_exit_window"
    assert tracking_evidence["exit_strategy"] == "complete_stable_window"

    assert slip_evidence["exit_window_start"] == 97
    assert slip_evidence["exit_window_end"] == 123
    assert slip_limited_end == 98
    assert slip_evidence["decision"] == "earliest_stable_exit"
    assert slip_evidence["exit_strategy"] == "earliest_stable_frame"
