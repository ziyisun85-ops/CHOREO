#!/usr/bin/env python3
"""Verify immutable evidence for the new final-93.8 pressure regressions."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "experiments/transition/results/final_93p8_new_regression_candidates_20260822.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def checked_path(item: dict[str, Any], key: str) -> Path:
    path = ROOT / item[key]
    assert sha256(path) == item[f"{key}_sha256"]
    return path


def task_row(path: Path, task_id: str) -> dict[str, Any]:
    return next(
        row
        for row in rows(path)
        if row.get("method") == "choreo" and row.get("task_id") == task_id
    )


def main() -> None:
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))

    throw = audit["sequence_8_027_v0"]
    failure = throw["failure"]
    failure_result = json.loads(checked_path(failure, "result").read_text(encoding="utf-8"))
    assert failure_result["asset_id"] == failure["asset_id"]
    assert failure_result["success"] is False
    assert failure_result["failed_reason"] == failure["failed_reason"]
    assert int(failure_result["num_frames"]) == int(failure["executed_control_steps_before_fall"])

    positive = throw["positive_control"]
    positive_row = task_row(checked_path(positive, "raw_trials"), "sequence_8_027_v0")
    assert positive_row["sequence_success"] is True
    assert positive_row["action_successes"] == positive["action_successes"]
    assert positive["asset_id"] in positive_row["asset_ids"]
    positive_result = json.loads(checked_path(positive, "result").read_text(encoding="utf-8"))
    assert positive_result["asset_id"] == positive["asset_id"]
    assert positive_result["success"] is True
    assert int(positive_result["num_frames"]) == int(positive["control_steps"])
    original_metadata = yaml.safe_load(checked_path(throw["metadata"], "original_asset").read_text(encoding="utf-8"))
    repaired_metadata = yaml.safe_load(checked_path(throw["metadata"], "repaired_asset").read_text(encoding="utf-8"))
    assert int(original_metadata["identity"]["num_frames"]) == 519
    assert float(original_metadata["identity"]["fps"]) == positive["source_fps"]
    assert "trajectory_repair" not in original_metadata["source"]["metadata"]
    repair = repaired_metadata["source"]["metadata"]["trajectory_repair"]
    assert float(repair["time_scale"]) == 2.0
    assert repair["source_asset_id"] == positive["asset_id"]

    kick = audit["sequence_8_032_v0"]
    kick_failure = kick["failure"]
    kick_failure_result = json.loads(checked_path(kick_failure, "result").read_text(encoding="utf-8"))
    assert kick_failure_result["success"] is False
    assert int(kick_failure_result["entry_matching"]["selected_frame"]) == int(kick_failure["selected_entry_frame"])
    kick_positive = kick["positive_control"]
    kick_row = task_row(checked_path(kick_positive, "raw_trials"), "sequence_8_032_v0")
    assert kick_row["sequence_success"] is True
    assert kick_row["action_successes"] == kick_positive["action_successes"]
    kick_result = json.loads(checked_path(kick_positive, "result").read_text(encoding="utf-8"))
    assert kick_result["success"] is True
    assert int(kick_result["start_frame"]) == int(kick_positive["entry_frame"])
    assert int(kick_result["num_frames"]) == int(kick_positive["control_steps"])
    reference_path = checked_path(kick_positive, "reference")
    asset_path = checked_path(kick_positive, "asset_qpos")
    with np.load(reference_path) as arrays:
        first_reference = np.asarray(arrays["dof_pos"], dtype=np.float64)[0]
    asset = np.asarray(np.load(asset_path), dtype=np.float64)[:, 7:]
    errors = np.mean(np.abs(asset - first_reference), axis=1)
    nearest = int(np.argmin(errors))
    assert nearest == int(kick_positive["entry_frame"])
    assert float(errors[nearest]) <= 1e-12

    exit_regression = audit["sequence_8_048_v0"]
    exit_failure = exit_regression["failure"]
    failed_g14 = json.loads(checked_path(exit_failure, "g14_result").read_text(encoding="utf-8"))
    failed_transition = json.loads(
        checked_path(exit_failure, "transition_result").read_text(encoding="utf-8")
    )
    assert failed_g14["success"] is True
    assert int(failed_g14["start_frame"]) == int(exit_failure["selected_entry_frame"])
    assert failed_transition["success"] is False
    assert failed_transition["failed_reason"] == exit_failure["failed_reason"]
    assert failed_transition["from_skill"] == "g14-_roundhouse_body_left_stageii"
    assert failed_transition["to_skill"] == "shy_body_sway"

    exit_positive = exit_regression["positive_control"]
    exit_row = task_row(checked_path(exit_positive, "raw_trials"), "sequence_8_048_v0")
    assert exit_row["sequence_success"] is True
    assert exit_row["action_successes"] == exit_positive["action_successes"]
    successful_g14 = json.loads(
        checked_path(exit_positive, "g14_result").read_text(encoding="utf-8")
    )
    successful_transition = json.loads(
        checked_path(exit_positive, "transition_result").read_text(encoding="utf-8")
    )
    assert successful_g14["success"] is True
    assert int(successful_g14["start_frame"]) == int(exit_positive["entry_frame"])
    assert successful_transition["success"] is True
    with np.load(checked_path(exit_positive, "g14_reference")) as arrays:
        first_exit_reference = np.asarray(arrays["dof_pos"], dtype=np.float64)[0]
    exit_asset = np.asarray(
        np.load(checked_path(exit_positive, "asset_qpos")), dtype=np.float64
    )[:, 7:]
    exit_errors = np.mean(np.abs(exit_asset - first_exit_reference), axis=1)
    exit_nearest = int(np.argmin(exit_errors))
    assert exit_nearest == int(exit_positive["entry_frame"])
    assert float(exit_errors[exit_nearest]) <= 1e-12

    run_regression = audit["sequence_8_066_v0"]
    run_failure = run_regression["failure"]
    failed_c10 = json.loads(checked_path(run_failure, "c10_result").read_text(encoding="utf-8"))
    failed_bridge = json.loads(
        checked_path(run_failure, "bridge_result").read_text(encoding="utf-8")
    )
    assert failed_c10["success"] is True
    assert int(failed_c10["start_frame"]) == int(run_failure["selected_c10_entry_frame"])
    assert failed_bridge["success"] is False
    assert failed_bridge["failed_reason"] == run_failure["failed_reason"]
    assert failed_bridge["from_skill"] == "c10_-_run_backwards_stop_run_forward_stageii"
    assert failed_bridge["to_skill"] == "raise_and_spread_both_arms"

    run_positive = run_regression["positive_control"]
    run_row = task_row(checked_path(run_positive, "raw_trials"), "sequence_8_066_v0")
    assert run_row["sequence_success"] is True
    assert run_row["action_successes"] == run_positive["action_successes"]
    checked_path(run_positive, "run_manifest")
    successful_c10 = json.loads(
        checked_path(run_positive, "c10_result").read_text(encoding="utf-8")
    )
    assert successful_c10["success"] is True
    assert int(successful_c10["start_frame"]) == int(run_positive["entry_frame"])
    with np.load(checked_path(run_positive, "c10_reference")) as arrays:
        first_run_reference = np.asarray(arrays["dof_pos"], dtype=np.float64)[0]
    run_asset = np.asarray(
        np.load(checked_path(run_positive, "asset_qpos")), dtype=np.float64
    )[:, 7:]
    run_errors = np.mean(np.abs(run_asset - first_run_reference), axis=1)
    run_nearest = int(np.argmin(run_errors))
    assert run_nearest == int(run_positive["entry_frame"])
    assert float(run_errors[run_nearest]) <= 1e-12

    for manifest in audit["closed_loop_manifests"]:
        tasks = json.loads((ROOT / manifest).read_text(encoding="utf-8"))["task_ids"]
        assert any(
            task in tasks
            for task in (
                "sequence_8_027_v0",
                "sequence_8_032_v0",
                "sequence_8_048_v0",
                "sequence_8_066_v0",
            )
        )

    print(
        json.dumps(
            {
                "status": "passed",
                "throwcatch_asset": positive["asset_id"],
                "stand_up_to_g14_entry_frame": nearest,
                "crouch_down_to_g14_entry_frame": exit_nearest,
                "c26_to_c10_entry_frame": run_nearest,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
