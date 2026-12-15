#!/usr/bin/env python3
"""Verify the exact short-transition positive-control phases for sequence 5-078."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
AUDIT = (
    ROOT
    / "experiments/transition/results/sequence_5_078_motion_matching_phase_audit_20260822.json"
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line
    ]


def main() -> None:
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    positive = audit["positive_control"]
    result_path = ROOT / positive["result"]
    diagnostics_path = ROOT / positive["transition_diagnostics"]
    assert sha256(result_path) == positive["result_sha256"]
    assert sha256(diagnostics_path) == positive["transition_diagnostics_sha256"]
    result = next(
        row
        for row in rows(result_path)
        if row.get("method") == positive["method"]
        and row.get("task_id") == audit["task_id"]
    )
    assert result["sequence_success"] is True
    assert result["action_successes"] == positive["action_successes"]
    assert result["fall"] is False
    diagnostics = json.loads(diagnostics_path.read_text(encoding="utf-8"))
    by_pair = {
        (
            entry["entry_diagnostics"]["target_skill"],
            int(entry["entry_diagnostics"]["target_frame_idx"]),
        )
        for entry in diagnostics
        if entry.get("entry_diagnostics")
    }
    verified = []
    for contract in audit["contracts_to_probe"]:
        reference_path = ROOT / contract["positive_reference"]
        asset_path = (
            ROOT / "assets/actions/skills" / contract["asset_id"] / "qpos.npy"
        )
        assert sha256(reference_path) == contract["positive_reference_sha256"]
        assert sha256(asset_path) == audit["asset_qpos_sha256"][contract["asset_id"]]
        with np.load(reference_path) as arrays:
            reference = np.asarray(arrays["dof_pos"], dtype=np.float64)
        asset = np.asarray(np.load(asset_path), dtype=np.float64)[:, 7:]
        errors = np.mean(np.abs(asset - reference[0]), axis=1)
        nearest = int(np.argmin(errors))
        minimum = float(errors[nearest])
        assert nearest == int(contract["positive_entry_frame"])
        assert minimum <= 1e-12
        assert int(np.count_nonzero(np.isclose(errors, minimum, atol=1e-12))) == 1
        assert len(asset) == int(contract["asset_frames"])
        assert len(reference) == int(contract["positive_reference_frames"])
        assert (contract["to_action_id"], nearest) in by_pair
        verified.append(
            {
                "pair": f"{contract['from_action_id']}->{contract['to_action_id']}",
                "entry_frame": nearest,
                "nearest_frame_mae_rad": minimum,
            }
        )
    current = audit["current_failure"]
    current_path = ROOT / current["result"]
    assert sha256(current_path) == current["result_sha256"]
    current_result = json.loads(current_path.read_text(encoding="utf-8"))
    assert current_result["failed_reason"] == current["failed_reason"]
    assert int(current_result["entry_matching"]["selected_frame"]) == int(
        current["selected_entry_frame"]
    )
    focus = json.loads(
        (ROOT / audit["closed_loop_focus_manifest"]).read_text(encoding="utf-8")
    )
    assert audit["task_id"] in focus["task_ids"]
    print(json.dumps({"status": "passed", "verified": verified}, indent=2))


if __name__ == "__main__":
    main()
