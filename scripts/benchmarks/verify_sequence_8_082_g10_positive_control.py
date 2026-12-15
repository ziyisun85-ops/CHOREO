#!/usr/bin/env python3
"""Verify the isolated g10 phase positive control for sequence 8-082."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "experiments/transition/results/sequence_8_082_g10_positive_control_audit_20260822.json"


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


def main() -> None:
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    positive = audit["positive_control"]
    result_rows = rows(checked_path(positive, "result"))
    trial = next(
        row
        for row in result_rows
        if row.get("method") == positive["method"] and row.get("task_id") == audit["task_id"]
    )
    assert trial["sequence_success"] is True
    assert trial["action_successes"] == positive["action_successes"]
    assert trial["fall"] is False

    contract = audit["contract_to_probe"]
    positive_g10 = json.loads(checked_path(contract, "positive_result").read_text(encoding="utf-8"))
    assert positive_g10["success"] is True
    assert positive_g10["asset_id"] == contract["asset_id"]
    assert int(positive_g10["start_frame"]) == int(contract["positive_entry_frame"])
    with np.load(checked_path(contract, "positive_reference")) as arrays:
        first_reference = np.asarray(arrays["dof_pos"], dtype=np.float64)[0]
    asset = np.asarray(np.load(checked_path(contract, "asset_qpos")), dtype=np.float64)[:, 7:]
    errors = np.mean(np.abs(asset - first_reference), axis=1)
    nearest = int(np.argmin(errors))
    assert nearest == int(contract["positive_entry_frame"])
    assert float(errors[nearest]) <= 1e-12
    assert int(np.count_nonzero(np.isclose(errors, errors[nearest], atol=1e-12))) == 1

    current = audit["current_failure"]
    current_g10 = json.loads(checked_path(current, "result").read_text(encoding="utf-8"))
    assert current_g10["success"] is current["g10_success"]
    assert int(current_g10["start_frame"]) == int(contract["current_entry_frame"])

    downstream = audit["controlled_downstream"]
    positive_crouch = json.loads(
        checked_path(downstream, "positive_result").read_text(encoding="utf-8")
    )
    current_crouch = json.loads(
        checked_path(downstream, "current_result").read_text(encoding="utf-8")
    )
    assert positive_crouch["success"] is True
    assert current_crouch["success"] is False
    assert int(positive_crouch["start_frame"]) == int(downstream["positive_selected_entry_frame"])
    assert int(current_crouch["start_frame"]) == int(downstream["current_selected_entry_frame"])

    for key in ("closed_loop_manifest", "joint_focus_manifest"):
        manifest = json.loads((ROOT / audit[key]).read_text(encoding="utf-8"))
        assert audit["task_id"] in manifest["task_ids"]
    print(json.dumps({"status": "passed", "g10_entry_frame": nearest, "controlled_crouch_entry_frame": 2}, indent=2))


if __name__ == "__main__":
    main()
