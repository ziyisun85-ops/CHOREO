#!/usr/bin/env python3
"""Verify historical target-entry phases against frozen asset joint poses."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "audit",
        type=Path,
        nargs="?",
        default=ROOT
        / "experiments/transition/results/final_93p8_historical_entry_phase_audit_20260822.json",
    )
    args = parser.parse_args()
    audit_path = args.audit.resolve()
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    historical_rows = [
        json.loads(line)
        for line in (ROOT / audit["historical_reference"])
        .read_text(encoding="utf-8")
        .splitlines()
        if line
    ]
    focus = json.loads(
        (ROOT / audit["closed_loop_focus_manifest"]).read_text(encoding="utf-8")
    )
    focus_ids = {str(task_id) for task_id in focus["task_ids"]}
    verified = []
    for contract in audit["contracts_to_probe"]:
        reference_path = ROOT / contract["historical_reference"]
        asset_path = (
            ROOT
            / "assets/actions/skills"
            / contract["asset_id"]
            / "qpos.npy"
        )
        candidate_result_path = ROOT / contract["candidate_result"]
        assert sha256(reference_path) == contract["historical_reference_sha256"]
        assert sha256(asset_path) == audit["asset_qpos_sha256"][contract["asset_id"]]
        with np.load(reference_path) as arrays:
            reference = np.asarray(arrays["dof_pos"], dtype=np.float64)
        asset = np.asarray(np.load(asset_path), dtype=np.float64)[:, 7:]
        assert reference.shape[1] == asset.shape[1]
        errors = np.mean(np.abs(asset - reference[0]), axis=1)
        nearest = int(np.argmin(errors))
        minimum = float(errors[nearest])
        assert nearest == int(contract["historical_entry_frame"])
        assert minimum <= 1e-12
        assert int(np.count_nonzero(np.isclose(errors, minimum, atol=1e-12))) == 1
        assert len(reference) == int(contract["historical_reference_frames"])
        assert len(asset) == int(contract["asset_frames"])
        candidate_result = json.loads(candidate_result_path.read_text(encoding="utf-8"))
        entry = dict(candidate_result.get("entry_matching") or {})
        assert int(entry["selected_frame"]) == int(contract["current_entry_frame"])
        assert str(candidate_result["asset_id"]) == str(contract["asset_id"])
        pair = (str(contract["from_action_id"]), str(contract["to_action_id"]))
        occurrences = [
            str(row["task_id"])
            for row in historical_rows
            if any(
                tuple((row.get("action_ids") or [])[index : index + 2]) == pair
                for index in range(max(0, len(row.get("action_ids") or []) - 1))
            )
        ]
        assert occurrences == [str(contract["task_id"])]
        assert len(occurrences) == int(contract["full130_pair_occurrences"])
        assert str(contract["task_id"]) in focus_ids
        verified.append(
            {
                "task_id": contract["task_id"],
                "pair": f"{contract['from_action_id']}->{contract['to_action_id']}",
                "asset_id": contract["asset_id"],
                "historical_entry_frame": nearest,
                "current_entry_frame": int(entry["selected_frame"]),
                "nearest_frame_mae_rad": minimum,
            }
        )
    exit_contract = audit["exit_contract_to_probe"]
    historical_result_path = ROOT / exit_contract["historical_result"]
    historical_manifest_path = ROOT / exit_contract["historical_run_manifest"]
    candidate_result_path = ROOT / exit_contract["candidate_result"]
    assert sha256(historical_result_path) == exit_contract["historical_result_sha256"]
    assert sha256(historical_manifest_path) == exit_contract["historical_run_manifest_sha256"]
    assert sha256(candidate_result_path) == exit_contract["candidate_result_sha256"]
    historical_result = json.loads(historical_result_path.read_text(encoding="utf-8"))
    historical_manifest = json.loads(historical_manifest_path.read_text(encoding="utf-8"))
    candidate_result = json.loads(candidate_result_path.read_text(encoding="utf-8"))
    assert historical_result.get("future_preview_control") is None
    assert exit_contract["historical_profile"] in historical_manifest["command"]
    preview = dict(candidate_result["future_preview_control"])
    assert preview["enabled"] is True
    assert preview.get("speed_bands_m_s") is None
    assert np.isclose(
        float(preview["source_root_speed_m_s"]),
        float(exit_contract["current_source_root_speed_m_s"]),
    )
    assert float(preview["source_root_speed_m_s"]) > float(
        exit_contract["historical_global_root_speed_band_m_s"][1]
    )
    print(json.dumps({"status": "passed", "verified": verified}, indent=2))


if __name__ == "__main__":
    main()
