"""Read-only project Tracker inventory, separate from SDK2 policy admission."""
from __future__ import annotations

import json

import yaml

from deploy.config import DEFAULT_CONFIG, ROOT, load_config
from deploy.contracts import CONTROL_HZ, LIVE_ADAPTER_IDS, PROJECT_TRACKER_IDS


def project_catalog():
    snapshot = ROOT / "provenance/tracker_catalog.json"
    if snapshot.is_file():
        rows = json.loads(snapshot.read_text(encoding="utf-8"))
        if set(rows) != set(PROJECT_TRACKER_IDS):
            raise ValueError("exported Tracker catalog differs from project registry")
        return rows
    route_path = ROOT / "experiments/transition/config/tracker_aware_vchg_v1.yaml"
    with route_path.open(encoding="utf-8") as stream:
        router = yaml.safe_load(stream)["tracker"]
    rows = {}
    for tracker_id in PROJECT_TRACKER_IDS:
        with (ROOT / "configs/trackers" / f"{tracker_id}.yaml").open(encoding="utf-8") as stream:
            profile = yaml.safe_load(stream)
        if profile["name"] != tracker_id:
            raise ValueError(f"project Tracker profile identity mismatch: {tracker_id}")
        rows[tracker_id] = {
            "project_status": profile["status"],
            "control_hz": profile["control_frequency_hz"],
            "observation_dimension": profile["observation_dimension"],
            "action_dimension": profile["policy_output_dimension"],
            "simulation_candidate": tracker_id in router["candidate_tracker_ids"],
            "simulation_integration_enabled": tracker_id in router["enabled_tracker_ids"],
        }
    return rows


def tracker_status(config_path=DEFAULT_CONFIG):
    config = load_config(config_path)
    rows = []
    for tracker_id, info in project_catalog().items():
        native = tracker_id in LIVE_ADAPTER_IDS
        configured = tracker_id in config["trackers"]
        frequency = info["control_hz"] == CONTROL_HZ
        blockers = []
        if not native:
            blockers.append("native measured-state SDK2 policy adapter absent")
        if not frequency:
            blockers.append(
                f"policy requires {info['control_hz']} Hz; live loop is {CONTROL_HZ} Hz"
            )
        if not configured:
            blockers.append("not selected in this deployment config")
        rows.append(
            {
                "tracker_id": tracker_id,
                **info,
                "live_adapter_available": native,
                "configured_for_deployment": configured,
                "software_executable_with_config": native and frequency and configured,
                "physical_qualification": "not established by static inspection",
                "live_blockers": blockers,
            }
        )
    return {
        "kind": "tracker_status",
        "benchmark_result": False,
        "project_tracker_count": len(rows),
        "live_adapter_count": sum(r["live_adapter_available"] for r in rows),
        "trackers": rows,
        "note": "Simulation routing admission does not grant real-robot admission.",
    }
