#!/usr/bin/env python3
"""Recompute Table 3 seam metrics without rerunning frozen tracker trials.

The original Table 3 reducer took a maximum across every frame of a bridge.
That quantity measures bridge motion, not discontinuity at independently built
segment joins.  This migration reads the preserved segment references/traces
and writes a new JSONL; it never mutates the raw input records.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np


SEAM_FIELDS = (
    "delta_q_rad",
    "delta_qdot_rad_s",
    "root_position_jump_m",
    "root_velocity_jump_m_s",
)


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def reference_metrics(entries: list[dict[str, Any]]) -> dict[str, float]:
    refs: list[dict[str, np.ndarray | float]] = []
    for entry in entries:
        result_path = Path(entry["log_path"])
        reference_path = result_path.parent / "reference_frames.npz"
        with np.load(reference_path) as data:
            refs.append(
                {
                    "fps": float(data["fps"]),
                    "q": np.asarray(data["dof_pos"], dtype=np.float64),
                    "root": np.asarray(data["root_pos"], dtype=np.float64),
                }
            )
    fps = float(refs[0]["fps"])
    if any(not np.isclose(float(ref["fps"]), fps) for ref in refs):
        raise ValueError("transition reference FPS mismatch")
    q_steps: list[float] = []
    qdot_steps: list[float] = []
    root_steps: list[float] = []
    root_velocity_steps: list[float] = []
    for left, right in zip(refs, refs[1:]):
        left_q = np.asarray(left["q"])
        right_q = np.asarray(right["q"])
        left_root = np.asarray(left["root"])
        right_root = np.asarray(right["root"])
        q_steps.append(float(np.mean(np.abs(right_q[0] - left_q[-1]))))
        root_steps.append(float(np.linalg.norm(right_root[0] - left_root[-1])))
        if len(left_q) >= 2 and len(right_q) >= 2:
            qdot_steps.append(
                float(
                    np.mean(
                        np.abs(
                            (right_q[1] - right_q[0]) * fps
                            - (left_q[-1] - left_q[-2]) * fps
                        )
                    )
                )
            )
            root_velocity_steps.append(
                float(
                    np.linalg.norm(
                        (right_root[1] - right_root[0]) * fps
                        - (left_root[-1] - left_root[-2]) * fps
                    )
                )
            )
    return {
        "delta_q_rad": max(q_steps, default=0.0),
        "delta_qdot_rad_s": max(qdot_steps, default=0.0),
        "root_position_jump_m": max(root_steps, default=0.0),
        "root_velocity_jump_m_s": max(root_velocity_steps, default=0.0),
    }


def trace_state_seams(
    trace_path: Path,
    boundary_index: int,
    entries: list[dict[str, Any]],
    window_steps: int = 25,
) -> dict[str, float] | None:
    if not trace_path.exists():
        return None
    with np.load(trace_path) as data:
        prefix = f"b{boundary_index:03d}_"
        required = ("q", "root_pos", "root_vel", "contacts")
        if any(prefix + name not in data for name in required):
            return None
        q = np.asarray(data[prefix + "q"], dtype=np.float64)
        root = np.asarray(data[prefix + "root_pos"], dtype=np.float64)
        root_vel = np.asarray(data[prefix + "root_vel"], dtype=np.float64)
        contacts = np.asarray(data[prefix + "contacts"], dtype=bool)
        control_dt = float(data.get("control_dt", 0.02))
    lengths = [
        min(window_steps, int(entries[0]["num_frames"])),
        *[int(item["num_frames"]) for item in entries[1:-1]],
        min(window_steps, int(entries[-1]["num_frames"])),
    ]
    if sum(lengths) != len(contacts):
        return None
    offsets = np.cumsum(lengths)
    joins = [int(offset) for offset in offsets[:-1] if 1 < offset < len(q) - 1]
    if not joins:
        return None
    return {
        "delta_q_rad": max(
            float(np.mean(np.abs(q[offset] - q[offset - 1]))) for offset in joins
        ),
        "delta_qdot_rad_s": max(
            float(
                np.mean(
                    np.abs(
                        (q[offset + 1] - q[offset]) / control_dt
                        - (q[offset - 1] - q[offset - 2]) / control_dt
                    )
                )
            )
            for offset in joins
        ),
        "root_position_jump_m": max(
            float(np.linalg.norm(root[offset] - root[offset - 1])) for offset in joins
        ),
        "root_velocity_jump_m_s": max(
            float(np.linalg.norm(root_vel[offset] - root_vel[offset - 1]))
            for offset in joins
        ),
        "contact_state_change_rate": float(
            np.mean(
                [
                    np.mean(contacts[offset - 1] != contacts[offset])
                    for offset in joins
                ]
            )
        ),
    }


def index_trials(runtime_root: Path) -> dict[tuple[str, str], Path]:
    indexed: dict[tuple[str, str], Path] = {}
    for manifest_path in runtime_root.glob("*/trial_*/trial_manifest.json"):
        method = manifest_path.parents[1].name
        task_id = str(load_json(manifest_path)["task_id"])
        prefix = f"{method}_"
        if task_id.startswith(prefix):
            task_id = task_id[len(prefix) :]
        indexed[(method, task_id)] = manifest_path.parent
    return indexed


def migrate_record(
    record: dict[str, Any], trial_dir: Path, repo_root: Path
) -> dict[str, Any]:
    execution = load_json(trial_dir / "execution_log.json")
    skill_positions = [
        (index, item)
        for index, item in enumerate(execution)
        if item.get("segment_type") == "skill"
    ]
    trace_value = record.get("trace_path")
    trace_path = repo_root / trace_value if trace_value else Path("/__missing_trace__")
    for boundary in record.get("boundaries", []):
        boundary_index = int(boundary["boundary_index"])
        if not boundary.get("attempted") or boundary_index + 1 >= len(skill_positions):
            continue
        left_index, source = skill_positions[boundary_index]
        right_index, target = skill_positions[boundary_index + 1]
        entries = [source, *execution[left_index + 1 : right_index], target]
        boundary["reference_seam_diagnostics"] = reference_metrics(entries)
        actual = trace_state_seams(trace_path, boundary_index, entries)
        if actual is not None:
            boundary.update(actual)
    record["metric_protocol"] = "table3_actual_seam_v3"
    record["metric_migration"] = {
        "source": "preserved_actual_mujoco_segment_seams",
        "input_record_unchanged": True,
        "fields": [*SEAM_FIELDS, "contact_state_change_rate"],
    }
    return record


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--runtime-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    index = index_trials(args.runtime_root)
    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    migrated: list[dict[str, Any]] = []
    missing: list[str] = []
    for record in records:
        key = (str(record["method"]), str(record["task_id"]))
        trial_dir = index.get(key)
        if trial_dir is None:
            missing.append("|".join(key))
            continue
        migrated.append(migrate_record(record, trial_dir, repo_root))
    if missing:
        raise FileNotFoundError(
            f"missing {len(missing)} preserved runtime trials; first={missing[:5]}"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for record in migrated:
            stream.write(
                json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                + "\n"
            )
    print(json.dumps({"records": len(migrated), "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
