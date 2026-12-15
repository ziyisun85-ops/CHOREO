#!/usr/bin/env python3
"""Find trajectory assets that rise from a low root pose to an upright pose."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT / "assets/actions")
    parser.add_argument("--start-height-max", type=float, default=0.67)
    parser.add_argument("--end-height-min", type=float, default=0.72)
    parser.add_argument("--minimum-rise", type=float, default=0.08)
    parser.add_argument("--edge-frames", type=int, default=8)
    parser.add_argument("--limit", type=int, default=200)
    parser.add_argument(
        "--source",
        type=Path,
        action="append",
        default=[],
        help="Optional source qpos.npy; report reference entry gaps from its final frames.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    scan_root = args.root if args.root.is_absolute() else ROOT / args.root
    source_states: list[dict[str, object]] = []
    for source_arg in args.source:
        source_path = source_arg if source_arg.is_absolute() else ROOT / source_arg
        source_qpos = np.load(source_path)
        source_edge = min(args.edge_frames, len(source_qpos))
        source_states.append({
            "path": str(source_path.relative_to(ROOT)),
            "height": float(np.mean(source_qpos[-source_edge:, 2])),
            "quat": np.mean(source_qpos[-source_edge:, 3:7], axis=0),
            "dof": np.mean(source_qpos[-source_edge:, 7:], axis=0),
        })

    hits: list[dict[str, object]] = []
    scanned = 0
    unreadable: list[str] = []
    for path in scan_root.glob("**/qpos.npy"):
        scanned += 1
        try:
            qpos = np.load(path, mmap_mode="r")
            if qpos.ndim != 2 or qpos.shape[0] < 20 or qpos.shape[1] < 7:
                continue
            edge = min(args.edge_frames, len(qpos))
            heights = np.asarray(qpos[:, 2], dtype=float)
            start_height = float(np.mean(heights[:edge]))
            end_height = float(np.mean(heights[-edge:]))
            rise = end_height - start_height
            if (
                start_height >= args.start_height_max
                or end_height <= args.end_height_min
                or rise <= args.minimum_rise
            ):
                continue
            xy = np.asarray(qpos[:, :2], dtype=float)
            hit: dict[str, object] = {
                "path": str(path.relative_to(ROOT)),
                "frames": len(qpos),
                "start_height_m": start_height,
                "end_height_m": end_height,
                "rise_m": rise,
                "planar_displacement_m": float(np.linalg.norm(xy[-1] - xy[0])),
                "minimum_height_m": float(np.min(heights)),
                "maximum_height_m": float(np.max(heights)),
            }
            if source_states:
                entry_quat = np.mean(qpos[:edge, 3:7], axis=0)
                entry_quat /= max(float(np.linalg.norm(entry_quat)), 1e-9)
                entry_dof = np.mean(qpos[:edge, 7:], axis=0)
                comparisons = []
                for source in source_states:
                    source_quat = np.asarray(source["quat"], dtype=float)
                    source_quat /= max(float(np.linalg.norm(source_quat)), 1e-9)
                    dof_gap = float(np.mean(np.abs(entry_dof - np.asarray(source["dof"]))))
                    height_gap = abs(start_height - float(source["height"]))
                    quat_gap = float(2.0 * np.arccos(np.clip(abs(np.dot(entry_quat, source_quat)), 0, 1)))
                    comparisons.append({
                        "source": source["path"],
                        "dof_gap_mean_rad": dof_gap,
                        "root_height_gap_m": height_gap,
                        "root_orientation_gap_rad": quat_gap,
                        "entry_score": dof_gap + 0.5 * height_gap + 0.25 * quat_gap,
                    })
                hit["source_entry_gaps"] = comparisons
                hit["best_source_entry_score"] = min(
                    float(item["entry_score"]) for item in comparisons
                )
            audit_path = path.parent / "tracker_audit.json"
            if audit_path.is_file():
                audit = json.loads(audit_path.read_text(encoding="utf-8"))
                gmt = audit.get("gmt_g1") or {}
                metrics = gmt.get("runtime_metrics") or {}
                hit["tracker_status"] = gmt.get("status")
                hit["tracker_fell"] = metrics.get("fell")
                hit["tracking_error_mean"] = metrics.get("tracking_error_mean")
            hits.append(hit)
        except Exception as exc:  # preserve the inventory even if one asset is corrupt
            unreadable.append(f"{path}: {exc}")

    if source_states:
        hits.sort(key=lambda item: (float(item["best_source_entry_score"]), float(item["planar_displacement_m"])))
    else:
        hits.sort(key=lambda item: (-float(item["rise_m"]), float(item["planar_displacement_m"])))
    report = {
        "scan_root": str(scan_root),
        "scanned_qpos_assets": scanned,
        "matching_assets": len(hits),
        "thresholds": {
            "start_height_max_m": args.start_height_max,
            "end_height_min_m": args.end_height_min,
            "minimum_rise_m": args.minimum_rise,
            "edge_frames": args.edge_frames,
        },
        "source_end_states": [
            {"path": source["path"], "height_m": source["height"]}
            for source in source_states
        ],
        "hits": hits[: args.limit],
        "unreadable": unreadable,
    }
    rendered = json.dumps(report, indent=2) + "\n"
    if args.output:
        output = args.output if args.output.is_absolute() else ROOT / args.output
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
