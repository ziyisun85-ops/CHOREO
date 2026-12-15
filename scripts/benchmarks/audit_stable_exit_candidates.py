#!/usr/bin/env python3
"""Run and persist real GMT/MuJoCo audits for stable-exit candidates."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source_adapter.generation.tracker_audit import gmt_tracker_audit  # noqa: E402


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-id", action="append", required=True)
    parser.add_argument(
        "--library-root",
        type=Path,
        default=ROOT / "assets/actions/candidates/generated/pending",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "experiments/transition/results/stable_exit_candidate_audits.json",
    )
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--record-video", action="store_true")
    parser.add_argument(
        "--video-output-dir",
        type=Path,
        default=ROOT / "experiments/transition/videos/stable_exit_candidates",
    )
    args = parser.parse_args()
    library_root = args.library_root if args.library_root.is_absolute() else ROOT / args.library_root
    output = args.output if args.output.is_absolute() else ROOT / args.output
    video_output_dir = (
        args.video_output_dir
        if args.video_output_dir.is_absolute()
        else ROOT / args.video_output_dir
    )

    rows = []
    for asset_id in args.asset_id:
        audit = gmt_tracker_audit(
            str(library_root),
            asset_id,
            repo_root=ROOT,
            python_executable=sys.executable,
            timeout=args.timeout,
            record_video=args.record_video,
            video_output_dir=str(video_output_dir / asset_id),
        )
        write_json(library_root / asset_id / "tracker_audit.json", audit)
        row = {
            "asset_id": asset_id,
            "passed": bool(audit.get("passed")),
            "admitted": bool(audit.get("admitted")),
            "fell": bool(audit.get("fell")),
            "tracking_error_mean": audit.get("tracking_error_mean"),
            "foot_sliding_mps": audit.get("foot_sliding_mps"),
            "reason": audit.get("reason"),
            "admission_reason": audit.get("admission_reason"),
            "video": audit.get("video"),
            "video_error": audit.get("video_error"),
        }
        rows.append(row)
        write_json(output, {"schema_version": "stable_exit_candidate_audits_v1", "audits": rows})
        print(json.dumps(row, sort_keys=True), flush=True)
    return 0 if all(row["admitted"] and not row["fell"] for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
