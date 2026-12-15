"""Build pending C2 stable-exit repairs for admitted high-speed skills."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source_adapter.skill import load_skill, save_skill  # noqa: E402
from source_adapter.trajectory_repair import append_stable_exit  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-asset", action="append", required=True)
    parser.add_argument("--stable-asset", default="sm_5108426ae30e")
    parser.add_argument(
        "--output-root",
        default="assets/actions/candidates/generated/pending",
    )
    parser.add_argument("--duration-s", type=float, default=3.0)
    parser.add_argument("--hold-s", type=float, default=0.75)
    parser.add_argument("--coast-fraction", type=float, default=0.35)
    parser.add_argument("--source-end-frame", type=int)
    args = parser.parse_args()

    library = ROOT / "assets/actions/skills"
    stable = load_skill(str(library), args.stable_asset)
    output_root = ROOT / args.output_root
    rows = []
    for source_asset in args.source_asset:
        source = load_skill(str(library), source_asset)
        repaired = append_stable_exit(
            source,
            stable,
            source_end_frame=args.source_end_frame,
            duration_s=args.duration_s,
            hold_s=args.hold_s,
            coast_fraction=args.coast_fraction,
        )
        saved = save_skill(repaired, str(output_root))
        rows.append(
            {
                "action_id": repaired.action_id,
                "source_asset_id": source_asset,
                "candidate_asset_id": saved.name,
                "candidate_path": str(saved),
                "source_frames": source.num_frames,
                "retained_source_frames": args.source_end_frame or source.num_frames,
                "candidate_frames": repaired.num_frames,
            }
        )
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
