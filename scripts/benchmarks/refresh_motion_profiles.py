"""Recompute persisted motion profiles from admitted asset trajectories."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source_adapter.skill import load_skill, save_skill  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset-id", action="append", required=True)
    args = parser.parse_args()
    library = ROOT / "assets/actions/skills"
    rows = []
    for asset_id in args.asset_id:
        motion = load_skill(str(library), asset_id)
        before = dict(motion.motion_profile or {})
        saved = save_skill(motion, str(library))
        refreshed = load_skill(str(library), asset_id)
        after = dict(refreshed.motion_profile or {})
        rows.append(
            {
                "asset_id": asset_id,
                "path": str(saved),
                "frame_count_before": before.get("frame_count"),
                "frame_count_after": after.get("frame_count"),
                "duration_s_before": before.get("duration_s"),
                "duration_s_after": after.get("duration_s"),
                "profile_matches_trajectory": (
                    int(after.get("frame_count") or -1) == refreshed.num_frames
                ),
            }
        )
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
