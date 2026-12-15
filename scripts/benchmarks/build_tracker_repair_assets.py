"""Build deterministic pending tracker-repair variants of admitted assets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from source_adapter.skill import load_skill, save_skill  # noqa: E402
from source_adapter.trajectory_repair import REPAIR_PROFILES, repair_for_tracker  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-asset", action="append", required=True)
    parser.add_argument("--profile-index", action="append", type=int, required=True)
    parser.add_argument(
        "--output-root",
        default="assets/actions/candidates/generated/pending",
    )
    args = parser.parse_args()
    output_root = ROOT / args.output_root
    rows = []
    for source_asset in args.source_asset:
        source = load_skill(str(ROOT / "assets/actions/skills"), source_asset)
        for profile_index in args.profile_index:
            profile = dict(REPAIR_PROFILES[profile_index])
            repaired = repair_for_tracker(source, profile)
            saved = save_skill(repaired, str(output_root))
            rows.append(
                {
                    "action_id": repaired.action_id,
                    "source_asset_id": source_asset,
                    "profile_index": profile_index,
                    "profile": profile,
                    "candidate_asset_id": saved.name,
                    "candidate_path": str(saved),
                    "source_frames": source.num_frames,
                    "candidate_frames": repaired.num_frames,
                }
            )
    print(json.dumps(rows, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
