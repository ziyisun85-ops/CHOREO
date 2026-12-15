"""Add checked G1-29 representations without rewriting legacy assets/evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from source_adapter.g1_representation import sha256, write_g1_29_representation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library-root", type=Path, default=ROOT / "assets/actions/skills")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    entries = sorted(p.parent for p in args.library_root.glob("*/metadata.yaml"))
    if not entries:
        parser.error("no Skill assets found")
    completed = failed = 0
    with (args.output_dir / "raw_records.jsonl").open("a") as stream:
        for entry in entries:
            original = {p.name: sha256(p) for p in entry.iterdir() if p.is_file()}
            record = {"asset_id": entry.name, "kind": "dimension_completion", "source_files_sha256": original}
            try:
                manifest = write_g1_29_representation(entry)
                if original != {p.name: sha256(p) for p in entry.iterdir() if p.is_file()}:
                    raise ValueError("original asset files changed during completion")
                record.update(status="passed", representation=manifest)
                completed += 1
            except Exception as exc:
                record.update(status="failed", error=str(exc))
                failed += 1
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
    report = {"kind": "software_dimension_completion", "assets": len(entries), "completed": completed,
              "failed": failed, "simulation_steps": 0, "robot_commands": 0,
              "wrist_motion_recovered": False, "historical_asset_files_preserved": failed == 0}
    (args.output_dir / "summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report))
    return bool(failed)


if __name__ == "__main__":
    raise SystemExit(main())
