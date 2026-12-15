"""Run the fixed AMASS benchmark exclusively through SourceAdapterAgent."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.agent import SourceAdapterAgent


def _effective_gate_stage(stages: list[dict]) -> dict:
    checked = [stage for stage in stages if stage.get("checks")]
    return next(
        (stage for stage in reversed(checked) if stage.get("approved")),
        checked[-1] if checked else {},
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--manifest",
        default="configs/benchmarks/amass_g1_100.yaml",
    )
    parser.add_argument(
        "--output",
        default="outputs/amass_g1_100/benchmark.json",
    )
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()

    manifest = yaml.safe_load((REPO_ROOT / args.manifest).read_text(encoding="utf-8"))
    rows = [
        (category, REPO_ROOT / source)
        for category, sources in manifest["categories"].items()
        for source in sources
    ]
    if len(rows) != 100:
        raise ValueError(f"benchmark manifest must contain 100 motions, got {len(rows)}")
    if args.limit is not None:
        rows = rows[: max(0, args.limit)]

    output = REPO_ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    agent = SourceAdapterAgent(repo_root=REPO_ROOT)
    results = []
    started = time.time()
    for index, (category, source) in enumerate(rows, 1):
        result = agent.adapt(
            "auto",
            path=source,
            execute=True,
            force=True,
            preserve_source=True,
        )
        gate = _effective_gate_stage(result.stages)
        checks = dict(gate.get("checks") or {})
        results.append(
            {
                "index": index,
                "category": category,
                "source": str(source.relative_to(REPO_ROOT)),
                "status": result.status,
                "asset_id": result.library_entry,
                "valid_skill": checks.get("schema") == "pass"
                and checks.get("joint_limits") == "pass"
                and checks.get("semantic_root_height") == "pass",
                "real_full_playback": checks.get("single_skill_rollout") == "pass",
                "registered": result.status == "registered",
                "checks": checks,
                "failure_reason": result.failure_reason,
            }
        )
        payload = {
            "manifest": args.manifest,
            "started_at_epoch": started,
            "elapsed_sec": round(time.time() - started, 3),
            "completed": len(results),
            "results": results,
        }
        output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(json.dumps(results[-1]), flush=True)

    print(
        json.dumps(
            {
                "completed": len(results),
                "status": dict(Counter(row["status"] for row in results)),
                "valid_skills": sum(row["valid_skill"] for row in results),
                "real_full_playback": sum(
                    row["real_full_playback"] for row in results
                ),
                "registered": sum(row["registered"] for row in results),
                "elapsed_sec": round(time.time() - started, 3),
            }
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
