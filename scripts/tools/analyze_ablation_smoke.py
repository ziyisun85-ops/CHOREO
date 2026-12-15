#!/usr/bin/env python
"""Summarise the 20-trial Part B smoke suite and compare B1 variants with the
frozen Full CHOREO episodes on the same task/seed keys.

Data:   outputs/transition_ablation_20261110_v1/episodes/<variant>/*/episode.json
        outputs/outline_prepared_20261102_v4/episodes/adaptive/*/episode.json
Output: outputs/transition_ablation_20261110_v1/smoke_report.json
"""
import argparse
import glob
import json
from pathlib import Path
import statistics
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_transition_ablation as ablation

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUN = ROOT / "outputs/transition_ablation_20261110_v1"
DEFAULT_FROZEN = ROOT / "outputs/outline_prepared_20261102_v4"


def read_variant(run_root, name):
    rows = [json.loads(Path(p).read_text())
            for p in glob.glob(str(run_root / "episodes" / name / "*/episode.json"))]
    return [row for row in rows if row.get("phase") == "smoke_transition"]


def frozen_outcomes(frozen_root):
    out = {}
    for path in glob.glob(str(frozen_root / "episodes/adaptive/*/episode.json")):
        row = json.loads(Path(path).read_text())
        out[(row["sequence_id"], row["seed"])] = bool(row["success"])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--frozen", type=Path, default=DEFAULT_FROZEN)
    parser.add_argument("--out", type=Path, default=DEFAULT_RUN / "smoke_report.json")
    args = parser.parse_args()

    frozen = frozen_outcomes(args.frozen)
    report = {"variants": {}, "reference": "frozen Full CHOREO on the same keys"}
    for name in sorted(ablation.VARIANTS):
        rows = read_variant(args.run_root, name)
        if not rows:
            continue
        durations = [r["duration"] for r in rows
                     if r.get("duration") and r.get("status") != "blocked"]
        entry = {
            "trials": len(rows),
            "successes": sum(r.get("success") is True for r in rows),
            "falls": sum(r.get("fall") is True for r in rows),
            "status": {
                status: sum(r.get("status") == status for r in rows)
                for status in sorted({r.get("status") for r in rows})
            },
            "mean_duration_s": statistics.mean(durations) if durations else None,
            "perturbation_events": sum(
                1
                for r in rows
                for s in (r.get("segments") or [])
                if (s.get("diagnostics") or {}).get("perturbation_event")
            ),
        }
        if name.startswith("B1"):
            keys = {(job["task_id"], job["seed"])
                    for job in ablation.job_list(args.run_root, name, True)}
            current = {(r["sequence_id"], r["seed"]): bool(r["success"]) for r in rows}
            shared = [key for key in keys if key in current and key in frozen]
            entry["frozen_same_keys"] = {
                "trials": len(shared),
                "successes": sum(frozen[key] for key in shared),
                "variant_successes": sum(current[key] for key in shared),
                "gains": sum(current[key] and not frozen[key] for key in shared),
                "losses": sum(frozen[key] and not current[key] for key in shared),
            }
        report["variants"][name] = entry

    args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
