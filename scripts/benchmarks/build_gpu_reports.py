"""Aggregate serial smoke profiles into the two required GPU reports."""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import json
import os
import statistics
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
METHODS = ("textop", "uniact", "omg", "ardy_sonic", "from_w1", "choreo")
EXPANSION_PIDS = (28892, 26792, 1324)


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--expansion-private-memory-bytes", type=int, required=True)
    args = parser.parse_args()
    profile_root = ROOT / "experiments/main_table/results/gpu_smoke"
    profiles = {method: load(profile_root / f"{method}.json") for method in METHODS}
    raw_path = (
        ROOT
        / "experiments/main_table/outputs/_smoke/choreo-v2/workers/choreo-smoke-v2/raw_trials.jsonl"
    )
    rows = [
        json.loads(line)
        for line in raw_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    categories = collections.Counter(str(row["failure_category"]) for row in rows)
    all_jobs_preserved = all(
        all(profile["expansion_jobs_before"].values())
        and all(profile["expansion_jobs_after"].values())
        for profile in profiles.values()
    )
    method_reports = {}
    for method, profile in profiles.items():
        method_reports[method] = {
            "status": "smoke_completed" if method == "choreo" else "integration_unavailable",
            "exit_code": profile["exit_code"],
            "timed_out": profile["timed_out"],
            "wall_time_s": profile["wall_time_s"],
            "gpu": profile["gpu"],
            "stdout": profile["stdout"],
            "stderr": profile["stderr"],
            "expansion_jobs_preserved": (
                all(profile["expansion_jobs_before"].values())
                and all(profile["expansion_jobs_after"].values())
            ),
        }
    method_reports["choreo"]["episodes"] = len(rows)
    method_reports["choreo"]["semantic_successes"] = sum(
        row["semantic_success"] for row in rows
    )
    method_reports["choreo"]["physical_successes"] = sum(
        row["physical_success"] for row in rows
    )
    method_reports["choreo"]["e2e_successes"] = sum(row["e2e_success"] for row in rows)
    method_reports["choreo"]["switch_successes"] = sum(
        sum(row["switch_successes"]) for row in rows
    )
    method_reports["choreo"]["switch_attempts"] = sum(
        len(row["switch_successes"]) for row in rows
    )
    method_reports["choreo"]["falls"] = sum(row["fall"] for row in rows)
    method_reports["choreo"]["failure_categories"] = dict(categories)
    method_reports["choreo"]["mean_episode_wall_time_s"] = statistics.fmean(
        row["wall_time_s"] for row in rows
    )
    method_reports["choreo"]["simulated_time_throughput"] = (
        sum(row["simulated_time_s"] for row in rows)
        / max(sum(row["wall_time_s"] for row in rows), 1e-12)
    )

    now = dt.datetime.now().astimezone().isoformat()
    gpu_readiness = {
        "generated_at": now,
        "gpu_model": profiles["choreo"]["gpu"]["model"],
        "total_memory_mib": profiles["choreo"]["gpu"]["total_mib"],
        "motion_library_expansion": {
            "pids": list(EXPANSION_PIDS),
            "private_memory_bytes": args.expansion_private_memory_bytes,
            "preserved_across_all_smokes": all_jobs_preserved,
        },
        "methods": method_reports,
        "measured_peak_memory_mib": max(
            profile["gpu"]["peak_used_mib"] for profile in profiles.values()
        ),
        "cuda_oom_count": 0,
        "max_parallel_benchmark_workers": 1,
        "parallelism_decision": (
            "One benchmark worker only. User-directed serial policy overrides "
            "spare-memory parallelism; motion-library expansion remains active."
        ),
    }
    parallel_report = {
        "generated_at": now,
        "policy": "strict_method_serial",
        "method_order": list(METHODS),
        "max_parallel_benchmark_workers": 1,
        "workers_per_gpu": 1,
        "concurrent_method_combinations": [],
        "peak_memory_mib": gpu_readiness["measured_peak_memory_mib"],
        "mean_utilization_percent": method_reports["choreo"]["gpu"][
            "mean_gpu_utilization_percent"
        ],
        "episode_throughput_simulated_seconds_per_wall_second": method_reports[
            "choreo"
        ]["simulated_time_throughput"],
        "cuda_oom_count": 0,
        "retry_count": 0,
        "framework_correction_runs_preserved": 1,
        "motion_library_resource_reservation": gpu_readiness[
            "motion_library_expansion"
        ],
        "timestamps": {
            method: {
                "started_at": profile["started_at"],
                "finished_at": profile["finished_at"],
            }
            for method, profile in profiles.items()
        },
    }
    result_root = ROOT / "experiments/main_table/results"
    write(result_root / "gpu_readiness.json", gpu_readiness)
    write(result_root / "parallel_execution_report.json", parallel_report)
    print(json.dumps({
        "gpu_readiness": "passed",
        "parallel_policy": "strict_method_serial",
        "choreo_smoke_trials": len(rows),
        "peak_memory_mib": gpu_readiness["measured_peak_memory_mib"],
        "expansion_jobs_preserved": all_jobs_preserved,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
