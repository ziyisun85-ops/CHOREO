"""Provision the current baseline after Table 1 acceptance."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/main_table/results"
STATUS = RESULTS / "baseline_environment_queue_status.json"
METHODS = ("uniact",)


def write(value: dict) -> None:
    temporary = STATUS.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, STATUS)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        assert METHODS == ("uniact",)
        print(json.dumps({"status": "passed", "methods": METHODS}))
        return 0

    started = dt.datetime.now().astimezone().isoformat()
    while True:
        completion = json.loads(
            (RESULTS / "completion_watcher_status.json").read_text(encoding="utf-8")
        )
        if completion.get("status") == "complete":
            break
        if completion.get("status") == "failed":
            write({"status": "blocked", "reason": "table1_acceptance_failed", "completion": completion})
            return 1
        write({
            "status": "waiting_for_table1_acceptance",
            "methods": METHODS,
            "started_at": started,
            "updated_at": dt.datetime.now().astimezone().isoformat(),
        })
        time.sleep(30)

    results = []
    for method in METHODS:
        write({
            "status": "provisioning",
            "current_method": method,
            "methods": METHODS,
            "results": results,
            "started_at": started,
            "updated_at": dt.datetime.now().astimezone().isoformat(),
        })
        process = subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/benchmarks/provision_baseline_environment.py"),
                "--method",
                method,
                "--execute",
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        log_dir = ROOT / "experiments/main_table/logs/baseline_environments" / method
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / "launcher.stdout.log").write_text(process.stdout, encoding="utf-8")
        (log_dir / "launcher.stderr.log").write_text(process.stderr, encoding="utf-8")
        results.append({"method": method, "exit_code": process.returncode})

    status = "complete" if all(item["exit_code"] == 0 for item in results) else "complete_with_failures"
    write({
        "status": status,
        "methods": METHODS,
        "results": results,
        "started_at": started,
        "finished_at": dt.datetime.now().astimezone().isoformat(),
    })
    return 0 if status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
