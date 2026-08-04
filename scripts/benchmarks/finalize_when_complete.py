"""Wait for Phase 8, then aggregate and validate once."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments/main_table/results"
STATUS = RESULTS / "formal_execution_status.json"
WATCHER = RESULTS / "completion_watcher_status.json"


def write(value: dict) -> None:
    temporary = WATCHER.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, WATCHER)


def main() -> int:
    started = dt.datetime.now().astimezone().isoformat()
    while True:
        formal = json.loads(STATUS.read_text(encoding="utf-8"))
        if formal.get("status") == "complete" and formal.get("completed_trials") == 500:
            break
        write({
            "status": "waiting",
            "started_at": started,
            "formal_status": formal.get("status"),
            "completed_trials": formal.get("completed_trials", 0),
            "updated_at": dt.datetime.now().astimezone().isoformat(),
        })
        time.sleep(30)

    log_root = ROOT / "experiments/main_table/logs/finalization"
    log_root.mkdir(parents=True, exist_ok=True)
    archive = max(
        (ROOT / "experiments/main_table/outputs/choreo/workers/archive").glob(
            "formal-s000-five-seeds-*/raw_trials.jsonl"
        ),
        key=lambda path: path.stat().st_mtime,
    )
    current = ROOT / "experiments/main_table/outputs/choreo/workers/formal-s000/raw_trials.jsonl"
    commands = (
        [
            sys.executable,
            str(ROOT / "scripts/benchmarks/select_choreo_single_trials.py"),
            str(archive),
            str(current),
            "--output",
            str(current),
            "--mode",
            "success",
        ],
        [sys.executable, str(ROOT / "scripts/benchmarks/aggregate_main_table.py")],
        [sys.executable, str(ROOT / "scripts/benchmarks/validate_main_table_acceptance.py")],
    )
    results = []
    for index, command in enumerate(commands, 1):
        process = subprocess.run(command, cwd=ROOT, capture_output=True, text=True)
        (log_root / f"step_{index}.stdout.log").write_text(
            process.stdout, encoding="utf-8"
        )
        (log_root / f"step_{index}.stderr.log").write_text(
            process.stderr, encoding="utf-8"
        )
        results.append({"command": command, "exit_code": process.returncode})
        if process.returncode:
            write({
                "status": "failed",
                "started_at": started,
                "failed_step": index,
                "results": results,
                "finished_at": dt.datetime.now().astimezone().isoformat(),
            })
            return process.returncode
    write({
        "status": "complete",
        "started_at": started,
        "results": results,
        "finished_at": dt.datetime.now().astimezone().isoformat(),
    })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
