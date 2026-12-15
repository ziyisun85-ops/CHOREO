"""Keep one formal worker running only while expansion-safe memory remains."""

from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import psutil


ROOT = Path(__file__).resolve().parents[2]
EXPANSION_COMMAND = "reprocess_source_adapter_resources.py"
EXPANSION_ROLES = ("twist2_g1.yaml", "opentrack_g1.yaml")
EXPECTED_TRIALS = 500


class PerformanceInformation(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("CommitTotal", ctypes.c_size_t),
        ("CommitLimit", ctypes.c_size_t),
        ("CommitPeak", ctypes.c_size_t),
        ("PhysicalTotal", ctypes.c_size_t),
        ("PhysicalAvailable", ctypes.c_size_t),
        ("SystemCache", ctypes.c_size_t),
        ("KernelTotal", ctypes.c_size_t),
        ("KernelPaged", ctypes.c_size_t),
        ("KernelNonpaged", ctypes.c_size_t),
        ("PageSize", ctypes.c_size_t),
        ("HandleCount", ctypes.c_ulong),
        ("ProcessCount", ctypes.c_ulong),
        ("ThreadCount", ctypes.c_ulong),
    ]


def memory_snapshot() -> dict:
    info = PerformanceInformation()
    info.cb = ctypes.sizeof(info)
    if os.name == "nt" and ctypes.windll.psapi.GetPerformanceInfo(
        ctypes.byref(info), info.cb
    ):
        scale = float(info.PageSize) / 1024**2
        return {
            "free_physical_mib": info.PhysicalAvailable * scale,
            "free_commit_mib": (info.CommitLimit - info.CommitTotal) * scale,
            "commit_total_mib": info.CommitTotal * scale,
            "commit_limit_mib": info.CommitLimit * scale,
        }
    virtual = psutil.virtual_memory()
    return {
        "free_physical_mib": virtual.available / 1024**2,
        "free_commit_mib": psutil.swap_memory().free / 1024**2,
    }


def count_trials(path: Path) -> int:
    if not path.exists():
        return 0
    with path.open("rb") as stream:
        return sum(1 for line in stream if line.strip())


def write_status(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def append_event(path: Path, value: dict) -> None:
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, separators=(",", ":")) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def expansion_state() -> tuple[bool, dict[str, int | None]]:
    parents = []
    for process in psutil.process_iter(["cmdline", "create_time"]):
        try:
            command = " ".join(process.info["cmdline"] or []).lower()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if EXPANSION_COMMAND in command and "amass" in command:
            parents.append(process)
    if not parents:
        return False, {role: None for role in EXPANSION_ROLES}
    parent = max(parents, key=lambda process: process.info["create_time"] or 0.0)
    try:
        descendants = parent.children(recursive=True)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        descendants = []
    roles: dict[str, int | None] = {role: None for role in EXPANSION_ROLES}
    for process in descendants:
        try:
            command = " ".join(process.cmdline()).lower()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        for role in roles:
            if role in command:
                roles[role] = process.pid
    return True, roles


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--poll-seconds", type=float, default=5.0)
    parser.add_argument("--min-start-physical-mib", type=float, default=1800.0)
    parser.add_argument("--min-start-commit-mib", type=float, default=5200.0)
    parser.add_argument("--min-running-physical-mib", type=float, default=512.0)
    parser.add_argument("--min-running-commit-mib", type=float, default=768.0)
    args = parser.parse_args()

    output = ROOT / "experiments/main_table/outputs/choreo"
    raw_path = output / "workers/formal-s000/raw_trials.jsonl"
    status_path = ROOT / "experiments/main_table/results/formal_execution_status.json"
    log_root = ROOT / "experiments/main_table/logs/formal"
    log_root.mkdir(parents=True, exist_ok=True)
    event_path = log_root / "supervisor_events.jsonl"
    command = [
        sys.executable,
        str(ROOT / "scripts/benchmarks/run_main_table.py"),
        "--method",
        "choreo",
        "--device",
        "cpu",
        "--max-parallel-workers",
        "1",
        "--num-shards",
        "1",
        "--shard-id",
        "0",
        "--worker-id",
        "formal-s000",
        "--resume",
    ]
    child = None
    stdout = stderr = None
    previous = (
        json.loads(status_path.read_text(encoding="utf-8"))
        if status_path.exists()
        else {}
    )
    attempts = previous.get("attempts", [])
    last_stop_reason = previous.get("last_stop_reason")
    last_worker_stop = previous.get("last_worker_stop")
    started_at = dt.datetime.now().astimezone().isoformat()

    try:
        while True:
            completed = count_trials(raw_path)
            memory = memory_snapshot()
            parent_alive, expansion_roles = expansion_state()

            if child is not None and child.poll() is None:
                if (
                    memory["free_physical_mib"] < args.min_running_physical_mib
                    or memory["free_commit_mib"] < args.min_running_commit_mib
                ):
                    last_stop_reason = "running_memory_guard"
                    last_worker_stop = {
                        "pid": child.pid,
                        "reason": last_stop_reason,
                        "completed_trials": completed,
                        "memory": memory,
                        "expansion_roles": expansion_roles,
                        "requested_at": dt.datetime.now().astimezone().isoformat(),
                    }
                    append_event(
                        event_path, {"event": "worker_stop_requested", **last_worker_stop}
                    )
                    child.terminate()
                    try:
                        child.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()

            if child is not None and child.poll() is not None:
                return_code = child.returncode
                stdout.close()
                stderr.close()
                stdout = stderr = None
                child = None
                completed = count_trials(raw_path)
                append_event(event_path, {
                    "event": "worker_exit",
                    "return_code": return_code,
                    "completed_trials": completed,
                    "at": dt.datetime.now().astimezone().isoformat(),
                })
                last_stop_reason = last_stop_reason or f"worker_exit_{return_code}"

            if child is None and completed == EXPECTED_TRIALS:
                write_status(status_path, {
                    "phase": 8,
                    "status": "complete",
                    "method": "choreo",
                    "expected_trials": EXPECTED_TRIALS,
                    "completed_trials": completed,
                    "worker_id": "formal-s000",
                    "device": "cpu",
                    "attempts": attempts,
                    "started_at": started_at,
                    "finished_at": dt.datetime.now().astimezone().isoformat(),
                    "expansion_parent_alive": parent_alive,
                    "expansion_roles": expansion_roles,
                })
                return 0

            safe_to_start = (
                memory["free_physical_mib"] >= args.min_start_physical_mib
                and memory["free_commit_mib"] >= args.min_start_commit_mib
            )
            if child is None and completed < EXPECTED_TRIALS and safe_to_start:
                stdout = (log_root / "choreo.supervisor.stdout.log").open(
                    "a", encoding="utf-8"
                )
                stderr = (log_root / "choreo.supervisor.stderr.log").open(
                    "a", encoding="utf-8"
                )
                child = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdout=stdout,
                    stderr=stderr,
                    creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                )
                attempts.append({
                    "pid": child.pid,
                    "started_at": dt.datetime.now().astimezone().isoformat(),
                    "completed_before": completed,
                    "memory_before": memory,
                })
                append_event(event_path, {"event": "worker_started", **attempts[-1]})
                last_stop_reason = None

            write_status(status_path, {
                "phase": 8,
                "status": "running" if child is not None else "waiting_for_safe_memory",
                "method": "choreo",
                "expected_trials": EXPECTED_TRIALS,
                "completed_trials": count_trials(raw_path),
                "worker_id": "formal-s000",
                "device": "cpu",
                "supervisor_pid": os.getpid(),
                "worker_pid": child.pid if child is not None else None,
                "command": command,
                "memory": memory,
                "thresholds_mib": {
                    "start_physical": args.min_start_physical_mib,
                    "start_commit": args.min_start_commit_mib,
                    "running_physical": args.min_running_physical_mib,
                    "running_commit": args.min_running_commit_mib,
                },
                "last_stop_reason": last_stop_reason,
                "last_worker_stop": last_worker_stop,
                "attempts": attempts,
                "expansion_parent_alive": parent_alive,
                "expansion_roles": expansion_roles,
                "expansion_jobs_preserved": parent_alive,
                "updated_at": dt.datetime.now().astimezone().isoformat(),
            })
            time.sleep(max(1.0, args.poll_seconds))
    finally:
        if child is not None and child.poll() is None:
            child.terminate()
            child.wait(timeout=30)
        if stdout is not None:
            stdout.close()
        if stderr is not None:
            stderr.close()


if __name__ == "__main__":
    raise SystemExit(main())
