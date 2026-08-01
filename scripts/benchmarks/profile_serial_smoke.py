"""Run one Table 1 smoke command and record GPU samples."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None


ROOT = Path(__file__).resolve().parents[2]
EXPANSION_PIDS = (28892, 26792, 1324)


def gpu_sample() -> dict[str, float | str]:
    fields = (
        "name,memory.total,memory.used,memory.free,"
        "utilization.gpu,utilization.memory"
    )
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        text=True,
        encoding="utf-8",
    ).strip().splitlines()[0]
    name, total, used, free, gpu_util, memory_util = [item.strip() for item in output.split(",")]
    return {
        "timestamp": dt.datetime.now().astimezone().isoformat(),
        "name": name,
        "total_mib": float(total),
        "used_mib": float(used),
        "free_mib": float(free),
        "gpu_utilization_percent": float(gpu_util),
        "memory_utilization_percent": float(memory_util),
    }


def alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("method")
    parser.add_argument("--timeout", type=float, default=900.0)
    parser.add_argument("--min-free-physical-mib", type=float, default=0.0)
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = [
        sys.executable,
        str(ROOT / "scripts/benchmarks/run_main_table.py"),
        "--method",
        args.method,
        "--max-parallel-workers",
        "1",
        *args.runner_args,
    ]
    samples = [gpu_sample()]
    before_jobs = {str(pid): alive(pid) for pid in EXPANSION_PIDS}
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
    )
    process_memory = []
    timed_out = False
    resource_guard_triggered = False
    while process.poll() is None:
        if time.perf_counter() - started > args.timeout:
            timed_out = True
            process.terminate()
            break
        if (
            psutil is not None
            and args.min_free_physical_mib
            and psutil.virtual_memory().available < args.min_free_physical_mib * 1024**2
        ):
            resource_guard_triggered = True
            process.terminate()
            break
        time.sleep(0.2)
        samples.append(gpu_sample())
        if psutil is not None:
            try:
                process_memory.append(psutil.Process(process.pid).memory_info()._asdict())
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
    stdout, stderr = process.communicate()
    samples.append(gpu_sample())
    elapsed = time.perf_counter() - started
    after_jobs = {str(pid): alive(pid) for pid in EXPANSION_PIDS}
    log_root = ROOT / "experiments/main_table/logs/gpu_smoke"
    log_root.mkdir(parents=True, exist_ok=True)
    (log_root / f"{args.method}.stdout.log").write_text(stdout, encoding="utf-8")
    (log_root / f"{args.method}.stderr.log").write_text(stderr, encoding="utf-8")
    report = {
        "method": args.method,
        "command": command,
        "started_at": samples[0]["timestamp"],
        "finished_at": samples[-1]["timestamp"],
        "exit_code": process.returncode,
        "timed_out": timed_out,
        "resource_guard_triggered": resource_guard_triggered,
        "wall_time_s": elapsed,
        "gpu": {
            "model": samples[0]["name"],
            "total_mib": samples[0]["total_mib"],
            "used_before_mib": samples[0]["used_mib"],
            "peak_used_mib": max(float(item["used_mib"]) for item in samples),
            "used_after_mib": samples[-1]["used_mib"],
            "mean_gpu_utilization_percent": statistics.fmean(
                float(item["gpu_utilization_percent"]) for item in samples
            ),
            "sample_count": len(samples),
        },
        "process_memory": ({
            "peak_private_bytes": max(
                int(item.get("private", item.get("pagefile", 0)))
                for item in process_memory
            ),
            "peak_rss_bytes": max(int(item.get("rss", 0)) for item in process_memory),
            "peak_vms_bytes": max(int(item.get("vms", 0)) for item in process_memory),
            "sample_count": len(process_memory),
        } if process_memory else None),
        "expansion_jobs_before": before_jobs,
        "expansion_jobs_after": after_jobs,
        "stdout": str((log_root / f"{args.method}.stdout.log").relative_to(ROOT)),
        "stderr": str((log_root / f"{args.method}.stderr.log").relative_to(ROOT)),
    }
    destination = ROOT / "experiments/main_table/results/gpu_smoke" / f"{args.method}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(report, indent=2), encoding="utf-8")
    os.replace(temporary, destination)
    print(json.dumps(report, indent=2))
    return 125 if resource_guard_triggered else 124 if timed_out else int(process.returncode or 0)


if __name__ == "__main__":
    raise SystemExit(main())
