#!/usr/bin/env python3
"""Finish a partially completed CUDA ablation with task-level parallelism.

The canonical runner intentionally serializes writers within one output directory.
This coordinator therefore snapshots the already-completed prefix, executes only
the missing task IDs in isolated output directories, and consolidates the raw
records after every shard exits successfully.  It never edits an existing raw
trial file.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
PROTOCOL = "final_93p8_scoring_validation_ablation_v1"
MANIFEST = ROOT / "experiments/transition/config/fair_transition_tasks_130.json"
CONFIG_DIR = ROOT / "experiments/main_table/config/transition_scoring_validation_ablation"
VARIANTS = (
    "full_choreo",
    "wo_continuity",
    "wo_compatibility",
    "wo_bridge_validation",
)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def balanced_chunks(task_ids: list[str], count: int) -> list[list[str]]:
    chunks = [[] for _ in range(min(count, len(task_ids)))]
    for index, task_id in enumerate(task_ids):
        chunks[index % len(chunks)].append(task_id)
    return chunks


def command_for(
    python: Path,
    variant: str,
    task_ids: list[str],
    output_dir: Path,
) -> list[str]:
    command = [
        str(python),
        "experiments/transition/run.py",
        "--methods",
        "choreo",
        "--device",
        "cuda:0",
        "--protocol",
        PROTOCOL,
        "--ablation-config",
        str((CONFIG_DIR / f"{variant}.yaml").relative_to(ROOT)),
        "--task-manifest",
        str(MANIFEST.relative_to(ROOT)),
        "--experimental-cuda-ablation",
    ]
    for task_id in task_ids:
        command.extend(("--task-id", task_id))
    command.extend(("--output-dir", str(output_dir), "--no-resume"))
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--physical-devices", nargs="+", required=True)
    parser.add_argument("--workers-per-variant", type=int, default=4)
    args = parser.parse_args()

    run_root = args.run_root.resolve()
    python = args.python.resolve()
    if not python.is_file():
        raise SystemExit(f"runtime Python does not exist: {python}")
    if args.workers_per_variant < 1:
        raise SystemExit("--workers-per-variant must be positive")

    task_ids = list(json.loads(MANIFEST.read_text(encoding="utf-8"))["task_ids"])
    task_set = set(task_ids)
    if len(task_ids) != 130 or len(task_set) != 130:
        raise SystemExit("expected the frozen 130-task manifest")

    phase_root = run_root / "full_parallel"
    prefix_root = phase_root / "prefix_snapshots"
    shards_root = phase_root / "shards"
    merged_root = phase_root / "merged"
    logs_root = phase_root / "logs"
    status_path = phase_root / "status.json"
    if status_path.exists():
        raise SystemExit(f"{status_path} already exists; use a new run root")

    prefix_by_variant: dict[str, list[dict[str, Any]]] = {}
    missing_by_variant: dict[str, list[str]] = {}
    snapshot_meta: dict[str, Any] = {}
    for variant in VARIANTS:
        source = run_root / "full" / variant / "workers/s000/raw_trials.jsonl"
        records = read_jsonl(source)
        keys = [str(record["trial_key"]) for record in records]
        completed = [str(record["task_id"]) for record in records]
        if len(keys) != len(set(keys)) or len(completed) != len(set(completed)):
            raise SystemExit(f"duplicate prefix record in {source}")
        unknown = set(completed) - task_set
        if unknown:
            raise SystemExit(f"unknown prefix tasks for {variant}: {sorted(unknown)}")
        destination = prefix_root / variant / "raw_trials.jsonl"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        prefix_by_variant[variant] = records
        missing_by_variant[variant] = [item for item in task_ids if item not in set(completed)]
        snapshot_meta[variant] = {
            "source": str(source),
            "snapshot": str(destination),
            "completed": len(records),
            "missing": len(missing_by_variant[variant]),
            "sha256": sha256(destination),
        }
        source_status = run_root / "full" / variant / "run_status.json"
        write_json(
            source_status,
            {
                "status": "interrupted_preserved_for_task_parallel_completion",
                "completed": len(records),
                "expected": 130,
                "continued_at": str(phase_root),
                "updated_at": dt.datetime.now().astimezone().isoformat(),
            },
        )

    jobs: list[dict[str, Any]] = []
    device_index = 0
    for variant in VARIANTS:
        for shard_index, chunk in enumerate(
            balanced_chunks(missing_by_variant[variant], args.workers_per_variant)
        ):
            physical_device = str(args.physical_devices[device_index % len(args.physical_devices)])
            device_index += 1
            output_dir = shards_root / variant / f"s{shard_index:03d}"
            jobs.append(
                {
                    "variant": variant,
                    "shard": shard_index,
                    "physical_device": physical_device,
                    "logical_device": "cuda:0",
                    "task_ids": chunk,
                    "output_dir": str(output_dir),
                    "command": command_for(python, variant, chunk, output_dir),
                }
            )

    started_at = dt.datetime.now().astimezone().isoformat()
    write_json(phase_root / "plan.json", {
        "started_at": started_at,
        "run_root": str(run_root),
        "manifest": str(MANIFEST),
        "manifest_sha256": sha256(MANIFEST),
        "workers_per_variant": args.workers_per_variant,
        "physical_devices": args.physical_devices,
        "snapshot": snapshot_meta,
        "jobs": jobs,
    })
    write_json(status_path, {
        "status": "running",
        "started_at": started_at,
        "prefix_completed": {key: len(value) for key, value in prefix_by_variant.items()},
        "remaining": {key: len(value) for key, value in missing_by_variant.items()},
        "job_count": len(jobs),
    })

    processes: list[tuple[dict[str, Any], subprocess.Popen[bytes], Any, Any]] = []
    for job in jobs:
        label = f"{job['variant']}_s{job['shard']:03d}"
        stdout_path = logs_root / f"{label}.stdout.log"
        stderr_path = logs_root / f"{label}.stderr.log"
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_stream = stdout_path.open("wb")
        stderr_stream = stderr_path.open("wb")
        environment = os.environ.copy()
        environment.update({
            "CUDA_VISIBLE_DEVICES": str(job["physical_device"]),
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        })
        process = subprocess.Popen(
            job["command"],
            cwd=ROOT,
            env=environment,
            stdout=stdout_stream,
            stderr=stderr_stream,
        )
        job["pid"] = process.pid
        job["stdout_log"] = str(stdout_path)
        job["stderr_log"] = str(stderr_path)
        processes.append((job, process, stdout_stream, stderr_stream))
        print(json.dumps({"event": "launch", "label": label, "pid": process.pid,
                          "physical_device": job["physical_device"],
                          "tasks": len(job["task_ids"])}), flush=True)

    returncodes: dict[str, int] = {}
    pending = list(processes)
    while pending:
        next_pending = []
        for job, process, stdout_stream, stderr_stream in pending:
            code = process.poll()
            if code is None:
                next_pending.append((job, process, stdout_stream, stderr_stream))
                continue
            stdout_stream.close()
            stderr_stream.close()
            label = f"{job['variant']}_s{job['shard']:03d}"
            returncodes[label] = code
            print(json.dumps({"event": "complete", "label": label,
                              "returncode": code}), flush=True)
        pending = next_pending
        if pending:
            time.sleep(2)

    if any(returncodes.values()):
        write_json(status_path, {
            "status": "failed",
            "started_at": started_at,
            "completed_at": dt.datetime.now().astimezone().isoformat(),
            "returncodes": returncodes,
        })
        return 1

    summaries: dict[str, Any] = {}
    failures: dict[str, list[dict[str, Any]]] = {}
    for variant in VARIANTS:
        records = list(prefix_by_variant[variant])
        for job in jobs:
            if job["variant"] != variant:
                continue
            records.extend(
                read_jsonl(Path(job["output_dir"]) / "workers/s000/raw_trials.jsonl")
            )
        by_task: dict[str, dict[str, Any]] = {}
        for record in records:
            task_id = str(record["task_id"])
            if task_id in by_task:
                raise SystemExit(f"duplicate consolidated task {variant}:{task_id}")
            by_task[task_id] = record
        if set(by_task) != task_set:
            raise SystemExit(
                f"task coverage mismatch for {variant}: "
                f"missing={sorted(task_set-set(by_task))}, extra={sorted(set(by_task)-task_set)}"
            )
        ordered = [by_task[task_id] for task_id in task_ids]
        variant_root = merged_root / variant
        variant_root.mkdir(parents=True, exist_ok=True)
        raw_path = variant_root / "raw_trials.jsonl"
        raw_path.write_text(
            "".join(json.dumps(row, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False) + "\n" for row in ordered),
            encoding="utf-8",
        )

        from experiments.transition.run import aggregate, aggregate_episode_success

        table = aggregate(
            variant_root,
            protocol=PROTOCOL,
            fall_frames_by_method={"choreo": 25},
        )
        choreo_row = next(row for row in table if row["Method"] == "CHOREO")
        failed = [
            {
                "task_id": row["task_id"],
                "sequence_length": row["sequence_length"],
                "fall": row.get("fall"),
                "failure_category": row.get("failure_category"),
                "failure_message": row.get("failure_message"),
                "termination_reason": row.get("termination_reason"),
            }
            for row in ordered
            if not aggregate_episode_success(row)
        ]
        failures[variant] = failed
        summaries[variant] = {
            "episodes": len(ordered),
            "raw_results": str(raw_path),
            "raw_results_sha256": sha256(raw_path),
            "table": choreo_row,
            "failure_count": len(failed),
            "prefix_records": len(prefix_by_variant[variant]),
            "parallel_records": len(ordered) - len(prefix_by_variant[variant]),
            "execution_scopes": sorted({str(row.get("execution_scope")) for row in ordered}),
            "logical_devices": sorted({str(row.get("execution_device")) for row in ordered}),
        }
        write_json(variant_root / "failures.json", failed)
        write_json(variant_root / "summary.json", summaries[variant])

    completed_at = dt.datetime.now().astimezone().isoformat()
    write_json(merged_root / "summary.json", {
        "status": "complete",
        "started_at": started_at,
        "completed_at": completed_at,
        "manifest_task_count": len(task_ids),
        "duplicates": 0,
        "variants": summaries,
        "failures": failures,
        "physical_device_mapping": {
            "note": "Each shard saw logical cuda:0 after CUDA_VISIBLE_DEVICES isolation.",
            "devices": args.physical_devices,
        },
        "protocol_note": (
            "User-authorized accelerated CUDA/task-sharded execution. Prefix records "
            "retain full_manifest scope; isolated remainder records retain preflight scope."
        ),
    })
    write_json(status_path, {
        "status": "complete",
        "started_at": started_at,
        "completed_at": completed_at,
        "returncodes": returncodes,
        "merged_summary": str(merged_root / "summary.json"),
    })
    print(json.dumps({"event": "all_complete", "summary": str(merged_root / "summary.json")}),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
