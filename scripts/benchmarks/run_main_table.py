"""Serial, resumable Table 1 runner."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Iterable

import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.main_table.evaluation import RESOURCE_MARKERS, TrialEvaluator
from experiments.main_table.methods.adapters import UnavailableBaselineMethod, method_factory
from experiments.main_table.methods.base import MethodExecutionResult


METHODS = ("textop", "uniact", "omg", "ardy_sonic", "from_w1", "choreo")
PROMPT_FILES = (
    "atomic_prompts.jsonl",
    "sequence_2_prompts.jsonl",
    "sequence_3_prompts.jsonl",
    "sequence_5_prompts.jsonl",
    "sequence_8_prompts.jsonl",
)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(temporary, path)


def append_jsonl(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


class SerialRunLock:
    """One benchmark worker; expansion workers are intentionally outside this lock."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.handle: Any = None

    def __enter__(self) -> "SerialRunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a+b")
        if self.path.stat().st_size == 0:
            self.handle.seek(0)
            self.handle.write(b"0")
            self.handle.flush()
        self.handle.seek(0)
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self.handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            raise RuntimeError("another Table 1 benchmark worker is already running") from exc
        return self

    def __exit__(self, *_: Any) -> None:
        if self.handle is None:
            return
        self.handle.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(self.handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
        self.handle.close()


class TrialStore:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.completed: dict[str, str] = {}
        if path.exists():
            for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                record = json.loads(line)
                encoded = json.dumps(record, sort_keys=True, separators=(",", ":"))
                prior = self.completed.setdefault(record["trial_key"], encoded)
                if prior != encoded:
                    raise ValueError(f"conflicting duplicate trial at {path}:{number}")

    def append(self, record: dict[str, Any]) -> bool:
        key = record["trial_key"]
        encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        if key in self.completed:
            return False
        with self.path.open("a", encoding="utf-8", newline="\n") as stream:
            stream.write(encoded + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        self.completed[key] = encoded
        return True


def load_tasks(data_root: Path) -> list[dict[str, Any]]:
    tasks = []
    for filename in PROMPT_FILES:
        with (data_root / filename).open(encoding="utf-8") as stream:
            tasks.extend(json.loads(line) for line in stream if line.strip())
    return tasks


def selected_trials(
    tasks: list[dict[str, Any]],
    seeds: list[int],
    method: str,
    *,
    num_shards: int,
    shard_id: int,
    max_tasks_per_length: int | None,
    smoke: bool,
    limit: int | None,
) -> Iterable[tuple[dict[str, Any], int]]:
    if max_tasks_per_length is not None or smoke:
        maximum = 2 if smoke else int(max_tasks_per_length)
        keep: set[str] = set()
        counts: dict[int, int] = {}
        for task in tasks:
            length = int(task["sequence_length"])
            canonical = str(task["canonical_task_id"])
            if canonical not in keep and counts.get(length, 0) < maximum:
                keep.add(canonical)
                counts[length] = counts.get(length, 0) + 1
        tasks = [task for task in tasks if task["canonical_task_id"] in keep]
    if smoke:
        tasks = [task for task in tasks if int(task["prompt_variant_id"]) == 0]
        seeds = seeds[:1]
    yielded = 0
    for task in tasks:
        for seed in seeds:
            key = f"{method}|{task['task_id']}|{task['prompt_variant_id']}|{seed}"
            assigned = int(hashlib.sha256(key.encode("utf-8")).hexdigest(), 16) % num_shards
            if assigned != shard_id:
                continue
            yield task, seed
            yielded += 1
            if limit is not None and yielded >= limit:
                return


def merge_workers(output_dir: Path) -> dict[str, Any]:
    def artifact_path(path: Path) -> str:
        try:
            return str(path.resolve().relative_to(ROOT.resolve()))
        except ValueError:
            return str(path.resolve())

    records: dict[str, str] = {}
    sources = sorted((output_dir / "workers").glob("*/raw_trials.jsonl"))
    for source in sources:
        for number, line in enumerate(source.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            record = json.loads(line)
            encoded = json.dumps(record, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            prior = records.setdefault(record["trial_key"], encoded)
            if prior != encoded:
                raise ValueError(f"conflicting duplicate trial at {source}:{number}")
    destination = output_dir / "raw_trials.jsonl"
    temporary = destination.with_suffix(".jsonl.tmp")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary.write_text(
        "\n".join(records[key] for key in sorted(records)) + ("\n" if records else ""),
        encoding="utf-8",
    )
    os.replace(temporary, destination)
    summary = {
        "worker_files": [artifact_path(path) for path in sources],
        "unique_trials": len(records),
        "output": artifact_path(destination),
    }
    write_json(output_dir / "merge_summary.json", summary)
    return summary


def failure_result(method: str, prompt: str, exc: Exception) -> MethodExecutionResult:
    message = f"{type(exc).__name__}: {exc}"
    category = (
        "resource_failure"
        if any(marker in message.lower() for marker in RESOURCE_MARKERS)
        else "runtime_failure"
    )
    return MethodExecutionResult(
        method=method,
        prompt=prompt,
        termination_reason=category,
        method_log={
            "failure_category": category,
            "failure_message": message,
            "test_time_gradient_updates": 0,
        },
    )


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser()
    value.add_argument("--method", required=True, choices=METHODS)
    value.add_argument("--device", default="cuda:0")
    value.add_argument("--num-shards", "--shard-count", type=int, default=1)
    value.add_argument("--shard-id", type=int, default=0)
    value.add_argument("--worker-id")
    value.add_argument("--resume", dest="resume", action="store_true", default=True)
    value.add_argument("--no-resume", dest="resume", action="store_false")
    value.add_argument("--max-parallel-workers", type=int, default=1)
    value.add_argument("--output-dir", type=Path)
    value.add_argument("--max-canonical-tasks-per-length", type=int)
    value.add_argument("--repetitions", type=int, default=1)
    value.add_argument("--limit", type=int)
    value.add_argument("--smoke", action="store_true")
    value.add_argument("--merge-only", action="store_true")
    return value


def main() -> int:
    args = parser().parse_args()
    if args.max_parallel_workers != 1:
        raise SystemExit("--max-parallel-workers must be 1 for this serial experiment")
    if args.num_shards < 1 or not 0 <= args.shard_id < args.num_shards:
        raise SystemExit("shard-id must be in [0, num-shards)")
    if not 1 <= args.repetitions <= 5:
        raise SystemExit("repetitions must be in [1, 5]")

    output_dir = (args.output_dir or ROOT / "experiments/main_table/outputs" / args.method).resolve()
    worker_id = args.worker_id or f"{args.method}-s{args.shard_id:03d}"
    worker_dir = output_dir / "workers" / worker_id
    worker_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = worker_dir / "stdout.log"
    stderr_path = worker_dir / "stderr.log"
    stderr_path.touch(exist_ok=True)
    lock_path = ROOT / "experiments/main_table/outputs/.serial_benchmark.lock"
    with SerialRunLock(lock_path):
        if args.merge_only:
            print(json.dumps(merge_workers(output_dir), indent=2))
            return 0

        config = yaml.safe_load(
            (ROOT / "experiments/main_table/config/main_table.yaml").read_text(encoding="utf-8")
        )
        tasks = load_tasks(ROOT / "experiments/main_table/data")
        seeds = [int(seed) for seed in config["seeds"]][: args.repetitions]
        adapter = method_factory(args.method)
        method_config = {
            "harness_config": config["robot"]["harness_config"],
            "skills_config": config["robot"].get(
                "skills_config", "experiments/main_table/config/skills_formal_snapshot.yaml"
            ),
            "device": args.device,
            "cache_temperature_zero_plans": bool(
                config["execution"]["cache_temperature_zero_plans_across_repetitions"]
            ),
            "plan_cache_path": str(worker_dir / "temperature_zero_plans.jsonl"),
            "render": bool(config["execution"]["render"]),
            "runtime_output_root": str(output_dir / "runtime"),
            "max_switch_latency_s": config["thresholds"]["max_switch_latency_s"],
            "persistent_fall_frames": config["thresholds"]["persistent_fall_frames"],
        }
        adapter.prepare(method_config)
        if isinstance(adapter, UnavailableBaselineMethod):
            probe = adapter.execute_prompt(tasks[0]["prompt"])
            status = {
                "method": args.method,
                "status": probe.termination_reason,
                "timestamp": dt.datetime.now().astimezone().isoformat(),
                "command": [sys.executable, *sys.argv],
                "blocking_reasons": probe.method_log["blocking_reasons"],
                "prompt_only_interface_valid": probe.prompt == tasks[0]["prompt"],
                "raw_trials_written": 0,
                "test_time_gradient_updates": 0,
            }
            write_json(worker_dir / "integration_status.json", status)
            stdout_path.write_text(json.dumps(status, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            print(json.dumps(status, indent=2))
            return 2

        evaluator = TrialEvaluator(
            max_switch_latency_s=config["thresholds"]["max_switch_latency_s"],
            target_sustain_s=config["thresholds"]["target_sustain_s"],
            persistent_fall_frames=config["thresholds"]["persistent_fall_frames"],
        )
        store_path = worker_dir / "raw_trials.jsonl"
        if store_path.exists() and not args.resume:
            raise RuntimeError(f"{store_path} exists; use --resume or a new worker-id")
        store = TrialStore(store_path)
        selected = list(selected_trials(
            tasks,
            seeds,
            args.method,
            num_shards=args.num_shards,
            shard_id=args.shard_id,
            max_tasks_per_length=args.max_canonical_tasks_per_length,
            smoke=args.smoke,
            limit=args.limit,
        ))
        completed_before = len(store.completed)
        attempted = written = skipped = 0
        try:
            for task, seed in selected:
                key = f"{args.method}|{task['task_id']}|{task['prompt_variant_id']}|{seed}"
                if key in store.completed:
                    skipped += 1
                    continue
                attempted += 1
                try:
                    adapter.reset(seed, None)
                    result = adapter.execute_prompt(task["prompt"])
                except Exception as exc:
                    result = failure_result(args.method, task["prompt"], exc)
                    (worker_dir / "stderr.log").parent.mkdir(parents=True, exist_ok=True)
                    with (worker_dir / "stderr.log").open("a", encoding="utf-8") as stream:
                        traceback.print_exc(file=stream)
                result.task_id = str(task["task_id"])
                append_jsonl(worker_dir / "method_events.jsonl", {
                    "trial_key": key,
                    "method_log": result.method_log,
                    "semantic_events": result.semantic_events,
                })
                append_jsonl(worker_dir / "runtime_events.jsonl", {
                    "trial_key": key,
                    "runtime_events": result.runtime_events,
                })
                record = evaluator.evaluate(
                    task,
                    result,
                    seed=seed,
                    worker_id=worker_id,
                    gpu_id=args.device,
                    shard_id=args.shard_id,
                )
                written += int(store.append(record))
        finally:
            close = getattr(adapter, "close", None)
            if callable(close):
                close()

        manifest = {
            "method": args.method,
            "worker_id": worker_id,
            "device": args.device,
            "num_shards": args.num_shards,
            "shard_id": args.shard_id,
            "max_parallel_workers": 1,
            "selected_trials": len(selected),
            "completed_before": completed_before,
            "attempted": attempted,
            "written": written,
            "skipped_resume": skipped,
            "completed_after": len(store.completed),
            "motion_library_expansion_preserved": True,
        }
        write_json(worker_dir / "worker_manifest.json", manifest)
        stdout_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(json.dumps(manifest, indent=2))
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
