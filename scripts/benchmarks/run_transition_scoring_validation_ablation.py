#!/usr/bin/env python3
"""Run the authorized scoring/validation ablation arms strictly serially."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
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
SMOKE_TASK_IDS = ("sequence_2_001_v0", "sequence_8_000_v0")


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def command_output(command: list[str]) -> dict[str, Any]:
    try:
        result = subprocess.run(
            command,
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        return {
            "command": command,
            "returncode": result.returncode,
            "stdout": result.stdout,
            "stderr": result.stderr,
        }
    except OSError as exc:
        return {
            "command": command,
            "returncode": None,
            "stdout": "",
            "stderr": f"{type(exc).__name__}: {exc}",
        }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def working_tree_inventory() -> list[dict[str, Any]]:
    result = subprocess.run(
        ["git", "ls-files", "-m", "-d", "-o", "--exclude-standard", "-z"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    )
    inventory = []
    for raw in result.stdout.split(b"\0"):
        if not raw:
            continue
        relative = raw.decode("utf-8", errors="surrogateescape")
        path = ROOT / relative
        inventory.append(
            {
                "path": relative,
                "exists": path.exists(),
                "is_file": path.is_file(),
                "size": path.stat().st_size if path.is_file() else None,
                "sha256": sha256(path) if path.is_file() else None,
            }
        )
    return inventory


def save_provenance(run_root: Path, phase: str, python: Path) -> None:
    output = run_root / "provenance" / phase
    output.mkdir(parents=True, exist_ok=True)
    commands = {
        "git_head": ["git", "rev-parse", "HEAD"],
        "git_status": ["git", "status", "--short", "--branch"],
        "git_diff": ["git", "diff", "--binary"],
        "git_diff_cached": ["git", "diff", "--cached", "--binary"],
        "python_version": [str(python), "--version"],
        "pip_freeze": [str(python), "-m", "pip", "freeze"],
        "lscpu": ["lscpu"],
        "nvidia_smi": ["nvidia-smi"],
        "memory": ["free", "-h"],
        "disk": ["df", "-h", str(run_root), str(ROOT)],
    }
    evidence = {name: command_output(command) for name, command in commands.items()}
    for name, result in evidence.items():
        (output / f"{name}.stdout.txt").write_text(
            str(result["stdout"]), encoding="utf-8"
        )
        (output / f"{name}.stderr.txt").write_text(
            str(result["stderr"]), encoding="utf-8"
        )
    write_json(output / "commands.json", evidence)
    write_json(output / "working_tree_inventory.json", working_tree_inventory())
    write_json(
        output / "environment.json",
        {
            "captured_at": dt.datetime.now().astimezone().isoformat(),
            "cwd": str(ROOT),
            "python": str(python),
            "python_runtime": sys.version,
            "platform": platform.platform(),
            "hostname": platform.node(),
            "phase": phase,
            "protocol": PROTOCOL,
        },
    )
    copies = output / "config_copies"
    copies.mkdir(parents=True, exist_ok=True)
    for path in [
        ROOT / "agent.md",
        ROOT / "experiments/transition/config/final_93p8_v1.yaml",
        MANIFEST,
        ROOT / "experiments/main_table/config/skills_formal_snapshot.yaml",
        ROOT / "configs/harness.yaml",
        ROOT / "configs/transitions.yaml",
        ROOT / "configs/trackers/gmt_g1.yaml",
        *[CONFIG_DIR / f"{variant}.yaml" for variant in VARIANTS],
    ]:
        shutil.copy2(path, copies / path.name)


def copy_stream(
    source: Any,
    destination: Any,
    terminal: Any,
    prefix: str,
) -> None:
    for line in iter(source.readline, ""):
        destination.write(line)
        destination.flush()
        terminal.write(f"[{prefix}] {line}")
        terminal.flush()
    source.close()


def run_logged(
    command: list[str],
    stdout_path: Path,
    stderr_path: Path,
    env: dict[str, str] | None = None,
) -> int:
    stdout_path.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps({"event": "command_start", "command": command}), flush=True)
    with stdout_path.open("a", encoding="utf-8") as stdout_log, stderr_path.open(
        "a", encoding="utf-8"
    ) as stderr_log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        stdout_thread = threading.Thread(
            target=copy_stream,
            args=(process.stdout, stdout_log, sys.stdout, stdout_path.stem),
            daemon=True,
        )
        stderr_thread = threading.Thread(
            target=copy_stream,
            args=(process.stderr, stderr_log, sys.stderr, stderr_path.stem),
            daemon=True,
        )
        stdout_thread.start()
        stderr_thread.start()
        returncode = process.wait()
        stdout_thread.join()
        stderr_thread.join()
    print(
        json.dumps(
            {"event": "command_end", "returncode": returncode, "command": command}
        ),
        flush=True,
    )
    return returncode


def variant_command(
    python: Path,
    run_root: Path,
    phase: str,
    variant: str,
    device: str,
    experimental_cuda: bool,
    resume: bool,
) -> list[str]:
    command = [
        str(python),
        "experiments/transition/run.py",
        "--methods",
        "choreo",
        "--device",
        device,
        "--protocol",
        PROTOCOL,
        "--ablation-config",
        str((CONFIG_DIR / f"{variant}.yaml").relative_to(ROOT)),
        "--task-manifest",
        str(MANIFEST.relative_to(ROOT)),
    ]
    if experimental_cuda:
        command.append("--experimental-cuda-ablation")
    if phase == "smoke":
        for task_id in SMOKE_TASK_IDS:
            command.extend(["--task-id", task_id])
    command.extend(
        [
            "--output-dir",
            str(run_root / phase / variant),
            "--resume" if resume else "--no-resume",
        ]
    )
    return command


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("smoke", "full"), required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--devices",
        nargs="+",
        default=["cpu"],
        help="One shared serial device, or one device per variant with --parallel.",
    )
    parser.add_argument("--parallel", action="store_true")
    parser.add_argument("--cpu-threads", type=int)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    python = args.python.resolve()
    if not python.is_file():
        raise SystemExit(f"runtime Python does not exist: {python}")
    if args.parallel:
        if len(args.devices) != len(VARIANTS):
            raise SystemExit("--parallel requires exactly one --devices value per variant")
        device_by_variant = dict(zip(VARIANTS, args.devices))
    else:
        if len(args.devices) != 1:
            raise SystemExit("serial execution requires exactly one --devices value")
        device_by_variant = {variant: args.devices[0] for variant in VARIANTS}
    cuda_mode = all(str(device).startswith("cuda:") for device in args.devices)
    cpu_mode = all(str(device) == "cpu" for device in args.devices)
    if not (cuda_mode or cpu_mode):
        raise SystemExit("devices must be uniformly CPU or indexed CUDA devices")
    if cuda_mode and not args.parallel:
        raise SystemExit("CUDA acceleration requires --parallel")
    if args.cpu_threads is not None and args.cpu_threads < 1:
        raise SystemExit("--cpu-threads must be positive")
    if args.phase == "full":
        smoke_validation = run_root / "smoke/results/validation.json"
        if not smoke_validation.is_file():
            raise SystemExit("full phase requires completed smoke validation")
        if json.loads(smoke_validation.read_text(encoding="utf-8")).get("status") != "passed":
            raise SystemExit("full phase requires passed smoke validation")

    run_root.mkdir(parents=True, exist_ok=True)
    save_provenance(run_root, args.phase, python)
    logs = run_root / "logs" / args.phase
    commands = {
        variant: variant_command(
            python,
            run_root,
            args.phase,
            variant,
            device_by_variant[variant],
            cuda_mode,
            args.resume,
        )
        for variant in VARIANTS
    }
    write_json(run_root / "provenance" / args.phase / "run_commands.json", commands)
    write_json(
        run_root / "provenance" / args.phase / "launch_config.json",
        {
            "parallel": bool(args.parallel),
            "device_by_variant": device_by_variant,
            "execution_mode": "cuda" if cuda_mode else "cpu",
            "cpu_threads": args.cpu_threads,
        },
    )
    write_json(
        run_root / f"{args.phase}_status.json",
        {
            "status": "running",
            "phase": args.phase,
            "started_at": dt.datetime.now().astimezone().isoformat(),
            "variants": list(VARIANTS),
            "parallel": bool(args.parallel),
            "device_by_variant": device_by_variant,
            "cpu_threads": args.cpu_threads,
        },
    )
    worker_env = os.environ.copy()
    if args.cpu_threads is not None:
        for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            worker_env[name] = str(args.cpu_threads)
    returncodes: dict[str, int] = {}
    if args.parallel:
        with ThreadPoolExecutor(max_workers=len(commands)) as executor:
            futures = {
                executor.submit(
                    run_logged,
                    command,
                    logs / f"{variant}.stdout.log",
                    logs / f"{variant}.stderr.log",
                    worker_env,
                ): variant
                for variant, command in commands.items()
            }
            for future in as_completed(futures):
                returncodes[futures[future]] = future.result()
    else:
        for variant, command in commands.items():
            returncodes[variant] = run_logged(
                command,
                logs / f"{variant}.stdout.log",
                logs / f"{variant}.stderr.log",
                worker_env,
            )
            if returncodes[variant] != 0:
                break
    completed = [variant for variant in VARIANTS if returncodes.get(variant) == 0]
    failed = {
        variant: code for variant, code in returncodes.items() if code != 0
    }
    if failed:
        write_json(
            run_root / f"{args.phase}_status.json",
            {
                "status": "failed",
                "phase": args.phase,
                "failed_variants": failed,
                "completed_variants": completed,
                "updated_at": dt.datetime.now().astimezone().isoformat(),
            },
        )
        return next(iter(failed.values()))

    validator = [
        str(python),
        "scripts/benchmarks/validate_transition_scoring_validation_ablation.py",
        "--run-root",
        str(run_root),
        "--phase",
        args.phase,
        "--execution-mode",
        "cuda" if cuda_mode else "cpu",
    ]
    returncode = run_logged(
        validator,
        logs / "validation.stdout.log",
        logs / "validation.stderr.log",
    )
    write_json(
        run_root / f"{args.phase}_status.json",
        {
            "status": "complete" if returncode == 0 else "validation_failed",
            "phase": args.phase,
            "completed_variants": completed,
            "validation_returncode": returncode,
            "completed_at": dt.datetime.now().astimezone().isoformat(),
        },
    )
    return returncode


if __name__ == "__main__":
    raise SystemExit(main())
