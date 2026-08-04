"""Attempt each upstream minimal demo and retain failure evidence."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
LOGS = ROOT / "experiments" / "main_table" / "logs" / "official_demos"

DEMOS = {
    "textop": {
        "cwd": "external_baselines/textop/TextOpRobotMDAR",
        "command": ["robotmdar", "--config-name=loop_dar", "ckpt.dar=logs/pretrained/checkpoint/ckpt_200000.pth", "guidance_scale=5.0"],
    },
    "uniact": {
        "cwd": "external_baselines/uniact",
        "command": [sys.executable, "server.py"],
    },
    "omg": {
        "cwd": "external_baselines/omg",
        "pythonpath": "src",
        "command": [
            sys.executable,
            "-m",
            "omg.cli.pipeline.main",
            "--mode",
            "async",
            "--diffusion-onnx",
            "models/generation/onnx/50m/last_denoiser_step.onnx",
            "--holomotion-onnx",
            "models/holomotion/motion_tracking/model.onnx",
            "--seed-motion",
            "assets/demo/seed_motion.npz",
            "--condition-sequence",
            "text: walk forward",
            "--num-frames",
            "300",
            "--output-root",
            "outputs_pipeline/table1_smoke",
        ],
    },
    "ardy": {
        "cwd": "external_baselines/ardy",
        "command": [sys.executable, "scripts/generate.py", "A person walks in a circle.", "--model", "g1", "--duration", "5.0", "--seed", "0", "--output", "table1_smoke"],
    },
    "sonic": {
        "cwd": "external_baselines/sonic/gear_sonic_deploy",
        "command": ["bash", "deploy.sh", "sim"],
    },
    "from_w1": {
        "cwd": "external_baselines/from_w1/H-GPT",
        "command": [
            sys.executable,
            "-m",
            "scripts.demo",
            "--cfg_assets",
            "./configs/assets.yaml",
            "--cfg",
            "configs/exp/1217_config_motionx_stage2_body_hands_llama_vqvae2kx1k_cotv3_t2mx.yaml",
            "--task",
            "t2m",
            "--example",
            "./scripts/instructions.txt",
        ],
    },
}


def gpu_used() -> int | None:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
        )
    except OSError:
        return None
    try:
        return int(result.stdout.splitlines()[0].strip())
    except (IndexError, ValueError):
        return None


def run(method: str, spec: dict[str, object]) -> dict[str, object]:
    cwd = ROOT / str(spec["cwd"])
    command = list(spec["command"])
    env = os.environ.copy()
    if "pythonpath" in spec:
        env["PYTHONPATH"] = str(cwd / str(spec["pythonpath"]))
    out_path = LOGS / f"{method}.stdout.log"
    err_path = LOGS / f"{method}.stderr.log"
    start = time.monotonic()
    before = gpu_used()
    peak = before
    try:
        with out_path.open("w", encoding="utf-8") as stdout, err_path.open("w", encoding="utf-8") as stderr:
            process = subprocess.Popen(command, cwd=cwd, env=env, stdout=stdout, stderr=stderr, text=True)
            while process.poll() is None and time.monotonic() - start < 30:
                current = gpu_used()
                peak = max(value for value in (peak, current) if value is not None) if peak is not None or current is not None else None
                time.sleep(0.25)
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(5)
                except subprocess.TimeoutExpired:
                    process.kill()
            exit_code = process.returncode
            timed_out = time.monotonic() - start >= 30
    except Exception as error:
        out_path.write_text("", encoding="utf-8")
        err_path.write_text(repr(error) + "\n", encoding="utf-8")
        exit_code = None
        timed_out = False
    after = gpu_used()
    return {
        "method": method,
        "command": command,
        "working_directory": str(cwd),
        "environment": sys.executable,
        "exit_code": exit_code,
        "timed_out": timed_out,
        "runtime_seconds": round(time.monotonic() - start, 3),
        "gpu_memory_before_mib": before,
        "gpu_memory_peak_mib": peak,
        "gpu_memory_after_mib": after,
        "stdout": str(out_path.relative_to(ROOT)).replace("\\", "/"),
        "stderr": str(err_path.relative_to(ROOT)).replace("\\", "/"),
        "generated_outputs": [],
        "status": "verified" if exit_code == 0 and not timed_out else "blocked",
    }


def main() -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    results = [run(method, spec) for method, spec in DEMOS.items()]
    output = ROOT / "experiments" / "main_table" / "results" / "official_demo_attempts.json"
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    assert len(results) == 6
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
