"""Provision one official baseline environment in WSL, never in parallel."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import shlex
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
WSL_ROOT = "/mnt/g/Code/Python/HumaSkill"
UV = """
if ! command -v uv >/dev/null; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
"""
PLANS = {
    "textop": {
        "distro": "Ubuntu-20.04",
        "envs": ["table1_textop_mdar", "table1_textop_tracker"],
        "prerequisites": ["ROS2 Foxy", "IsaacLab", "python3-venv"],
        "command": f"""
set -euo pipefail
python3 -m venv "$HOME/.local/share/humaskill-table1/envs/table1_textop_mdar"
source "$HOME/.local/share/humaskill-table1/envs/table1_textop_mdar/bin/activate"
python -m pip install --upgrade pip
python -m pip install -e "{WSL_ROOT}/external_baselines/textop/TextOpRobotMDAR"
deactivate
python3 -m venv "$HOME/.local/share/humaskill-table1/envs/table1_textop_tracker"
source "$HOME/.local/share/humaskill-table1/envs/table1_textop_tracker/bin/activate"
python -m pip install --upgrade pip
python -m pip install -e "{WSL_ROOT}/external_baselines/textop/TextOpTracker/source/textop_tracker"
python -c "import textop_tracker"
""",
    },
    "uniact": {
        "distro": "Ubuntu-22.04",
        "envs": ["table1_uniact"],
        "prerequisites": ["official motion-generator", "decoder.pt", "policy.pt"],
        "command": f"""
set -euo pipefail
{UV}
if [ ! -f "$HOME/.local/share/humaskill-table1/envs/table1_uniact/pyvenv.cfg" ]; then
  uv venv --python 3.11 "$HOME/.local/share/humaskill-table1/envs/table1_uniact"
fi
source "$HOME/.local/share/humaskill-table1/envs/table1_uniact/bin/activate"
uv pip install -r "{WSL_ROOT}/external_baselines/uniact/requirements_qwen.txt"
python -c "import torch, mujoco; print(torch.__version__, torch.cuda.is_available())"
""",
    },
    "omg": {
        "distro": "Ubuntu-22.04",
        "envs": ["table1_omg"],
        "prerequisites": ["HoloMotion G1 ONNX checkpoint", "t5-base"],
        "command": f"""
set -euo pipefail
{UV}
if [ ! -f "$HOME/.local/share/humaskill-table1/envs/table1_omg/pyvenv.cfg" ]; then
  uv venv --python 3.10 "$HOME/.local/share/humaskill-table1/envs/table1_omg"
fi
source "$HOME/.local/share/humaskill-table1/envs/table1_omg/bin/activate"
uv pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
uv pip install -e "{WSL_ROOT}/external_baselines/omg[all]"
python -c "import torch, omg; print(torch.__version__, torch.cuda.is_available())"
""",
    },
    "ardy": {
        "distro": "Ubuntu-22.04",
        "envs": ["table1_ardy"],
        "prerequisites": ["Meta-Llama-3-8B-Instruct access", "ARDY checkpoints"],
        "command": f"""
set -euo pipefail
{UV}
uv venv --python 3.11 "$HOME/.local/share/humaskill-table1/envs/table1_ardy"
source "$HOME/.local/share/humaskill-table1/envs/table1_ardy/bin/activate"
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
uv pip install -e "{WSL_ROOT}/external_baselines/ardy[demo]"
TEXT_ENCODER_DEVICE=cpu python -c "import ardy, torch; print(torch.__version__)"
""",
    },
    "sonic": {
        "distro": "Ubuntu-22.04",
        "envs": ["table1_sonic:.venv_sim"],
        "prerequisites": ["unzip"],
        "command": f"""
set -euo pipefail
if [ ! -d "/home/winersun/.local/share/humaskill-table1/src/GR00T-WholeBodyControl-4141c34280abb67c82e115342a8720f4a83d750d" ]; then
  # ponytail: local WSL user path; derive it only if this host becomes multi-user.
  mkdir -p "/home/winersun/.local/share/humaskill-table1/src"
  unzip -qo "{WSL_ROOT}/external_baselines/downloads/sonic_4141c34280abb67c82e115342a8720f4a83d750d.zip" -d "/home/winersun/.local/share/humaskill-table1/src"
fi
cd "/home/winersun/.local/share/humaskill-table1/src/GR00T-WholeBodyControl-4141c34280abb67c82e115342a8720f4a83d750d"
if [ ! -x .venv_sim/bin/python ] || ! .venv_sim/bin/python -c "import gear_sonic, mujoco"; then
  bash install_scripts/install_mujoco_sim.sh
fi
source .venv_sim/bin/activate
python -c "import gear_sonic, mujoco; print('sonic environment ready')"
""",
    },
    "from_w1": {
        "distro": "Ubuntu-22.04",
        "envs": ["table1_from_w1"],
        "prerequisites": [
            "Meta-Llama-3.1-8B access",
            "SMPL/SMPL-X/SMPL-H/MANO licenses",
            "FRoM-W1 checkpoints",
        ],
        "command": f"""
set -euo pipefail
{UV}
if [ ! -x "/home/winersun/.local/share/humaskill-table1/envs/table1_from_w1/bin/python" ]; then
  uv venv --python 3.10 "/home/winersun/.local/share/humaskill-table1/envs/table1_from_w1"
fi
source "/home/winersun/.local/share/humaskill-table1/envs/table1_from_w1/bin/activate"
uv pip install pip setuptools wheel
uv pip install chumpy==0.70 --no-build-isolation
uv pip install -r "{WSL_ROOT}/external_baselines/from_w1/requirements.txt"
python -c "import torch, smplx, mujoco; print(torch.__version__, torch.cuda.is_available())"
""",
    },
}


def formal_incomplete() -> tuple[bool, int, int]:
    status_path = ROOT / "experiments/main_table/results/formal_execution_status.json"
    raw_path = ROOT / "experiments/main_table/outputs/choreo/workers/formal-s000/raw_trials.jsonl"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    completed = sum(1 for line in raw_path.open(encoding="utf-8") if line.strip())
    expected = int(status["expected_trials"])
    return completed < expected, completed, expected


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=PLANS)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--allow-choreo-running", action="store_true")
    parser.add_argument("--wsl-proxy")
    args = parser.parse_args()

    assert all((ROOT / "external_baselines" / name).is_dir() for name in PLANS)
    if args.check:
        print(json.dumps({"status": "passed", "methods": PLANS}, indent=2))
        return 0
    if not args.method:
        parser.error("--method is required unless --check is used")
    plan = PLANS[args.method]
    if not args.execute:
        print(json.dumps({"method": args.method, **plan}, indent=2))
        return 0

    incomplete, completed, expected = formal_incomplete()
    if incomplete and not args.allow_choreo_running:
        raise SystemExit(
            f"CHOREO formal run is {completed}/{expected}; baseline provisioning stays serial"
        )

    log_dir = ROOT / "experiments/main_table/logs/baseline_environments" / args.method
    log_dir.mkdir(parents=True, exist_ok=True)
    shell_command = plan["command"]
    if args.wsl_proxy:
        proxy = shlex.quote(args.wsl_proxy)
        shell_command = f"export HTTP_PROXY={proxy} HTTPS_PROXY={proxy} ALL_PROXY={proxy}\n{shell_command}"
    command = ["wsl.exe", "-d", plan["distro"], "--", "bash", "-lc", shell_command]
    started = dt.datetime.now().astimezone().isoformat()
    stdout_path = log_dir / "stdout.log"
    stderr_path = log_dir / "stderr.log"
    with stdout_path.open("w", encoding="utf-8") as stdout, stderr_path.open(
        "w", encoding="utf-8"
    ) as stderr:
        process = subprocess.run(command, cwd=ROOT, stdout=stdout, stderr=stderr, text=True)
    status = {
        "method": args.method,
        "status": "ready" if process.returncode == 0 else "failed",
        "distro": plan["distro"],
        "environments": plan["envs"],
        "prerequisites": plan["prerequisites"],
        "command": command,
        "choreo_completed_at_start": completed,
        "choreo_expected": expected,
        "allowed_while_choreo_running": args.allow_choreo_running,
        "wsl_proxy": args.wsl_proxy,
        "stdout": str(stdout_path.relative_to(ROOT)),
        "stderr": str(stderr_path.relative_to(ROOT)),
        "exit_code": process.returncode,
        "started_at": started,
        "finished_at": dt.datetime.now().astimezone().isoformat(),
    }
    status_path = ROOT / "external_baselines/environments" / args.method / "provision_status.json"
    status_path.write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(status, indent=2))
    return process.returncode


if __name__ == "__main__":
    raise SystemExit(main())
