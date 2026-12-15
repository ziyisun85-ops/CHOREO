"""Build auditable Table 1 baseline manifests from the pinned local sources."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

from acquire_official_baseline_assets import (
    RELEASES,
    UNIACT_DRIVE,
    destination,
    sha256,
    valid,
)


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "main_table" / "results"

BASELINES = {
    "textop": {
        "method": "textop",
        "official_paper": "https://arxiv.org/abs/2602.07439",
        "official_project_page": "https://text-op.github.io/",
        "official_repository": "https://github.com/TeleHuman/TextOp",
        "commit_sha": "ef6555fb174c9b5c44945a62c7ffc77b5ddbbf22",
        "release_keys": ["textop"],
        "license": "MIT (code); upstream datasets retain their licenses",
        "environment_name": "table1_textop (upstream additionally requires env_isaaclab)",
        "python_version": "not specified; upstream tested Ubuntu 20.04, ROS2 Foxy, RTX 4090",
        "required_dependencies": ["TextOpRobotMDAR/pyproject.toml", "TextOpTracker/pyproject.toml", "IsaacLab", "ROS2 Foxy"],
        "supported_embodiment": "Unitree G1 23-DoF",
        "native_input": "natural-language text",
        "native_output": "robot motion plus tracker commands",
        "control_frequency_hz": 50,
        "official_demo_command": "robotmdar --config-name=loop_dar ckpt.dar=logs/pretrained/checkpoint/ckpt_200000.pth guidance_scale=5.0",
        "unitree_g1_status": "native",
        "blocking_reasons": ["Upstream requires Ubuntu 20.04, ROS2 Foxy, IsaacLab, and two environments; host is Windows."],
    },
    "uniact": {
        "method": "uniact",
        "official_paper": "https://arxiv.org/abs/2512.24321",
        "official_project_page": "https://jnnan.github.io/uniact/",
        "official_repository": "https://github.com/jnnan/uniact-code",
        "commit_sha": "00bf400b236705f7bb3a1a6c65a9da69967dd3fb",
        "release_keys": [],
        "license": "No license file or license declaration found in official repository",
        "environment_name": "table1_uniact",
        "python_version": ">=3.11",
        "required_dependencies": ["requirements_qwen.txt", "requirements.txt", "CUDA/cuDNN", "MuJoCo"],
        "supported_embodiment": "Unitree G1",
        "native_input": "natural-language text via motion-generator server",
        "native_output": "decoded G1 motion and TorchScript tracker reference",
        "control_frequency_hz": 50,
        "official_demo_command": "python server.py",
        "unitree_g1_status": "native",
        "blocking_reasons": [
            "The official Google Drive motion-generator index requires model-00001-of-00002.safetensors and model-00002-of-00002.safetensors (7,509,245,952 bytes total), but neither shard is published.",
            "Official repository provides no license declaration.",
        ],
        "checkpoint_download_urls": ["https://drive.google.com/drive/folders/1sh1IQdIjvnxx2s2did0vvZVP9DuCpoGE?usp=sharing"],
    },
    "omg": {
        "method": "omg",
        "official_paper": "https://arxiv.org/abs/2606.10340",
        "official_project_page": "https://tsinghua-mars-lab.github.io/OMG/",
        "official_repository": "https://github.com/Tsinghua-MARS-Lab/OMG",
        "commit_sha": "61e196010b332acbace223b2c449e25f454ea0a3",
        "release_keys": ["omg", "omg_holomotion", "omg_t5"],
        "license": "MIT (OMG); CC-BY-NC-SA-4.0 (HoloMotion weights); Apache-2.0 (T5)",
        "environment_name": "WSL Ubuntu-22.04: ~/.local/share/humaskill-table1/envs/table1_omg",
        "python_version": "3.10",
        "required_dependencies": ["pyproject.toml[all]", "PyTorch 2.6.0 cu124", "TensorRT", "HoloMotion", "t5-base"],
        "supported_embodiment": "Unitree G1 through HoloMotion",
        "native_input": "text, audio, human reference, and mixed conditions",
        "native_output": "125-D reference motion; HoloMotion produces G1 execution",
        "control_frequency_hz": 50,
        "official_demo_command": "PYTHONPATH=src python -m omg.cli.pipeline.main --mode async --diffusion-onnx models/generation/onnx/50m/last_denoiser_step.onnx --holomotion-onnx models/holomotion/motion_tracking/model.onnx --seed-motion <seed.npz> --condition-sequence \"text: walk forward\" --num-frames 300 --output-root outputs_pipeline",
        "unitree_g1_status": "native through official HoloMotion dependency",
        "blocking_reasons": [],
    },
    "ardy": {
        "method": "ardy",
        "official_paper": "https://research.nvidia.com/labs/sil/projects/ardy/",
        "official_project_page": "https://research.nvidia.com/labs/sil/projects/ardy/",
        "official_repository": "https://github.com/nv-tlabs/ardy",
        "commit_sha": "693f74d13b3d04a0a22ce127ee79c929dd89756b",
        "release_keys": ["ardy"],
        "license": "Apache-2.0 (code); NVIDIA Open Model License (checkpoint)",
        "environment_name": "table1_ardy",
        "python_version": "3.11",
        "required_dependencies": ["PyTorch >=2.4 with matching CUDA", "pyproject.toml[all]", "CMake >=3.15", "C++17", "gated Meta-Llama-3-8B-Instruct"],
        "supported_embodiment": "Unitree G1",
        "native_input": "streaming natural-language text and optional kinematic constraints",
        "native_output": "G1 motion NPZ and MuJoCo qpos CSV",
        "control_frequency_hz": 25,
        "official_demo_command": "python scripts/generate.py \"A person walks in a circle.\" --model g1 --duration 5.0 --seed 0 --output table1_smoke",
        "unitree_g1_status": "native generation; paired with SONIC for Table 1 control",
        "blocking_reasons": [
            "Text encoder requires gated Meta-Llama-3-8B-Instruct and an HF token; no HF_TOKEN is configured.",
            "Upstream tested Ubuntu 22.04/RTX 4090 and reports about 14 GiB VRAM for default CUDA text encoding; host has 8 GiB.",
        ],
    },
    "sonic": {
        "method": "sonic",
        "official_paper": "https://arxiv.org/abs/2511.07820",
        "official_project_page": "https://nvlabs.github.io/GEAR-SONIC/",
        "official_repository": "https://github.com/NVlabs/GR00T-WholeBodyControl",
        "commit_sha": "4141c34280abb67c82e115342a8720f4a83d750d",
        "repository_archive_sha256": "4586d219a8f440a9240e50feab4981cce340aaf4f8707791fdbe0843ce2d6ab8",
        "release_keys": ["sonic"],
        "license": "Apache-2.0 (code); NVIDIA Open Model License (weights)",
        "environment_name": "external_baselines/sonic/.venv_sim",
        "python_version": "managed by official uv installer",
        "required_dependencies": ["install_scripts/install_mujoco_sim.sh", "MuJoCo", "Pinocchio", "Unitree SDK2", "C++ ONNX deployment"],
        "supported_embodiment": "Unitree G1",
        "native_input": "SMPL pose, G1 reference, or VR 3-point reference",
        "native_output": "whole-body G1 joint control",
        "control_frequency_hz": 50,
        "official_demo_command": "bash install_scripts/install_mujoco_sim.sh && (.venv_sim/bin/python gear_sonic/scripts/run_sim_loop.py & cd gear_sonic_deploy && bash deploy.sh sim)",
        "unitree_g1_status": "native tracker in fixed ARDY + SONIC setting",
        "blocking_reasons": [
            "The official MuJoCo simulator and G1 assets pass in isolated Ubuntu-22.04, but the Table 1 ARDY + SONIC pair cannot receive official ARDY references while its gated Llama text encoder is unavailable.",
            "The full C++ TensorRT controller was not executed independently because it cannot produce the language-conditioned pair without ARDY.",
        ],
    },
    "from_w1": {
        "method": "from_w1",
        "official_paper": "https://arxiv.org/abs/2601.12799",
        "official_project_page": "https://openmoss.github.io/FRoM-W1/",
        "official_repository": "https://github.com/OpenMOSS/FRoM-W1",
        "commit_sha": "457d84d44e638c1070473dd48cedde19752cad09",
        "release_keys": ["from_w1"],
        "license": "Apache-2.0 (code); Llama 3.1 license (model lineage); upstream body-model licenses",
        "environment_name": "fromw1",
        "python_version": "3.10",
        "required_dependencies": ["requirements.txt", "Meta-Llama-3.1-8B", "SMPL/SMPL-X/SMPL-H", "MANO", "H-GPT", "H-ACT"],
        "supported_embodiment": "Unitree G1 after SMPL-X retargeting",
        "native_input": "natural-language text",
        "native_output": "623-D whole-body human motion, retargeted G1 joints, H-ACT policy",
        "control_frequency_hz": None,
        "official_demo_command": "CUDA_VISIBLE_DEVICES=0 python -m scripts.demo --cfg_assets ./configs/assets.yaml --cfg configs/exp/1217_config_motionx_stage2_body_hands_llama_vqvae2kx1k_cotv3_t2mx.yaml --task t2m --example ./scripts/instructions.txt",
        "unitree_g1_status": "official retargeting and released G1 H-ACT student policy",
        "blocking_reasons": [
            "Requires gated Meta-Llama-3.1-8B and separately licensed SMPL/SMPL-X/SMPL-H/MANO assets; no HF_TOKEN or body-model credentials are configured.",
            "Released H-GPT++ plus Llama-3.1-8B does not fit the reserved 8 GiB GPU budget.",
            "The official demo also requires vectors_623 Mean.npy and Std.npy generated by the licensed dataset preparation flow; they are absent from the public model and dataset releases.",
        ],
    },
}

DEPENDENCY_FILES = {
    "textop": ["TextOpRobotMDAR/pyproject.toml", "TextOpTracker/pyproject.toml"],
    "uniact": ["requirements_qwen.txt", "requirements.txt"],
    "omg": ["pyproject.toml"],
    "ardy": ["pyproject.toml"],
    "sonic": ["install_scripts/install_mujoco_sim.sh", "gear_sonic/pyproject.toml"],
    "from_w1": ["requirements.txt"],
}

CAPABILITIES = {
    "textop": {
        "instruction_format": "free-form streaming text with on-the-fly updates",
        "single_action": True,
        "multi_action": True,
        "motion_representation": "short-horizon 23-DoF G1 kinematic trajectories",
        "native_tracker": "TextOp universal G1 tracking policy",
        "released_action_vocabulary": "open text; no finite vocabulary published",
        "released_maximum_sequence_length": "streaming; no fixed maximum published",
        "retarget_requirements": "release is already G1; training data were retargeted with GMR",
        "extra_tracker_requirements": "official TextOp tracker",
        "test_time_gradient_updates": 0,
    },
    "uniact": {
        "instruction_format": "text, music, trajectory, or human-motion stream",
        "single_action": True,
        "multi_action": True,
        "motion_representation": "FSQ motion tokens decoded to continuous G1 DoF values",
        "native_tracker": "released G1 TorchScript tracker",
        "released_action_vocabulary": "open multimodal input; no finite vocabulary published",
        "released_maximum_sequence_length": "causal streaming; no fixed maximum published",
        "retarget_requirements": "none for released G1 path",
        "extra_tracker_requirements": "official policy.pt and companion encoder",
        "test_time_gradient_updates": 0,
    },
    "omg": {
        "instruction_format": "condition-sequence chunks: text, audio, humanref, or compositions",
        "single_action": True,
        "multi_action": True,
        "motion_representation": "125-D normalized G1 reference trajectory",
        "native_tracker": "official HoloMotion G1 ONNX tracker",
        "released_action_vocabulary": "open conditions; no finite vocabulary published",
        "released_maximum_sequence_length": "chunk sequence; no fixed maximum published",
        "retarget_requirements": "none after OMG generation; HoloMotion maps references to execution",
        "extra_tracker_requirements": "HorizonRobotics HoloMotion weights",
        "test_time_gradient_updates": 0,
    },
    "ardy": {
        "instruction_format": "online free-form text plus optional sparse kinematic constraints",
        "single_action": True,
        "multi_action": True,
        "motion_representation": "explicit global root features plus latent body tokens",
        "native_tracker": None,
        "released_action_vocabulary": "open text; no finite vocabulary published",
        "released_maximum_sequence_length": "autoregressive streaming; Horizon8 predicts 8 frames per step",
        "retarget_requirements": "G1 checkpoint natively decodes G1 motion",
        "extra_tracker_requirements": "fixed SONIC controller for this Table 1 method",
        "test_time_gradient_updates": 0,
    },
    "sonic": {
        "instruction_format": "G1/SMPL/VR reference rather than language",
        "single_action": True,
        "multi_action": True,
        "motion_representation": "64-D universal motion tokens and G1 joint control",
        "native_tracker": "SONIC is the tracker",
        "released_action_vocabulary": "reference-conditioned; no action vocabulary",
        "released_maximum_sequence_length": "streaming",
        "retarget_requirements": "ARDY supplies native G1 references",
        "extra_tracker_requirements": "none",
        "test_time_gradient_updates": 0,
    },
    "from_w1": {
        "instruction_format": "free-form natural-language instruction",
        "single_action": True,
        "multi_action": None,
        "motion_representation": "623-D SMPL-X whole-body motion",
        "native_tracker": "released H-ACT G1 student policy",
        "released_action_vocabulary": "open text; no finite vocabulary published",
        "released_maximum_sequence_length": "not specified in release",
        "retarget_requirements": "official SMPL-X-to-G1 retargeter with SMPL/MANO assets",
        "extra_tracker_requirements": "official H-ACT G1 policy",
        "test_time_gradient_updates": 0,
    },
}

ENVIRONMENTS = {
    "textop": {"upstream_os": "Ubuntu 20.04", "pytorch": "two upstream environments", "cuda": "RTX 4090-tested", "simulator": "IsaacLab and Unitree MuJoCo", "system_packages": ["ROS2 Foxy"], "lock_source": ["TextOpRobotMDAR/pyproject.toml", "TextOpTracker/pyproject.toml"], "gpu_requirement": "1x RTX 4090 documented"},
    "uniact": {"upstream_os": "Ubuntu 22.04 WSL2", "python": "3.11.15", "pytorch": "2.8.0+cu128", "cuda": "available in isolated environment", "simulator": "MuJoCo 3.3.7 Unitree G1", "system_packages": [], "lock_source": ["requirements_qwen.txt", "requirements.txt"], "gpu_requirement": "not published"},
    "omg": {"upstream_os": "CUDA-capable Linux", "pytorch": "2.6.0 cu124", "cuda": "12.4 wheel; TensorRT export/runtime", "simulator": "MuJoCo plus HoloMotion", "system_packages": ["uv"], "lock_source": ["pyproject.toml"], "gpu_requirement": "CUDA GPU required; exact minimum not published"},
    "ardy": {"upstream_os": "Ubuntu 22.04", "pytorch": ">=2.4; example cu126", "cuda": "matching PyTorch CUDA", "simulator": "MuJoCo CSV playback", "system_packages": ["CMake >=3.15", "C++17 compiler"], "lock_source": ["pyproject.toml"], "gpu_requirement": "RTX 4090 tested; default text encoder about 14 GiB VRAM"},
    "sonic": {"upstream_os": "Linux/bash", "pytorch": "IsaacLab only for Python training/eval", "cuda": "TensorRT/CUDA C++ deploy", "simulator": "MuJoCo .venv_sim", "system_packages": ["uv", "C++ deploy toolchain", "Unitree SDK2", "Pinocchio"], "lock_source": ["install_scripts/install_mujoco_sim.sh", "gear_sonic/pyproject.toml"], "gpu_requirement": "CUDA/TensorRT deployment; exact minimum not published"},
    "from_w1": {"upstream_os": "Linux-oriented CUDA scripts", "pytorch": "requirements.txt", "cuda": "CUDA_VISIBLE_DEVICES interface", "simulator": "H-ACT/RoboJuDo G1", "system_packages": ["SMPL-family and MANO assets"], "lock_source": ["requirements.txt"], "gpu_requirement": "Llama-3.1-8B plus H-GPT++; exceeds reserved 8 GiB"},
}


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_clean(method: str) -> bool | None:
    if method == "sonic":
        return None
    result = subprocess.run(
        ["git", "-C", str(ROOT / "external_baselines" / method), "status", "--porcelain", "--untracked-files=no"],
        capture_output=True,
        text=True,
        check=True,
    )
    return not result.stdout.strip()


def release_files(method: str, keys: list[str]) -> tuple[list[str], dict[str, str], list[str], bool]:
    paths: list[str] = []
    hashes: dict[str, str] = {}
    urls: list[str] = []
    ready = True
    for key in keys:
        kind, repo, revision, files = RELEASES[key]
        prefix = "datasets/" if kind == "dataset" else ""
        for name, size, expected_hash in files:
            path = destination(key, name)
            rel = str(path.relative_to(ROOT)).replace("\\", "/")
            urls.append(f"https://huggingface.co/{prefix}{repo}/resolve/{revision}/{name}")
            if valid(path, size, expected_hash):
                paths.append(rel)
                hashes[rel] = sha256(path)
            else:
                ready = False
    return paths, hashes, urls, ready


def uniact_files() -> tuple[list[str], dict[str, str], bool]:
    paths: list[str] = []
    hashes: dict[str, str] = {}
    ready = True
    for name, _, size in UNIACT_DRIVE:
        path = destination("uniact", name)
        if path.is_file() and path.stat().st_size > 0 and (
            size is None or path.stat().st_size == size
        ):
            relative = str(path.relative_to(ROOT)).replace("\\", "/")
            paths.append(relative)
            hashes[relative] = sha256(path)
        else:
            ready = False
    return paths, hashes, ready


def main() -> None:
    manifest_dir = RESULTS / "baseline_manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    env_dir = ROOT / "external_baselines" / "environments"
    demo_path = RESULTS / "official_demo_attempts.json"
    demos = {item["method"]: item for item in json.loads(demo_path.read_text(encoding="utf-8"))} if demo_path.exists() else {}
    readiness: dict[str, object] = {}
    for method, facts in BASELINES.items():
        manifest = dict(facts)
        keys = manifest.pop("release_keys")
        paths, hashes, urls, checkpoint_ready = release_files(method, keys)
        if method == "uniact":
            paths, hashes, published_ready = uniact_files()
            index = json.loads(
                (ROOT / "external_baselines/uniact/checkpoints/motion-genorator/model.safetensors.index.json").read_text()
            )
            missing = {
                name for name in index["weight_map"].values()
                if not (ROOT / "external_baselines/uniact/checkpoints/motion-genorator" / name).is_file()
            }
            checkpoint_ready = published_ready and not missing
        manifest.setdefault("checkpoint_download_urls", urls)
        manifest["checkpoint_repository_revisions"] = {
            RELEASES[key][1]: RELEASES[key][2] for key in keys
        }
        manifest["checkpoint_paths"] = paths
        manifest["checkpoint_hashes"] = hashes
        manifest["repository_verification_evidence"] = [
            manifest["official_project_page"],
            manifest["official_repository"],
            manifest["official_paper"],
        ]
        manifest["local_path"] = str(ROOT / "external_baselines" / method)
        manifest["repository_clean_tracked_files"] = git_clean(method)
        manifest["dependency_file_hashes"] = {
            name: file_hash(ROOT / "external_baselines" / method / name)
            for name in DEPENDENCY_FILES[method]
        }
        manifest["capability_audit"] = CAPABILITIES[method]
        manifest["environment_details"] = {
            "local_host_os": "Windows",
            **ENVIRONMENTS[method],
        }
        provision_path = env_dir / method / "provision_status.json"
        provision = (
            json.loads(provision_path.read_text(encoding="utf-8"))
            if provision_path.exists()
            else None
        )
        environment_ready = bool(provision and provision.get("status") == "ready")
        manifest["environment_created"] = environment_ready
        manifest["environment_status"] = "ready" if environment_ready else "integration_blocked_before_install"
        manifest["environment_provision"] = provision
        demo = demos.get(method)
        manifest["official_demo_status"] = "verified" if demo and demo["status"] == "verified" else (
            "attempted_integration_blocked" if demo else "attempt_pending"
        )
        manifest["official_demo_attempt"] = demo
        adapter_path = RESULTS / f"{method}_adapter_validation.json"
        adapter_validation = (
            json.loads(adapter_path.read_text(encoding="utf-8"))
            if adapter_path.is_file()
            else None
        )
        manifest["adapter_status"] = (
            "verified"
            if adapter_validation and adapter_validation.get("status") == "passed"
            else "pending"
        )
        manifest["adapter_validation"] = adapter_validation
        states = ["source_verified", "repository_downloaded"]
        if environment_ready:
            states.append("environment_ready")
        if checkpoint_ready and (keys or method == "uniact"):
            states.append("checkpoint_ready")
        if demo and demo["status"] == "verified":
            states.append("official_demo_verified")
        else:
            states.append("integration_blocked")
        if manifest["adapter_status"] == "verified":
            states.append("adapter_smoke_verified")
        manifest["readiness_states"] = states
        (manifest_dir / f"{method}.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        method_env = env_dir / method
        method_env.mkdir(parents=True, exist_ok=True)
        (method_env / "environment.json").write_text(
            json.dumps(
                {
                    "method": method,
                    "name": manifest["environment_name"],
                    "python": manifest["python_version"],
                    "created": environment_ready,
                    "status": manifest["environment_status"],
                    "required_dependencies": manifest["required_dependencies"],
                    "details": manifest["environment_details"],
                    "dependency_file_hashes": manifest["dependency_file_hashes"],
                    "blocking_reasons": manifest["blocking_reasons"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        readiness[method] = {
            "states": states,
            "checkpoint_files_ready": len(paths),
            "checkpoint_files_expected": (
                len(UNIACT_DRIVE) + 2
                if method == "uniact"
                else sum(len(RELEASES[key][3]) for key in keys)
            ),
            "official_demo_status": manifest["official_demo_status"],
            "official_demo_attempt": demo,
            "adapter_status": manifest["adapter_status"],
            "adapter_validation": adapter_validation,
            "blocking_reasons": manifest["blocking_reasons"],
        }
    (RESULTS / "baseline_readiness.json").write_text(json.dumps(readiness, indent=2) + "\n", encoding="utf-8")
    assert set(readiness) == set(BASELINES)
    assert all(len(item["states"]) >= 2 for item in readiness.values())
    print(json.dumps({method: data["states"] for method, data in readiness.items()}, indent=2))


if __name__ == "__main__":
    main()
