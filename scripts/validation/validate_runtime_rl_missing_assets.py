"""Validate rl_rollout asset failures are reported before tracker execution."""
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        source_cfg = tmp_root / "rl_missing_probe.yaml"
        skills_cfg = tmp_root / "skills.yaml"
        sequence_cfg = tmp_root / "sequence.yaml"
        harness_cfg = tmp_root / "harness.yaml"

        source_cfg.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "mode": "real",
                    "output": {
                        "skill_name": "rl_missing_probe",
                        "library_root": "assets/actions/skills",
                    },
                    "policy": {
                        "path": "assets/trackers/gmt_g1/does_not_exist.pt",
                        "format": "torchscript",
                    },
                    "rollout": {
                        "method": "gmt_reference_tracking",
                        "simulator": "mujoco",
                        "model_path": "assets/robots/g1/g1.xml",
                        "robot": "g1",
                        "dof": 23,
                        "joint_order": "gmt_g1_23",
                        "fps": 50.0,
                        "control_dt": 0.02,
                        "duration_seconds": 2.0,
                        "reference_skill": "stable_stand_bridge",
                        "reference_mode": "hold_start_frame",
                        "termination": {"min_root_height": 0.20},
                        "initial_state": "stand_ready",
                    },
                    "recording": {
                        "qpos": True,
                        "qvel": True,
                        "root_quat_order": "xyzw",
                        "contacts": "simulator",
                    },
                    "role": {
                        "skill_type": "locomotion",
                        "recovery_tag": "normal",
                    },
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        skills_cfg.write_text(
            yaml.safe_dump(
                {
                    "version": 2,
                    "skills": {
                        "rl_missing_probe": {
                            "description": "missing asset probe",
                            "role": {"planner_visible": True, "skill_type": "locomotion", "recovery_tag": "normal"},
                            "sources": [{
                                "source_type": "rl",
                                "source_config": str(source_cfg),
                                "priority": 100,
                                "validation": {
                                    "runtime_generation": {"status": "passed"},
                                    "single_skill": {"status": "passed"},
                                    "stand_transition": {"status": "passed"},
                                },
                            }],
                            "execution": {"fps": 50.0, "default_start_frame": 0, "default_end_frame": None},
                        }
                    }
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        sequence_cfg.write_text(
            yaml.safe_dump(
                {
                    "task_id": "rl_missing_assets_probe",
                    "sequence": [{"skill": "rl_missing_probe"}],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        harness_cfg.write_text(
            yaml.safe_dump(
                {
                    "gmt": {
                        "root": "../Paper-Reproduction/GMT/humanoid-general-motion-tracking",
                        "robot": "g1",
                        "model_path": "assets/robots/g1/g1.xml",
                        "policy_path": "assets/trackers/gmt_g1/pretrained.pt",
                        "device": "auto",
                    },
                    "runtime": {
                        "output_root": "outputs",
                        "stop_on_failure": True,
                    },
                    "skill": {
                        "enabled": True,
                        "library_root": "assets/actions/skills",
                        "tracker_spec": "configs/trackers/gmt_g1.yaml",
                    },
                    "sequence": {"default_task": str(sequence_cfg)},
                    "reference_contract": {
                        "root_reference_mode": "absolute_root",
                        "reanchor_skill_clip": True,
                        "reanchor_yaw_only": True,
                    },
                    "runner_timing": {"reference_fps": 30.0},
                    "fall_detection": {
                        "enabled": True,
                        "min_root_height": 0.20,
                        "max_body_tilt": 120.0,
                    },
                    "execution_monitor": {"enabled": False},
                    "initial_stabilization": {"enabled": False},
                    "transition_planner": {"enabled": False},
                    "matching": {"mode": "pose_search", "search_window": 60},
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        result = subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "run_harness_sequence.py"),
                "--config",
                str(harness_cfg),
                "--sequence",
                str(sequence_cfg),
                "--skills",
                str(skills_cfg),
                "--transitions",
                "configs/transitions.yaml",
            ],
            cwd=str(REPO_ROOT),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        assert result.returncode != 0, result.stdout
        assert "trajectory generation failed" in result.stdout, result.stdout
        assert "missing RL rollout assets" in result.stdout, result.stdout
        print("runtime RL missing-asset failure OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
