"""Validate runtime-time RL trajectory generation before tracker execution.

Uses a scratch rl_rollout config that points at the existing GMT rollout path,
but does not pre-export a library entry. The harness must generate a temporary
Skill under the task output directory and then execute it through the
normal reference -> tracker path.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_run_dir(task_id: str) -> Path:
    legacy = REPO_ROOT / "outputs" / task_id
    if (legacy / "run_summary.json").is_file():
        return legacy
    matches = []
    for manifest_path in (REPO_ROOT / "outputs").glob("*/trial_manifest.json"):
        manifest = _load_json(manifest_path)
        if manifest.get("task_id") == task_id and (manifest_path.parent / "run_summary.json").is_file():
            matches.append(manifest_path.parent)
    if len(matches) != 1:
        raise AssertionError(f"expected one runtime directory for {task_id}, found {matches}")
    return matches[0]


def main() -> int:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_root = Path(tmp)
        source_cfg = tmp_root / "rl_runtime_probe.yaml"
        skills_cfg = tmp_root / "skills.yaml"
        sequence_cfg = tmp_root / "sequence.yaml"
        harness_cfg = tmp_root / "harness.yaml"
        main_skills = yaml.safe_load((REPO_ROOT / "configs" / "skills.yaml").read_text(encoding="utf-8"))
        stand_spec = main_skills["skills"]["stable_stand_bridge"]

        source_cfg.write_text(
            yaml.safe_dump(
                {
                    "schema_version": 1,
                    "mode": "real",
                    "output": {
                        "skill_name": "rl_runtime_probe",
                        "library_root": "assets/actions/skills",
                    },
                    "policy": {
                        "path": "assets/trackers/gmt_g1/pretrained.pt",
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
                        "action_ramp_frames": 15,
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
                        "skill_type": "stabilization",
                        "recovery_tag": "safe_reentry",
                        "target_safe_state": "stand_ready",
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
                        "rl_runtime_probe": {
                            "description": "runtime-generated RL probe",
                            "role": {"planner_visible": True, "skill_type": "stabilization", "recovery_tag": "safe_reentry"},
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
                        },
                        "stable_stand_bridge": stand_spec,
                    }
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        sequence_cfg.write_text(
            yaml.safe_dump(
                {
                    "task_id": "rl_runtime_generation_probe",
                    "sequence": [{"skill": "rl_runtime_probe"}],
                },
                sort_keys=False,
            ),
            encoding="utf-8",
        )
        harness_cfg.write_text(
            yaml.safe_dump(
                {
                    "gmt": {
                        # Model and policy are explicitly repository-local below;
                        # the runner only requires this compatibility root to exist.
                        "root": str(REPO_ROOT),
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
        assert result.returncode == 0, result.stdout

        run_dir = _resolve_run_dir("rl_runtime_generation_probe")
        execution_log = _load_json(run_dir / "execution_log.json")
        skill_record = next(
            item for item in execution_log
            if item.get("segment_id") == "skill_001_rl_runtime_probe"
        )
        result_json = _load_json(REPO_ROOT / skill_record["log_path"])
        assert result_json["success"] is True
        generation = result_json.get("trajectory_generation") or {}
        assert generation.get("generated") is True, generation
        assert generation.get("strategy") == "rl", generation
        assert Path(generation["library_root"]).exists(), generation
        source = result_json.get("motion_source") or {}
        # The registry category is `rl`; the generated Skill keeps the more
        # specific rollout provenance in its own metadata.
        assert source.get("source_type") == "rl_rollout", source
        assert generation.get("source_config"), generation
        print("runtime RL trajectory generation OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
