import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from execution_runtime.transition.planner import TransitionPlanner


ROOT = Path(__file__).resolve().parents[1]


def load_transition_run():
    path = ROOT / "experiments/transition/run.py"
    spec = importlib.util.spec_from_file_location("transition_run_score_ablation", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_ablation_wrappers_are_fail_closed_and_change_exactly_one_switch():
    run = load_transition_run()
    full = run.load_scoring_validation_ablation_config(
        run.SCORING_VALIDATION_ABLATION_CONFIG_DIR / "full_choreo.yaml"
    )
    assert full["final_profile"] == run.load_final_93p8_config()
    assert all(full["component_switches"].values())
    for variant, switch in (
        ("wo_continuity", "motion_continuity_score"),
        ("wo_compatibility", "controller_compatibility_score"),
        ("wo_bridge_validation", "bridge_validation"),
    ):
        config = run.load_scoring_validation_ablation_config(
            run.SCORING_VALIDATION_ABLATION_CONFIG_DIR / f"{variant}.yaml"
        )
        changed = {
            name
            for name, value in config["component_switches"].items()
            if value != full["component_switches"][name]
        }
        assert changed == {switch}
        assert config["component_switches"][switch] is False

    with pytest.raises(ValueError):
        run.load_scoring_validation_ablation_config(
            ROOT / "experiments/transition/config/final_93p8_v1.yaml"
        )


def test_new_protocol_requires_cpu_choreo_manifest_and_wrapper():
    run = load_transition_run()
    manifest = "experiments/transition/config/fair_transition_tasks_130.json"
    base = [
        "--methods", "choreo",
        "--device", "cpu",
        "--protocol", run.SCORING_VALIDATION_ABLATION_PROTOCOL,
        "--task-manifest", manifest,
        "--ablation-config",
        "experiments/main_table/config/transition_scoring_validation_ablation/full_choreo.yaml",
    ]
    run.validate_new_execution_args(run.parser().parse_args(base))
    for invalid in (
        base[:-2],
        ["cuda:0" if value == "cpu" else value for value in base],
        [value for value in base if value != "choreo"],
    ):
        with pytest.raises((SystemExit, SystemExit)):
            run.validate_new_execution_args(run.parser().parse_args(invalid))


def motion(values):
    qpos = np.zeros((len(values), 8), dtype=np.float32)
    qpos[:, 7] = values
    return SimpleNamespace(
        qpos=qpos,
        qvel=np.zeros((len(values), 7), dtype=np.float32),
        num_frames=len(values),
        fps=30.0,
        features={},
        boundaries=SimpleNamespace(
            entry_window_start=0,
            entry_window_end=len(values),
            exit_window_start=0,
            exit_window_end=len(values),
        ),
    )


def test_continuity_off_uses_first_hard_compatible_pair_not_weighted_minimum():
    source = motion([0.0, 0.0])
    target = motion([0.8, 0.1])
    common = {
        "compatibility": {
            "max_joint_pose_error": 1.0,
            "max_joint_velocity_error": 1.0,
            "max_root_position_error": 1.0,
            "max_root_height_error": 1.0,
            "max_root_orientation_error": 1.0,
            "max_root_linear_velocity_error": 1.0,
            "max_root_angular_velocity_error": 1.0,
            "max_foot_contact_error": 1.0,
        }
    }
    enabled = TransitionPlanner(None, None, common)
    disabled = TransitionPlanner(
        None,
        None,
        {
            **common,
            "ablation_component_switches": {
                "motion_continuity_score": False,
            },
        },
    )
    assert enabled._best_match(source, target)["target_frame"] == 1
    result = disabled._best_match(source, target)
    assert result["target_frame"] == 0
    assert result["compatible"] is True
    assert result["motion_continuity_score_enabled"] is False


def test_bridge_validation_can_be_disabled_without_disabling_loading():
    rejected = SimpleNamespace(
        source_candidates=lambda: [
            {
                "source_type": "skill",
                "validation": {
                    "single_skill": {"status": "failed"},
                    "stand_transition": {"status": "failed"},
                },
            }
        ]
    )
    registry = SimpleNamespace(
        skills={"bridge": rejected},
        get=lambda _action_id: rejected,
    )
    loaded = object()
    adapter = SimpleNamespace(load_skill=lambda _action_id: loaded)
    enabled = TransitionPlanner(
        registry,
        adapter,
        {"rejected_transition_candidates": ["bridge"]},
    )
    disabled = TransitionPlanner(
        registry,
        adapter,
        {
            "rejected_transition_candidates": ["bridge"],
            "ablation_component_switches": {"bridge_validation": False},
        },
    )
    assert enabled._validated_motion("bridge") is None
    assert disabled._validated_motion("bridge") is loaded
