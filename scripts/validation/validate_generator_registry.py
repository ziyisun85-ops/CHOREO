"""Small structural check for request contracts and verified generators."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.generation import GenerationRequest, GeneratorRegistry
from source_adapter.generation.missing_skill import GenerationConstraints, TaskContext
from source_adapter.generation.profiles import (
    completed_cycle_boundary,
    evaluate_skill_contract,
)
from source_adapter.generation.source_selector import MotionSource, RuleBasedSourceSelector
from source_adapter.generation.tracker_audit import _resolve_runtime_dir
from source_adapter.qpos.h12_paired_retarget import identify_h12_qpos


def request(**contract):
    input_conditions = contract.pop(
        "input_conditions",
        {"linear_velocity_x": 0.5, "linear_velocity_y": 0.0, "yaw_rate": 0.0},
    )
    return GenerationRequest(
        intent="walk forward",
        canonical_skill="walk_forward_generated",
        params={},
        task_context=TaskContext(),
        constraints=GenerationConstraints(),
        action_category="locomotion",
        motion_semantics="walk_forward",
        semantic_category="locomotion",
        input_conditions=input_conditions,
        seed=3001,
        **contract,
    )


def main() -> None:
    with tempfile.TemporaryDirectory() as runtime_tmp:
        runtime_root = Path(runtime_tmp)
        hashed = runtime_root / "trial_0123456789ab"
        hashed.mkdir()
        (hashed / "trial_manifest.json").write_text(
            json.dumps({"task_id": "audit_generated_walk"}), encoding="utf-8"
        )
        (hashed / "run_summary.json").write_text("{}", encoding="utf-8")
        assert _resolve_runtime_dir(runtime_root, "audit_generated_walk") == hashed

    for bad in ({}, {"requested_duration_s": 3, "cycle_count": 4}):
        try:
            request(**bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"conflicting or absent contract was accepted: {bad}")

    active = GeneratorRegistry.from_yaml(repo_root=REPO_ROOT)
    assert "gmt_g1" not in active.profiles
    assert "kimodo_g1_seed" not in active.profiles
    all_profiles = GeneratorRegistry.from_yaml(repo_root=REPO_ROOT, require_verified=False)
    assert all(profile.kind in {"diffusion", "text_motion", "style_motion", "audio_motion", "rl_command"} for profile in all_profiles.profiles.values())
    assert all(profile.produces_novel_motion for profile in all_profiles.profiles.values())
    assert "texedo_g1_wave_right" in active.profiles
    texedo_request = GenerationRequest(
        intent="a person waves with the right hand",
        canonical_skill="wave_right_hand",
        params={},
        task_context=TaskContext(),
        constraints=GenerationConstraints(),
        action_category="upper_body_gesture",
        motion_semantics="wave_right_hand",
        semantic_category="upper_body_gesture",
        input_conditions={},
        complete_event=True,
        seed=42,
    )
    texedo_decision = RuleBasedSourceSelector(generator_registry=active).select(texedo_request)
    assert texedo_decision.source_type == MotionSource.TEXT_MOTION
    assert texedo_decision.metadata["generator_id"] == "texedo_g1_wave_right"

    selected = RuleBasedSourceSelector(generator_registry=all_profiles).select(
        request(
            requested_duration_s=3,
            input_conditions={"direction": "forward"},
        )
    )
    assert selected.source_type == MotionSource.DIFFUSION_FULL_BODY
    assert selected.metadata["generator_id"] in {"mdm_humanml3d", "kimodo_g1_seed"}

    kimodo = all_profiles.profiles["kimodo_g1_seed"]
    diffusion_fallbacks = all_profiles.candidates(
        GenerationRequest(
            intent="dance",
            canonical_skill="dance_generated",
            params={},
            task_context=TaskContext(),
            constraints=GenerationConstraints(),
            action_category="expressive_dance",
            motion_semantics="dance",
            semantic_category="expressive_dance",
            input_conditions={"direction": "forward"},
            requested_duration_s=6,
            seed=2001,
        )
    )
    assert any(profile.generator_id == "mdm_humanml3d" for profile in diffusion_fallbacks)

    frames = 180
    qpos = np.zeros((frames, 30), dtype=np.float32)
    qpos[:, 2] = 0.8
    qpos[:, 6] = 1.0
    qpos[:, 7 + 13] = np.sin(np.linspace(0.0, 10.0 * np.pi, frames))
    synthetic = SimpleNamespace(
        qpos=qpos,
        qvel=np.zeros((frames, 29), dtype=np.float32),
        fps=30.0,
        features={},
        source=SimpleNamespace(metadata={}),
    )
    end = completed_cycle_boundary(synthetic, "sway", 3)
    assert end is not None
    synthetic.qpos = synthetic.qpos[:end]
    synthetic.qvel = synthetic.qvel[:end]
    cycle_request = GenerationRequest(
        intent="sway three times",
        canonical_skill="sway_generated",
        params={},
        task_context=TaskContext(),
        constraints=GenerationConstraints(),
        action_category="expressive_dance",
        motion_semantics="sway",
        semantic_category="expressive_dance",
        cycle_count=3,
        max_duration_s=10,
        seed=1001,
    )
    assert evaluate_skill_contract(synthetic, cycle_request)["passed"]

    manifest = yaml.safe_load(
        (REPO_ROOT / "configs/benchmarks/source_adapter_request_v2.yaml").read_text(encoding="utf-8")
    )
    cases = manifest["cases"]
    assert len(cases) == 60
    assert {category: sum(case["category"] == category for case in cases) for category in (
        "locomotion", "expressive_dance", "dynamic_contact"
    )} == {"locomotion": 20, "expressive_dance": 20, "dynamic_contact": 20}

    h12 = REPO_ROOT / "external/motion_sources/datasets/lafan1_retargeting_lvhaidong/h1_2/walk1_subject1.csv"
    if h12.exists():
        detected = identify_h12_qpos(h12)
        assert detected["valid"] and detected["embodiment"] == "unitree_h1_2_27dof"
    print("Generator registry and request-contract validation passed.")


if __name__ == "__main__":
    main()
