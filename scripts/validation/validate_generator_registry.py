"""Small structural check for request contracts and verified generators."""
from pathlib import Path
import sys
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
from source_adapter.qpos.h12_paired_retarget import identify_h12_qpos


def request(**contract):
    return GenerationRequest(
        intent="walk forward",
        canonical_skill="walk_forward_generated",
        params={},
        task_context=TaskContext(),
        constraints=GenerationConstraints(),
        action_category="locomotion",
        motion_semantics="walk_forward",
        semantic_category="locomotion",
        input_conditions={"linear_velocity_x": 0.5, "linear_velocity_y": 0.0, "yaw_rate": 0.0},
        seed=3001,
        **contract,
    )


def main() -> None:
    for bad in ({}, {"requested_duration_s": 3, "cycle_count": 4}):
        try:
            request(**bad)
        except ValueError:
            pass
        else:
            raise AssertionError(f"conflicting or absent contract was accepted: {bad}")

    active = GeneratorRegistry.from_yaml(repo_root=REPO_ROOT)
    assert "gmt_g1" not in active.profiles
    assert "unitree_g1_velocity" in active.profiles
    assert "mdm_humanml3d" in active.profiles
    assert "kimodo_g1_seed" not in active.profiles
    all_profiles = GeneratorRegistry.from_yaml(repo_root=REPO_ROOT, require_verified=False)
    assert all(profile.kind in {"diffusion", "rl_command"} for profile in all_profiles.profiles.values())
    assert all(profile.produces_novel_motion for profile in all_profiles.profiles.values())

    selected = RuleBasedSourceSelector(generator_registry=active).select(
        request(requested_duration_s=3)
    )
    assert selected.source_type == MotionSource.RL_COMMAND
    assert selected.metadata["generator_id"] == "unitree_g1_velocity"

    kimodo = all_profiles.profiles["kimodo_g1_seed"]
    diffusion_fallbacks = [
        profile
        for profile in active.candidates(
            GenerationRequest(
                intent="dance",
                canonical_skill="dance_generated",
                params={},
                task_context=TaskContext(),
                constraints=GenerationConstraints(),
                action_category="expressive_dance",
                motion_semantics="dance",
                semantic_category="expressive_dance",
                requested_duration_s=6,
                seed=2001,
            )
        )
        if profile.kind == kimodo.kind
    ]
    assert diffusion_fallbacks[0].generator_id == "mdm_humanml3d"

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
