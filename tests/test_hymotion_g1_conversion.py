"""Check the G1 native-to-GMT joint and root-orientation conversion."""

import numpy as np
import pytest
import yaml

from scripts.generation.generate_hymotion_g1_motion import _convert_g1_qpos, _source_joint_names
from source_adapter.generation import GenerationRequest, GeneratorRegistry
from source_adapter.generation.candidate_generator import CandidateGenerator
from source_adapter.generation.missing_skill import GenerationConstraints, TaskContext
from source_adapter.generation.source_selector import MotionSource, RuleBasedSourceSelector
from source_adapter.skill import load_skill
from task_plan.skill_registry import SkillRegistry
from scripts.generation import generate_hymotion_g1_motion as _hy

needs_xml = pytest.mark.skipif(
    not (_hy.REPO / "motius/simulators/mujoco/assets/unitree_g1/g1_mjx.xml").exists(),
    reason="HY-Motion G1 MJCF not shipped (external repo)")
needs_generator = pytest.mark.skipif(
    "motius_hymotion_g1_wave_right" not in GeneratorRegistry.from_yaml(require_verified=True).profiles,
    reason="HY-Motion generator resources not shipped")


@needs_xml
def test_hymotion_g1_named_joint_mapping():
    source_names = _source_joint_names()
    with open("configs/trackers/gmt_g1.yaml", encoding="utf-8") as stream:
        target_names = yaml.safe_load(stream)["native_joint_names"]
    raw = np.zeros((2, 36), dtype=np.float32)
    raw[:, :3] = [[1.0, 2.0, 0.8], [1.1, 2.0, 0.8]]
    raw[:, 3:7] = [[2.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 2.0]]
    raw[:, 7:] = np.arange(29, dtype=np.float32)

    result = _convert_g1_qpos(raw, source_names, target_names)

    assert result.shape == (2, 30)
    np.testing.assert_array_equal(result[:, :3], raw[:, :3])
    np.testing.assert_allclose(result[:, 3:7], [[0, 0, 0, 1], [0, 0, 1, 0]])
    np.testing.assert_array_equal(
        result[:, 7:],
        raw[:, 7 + np.asarray([source_names.index(name) for name in target_names])],
    )


def test_hymotion_g1_rejects_bad_quaternion():
    raw = np.zeros((2, 36), dtype=np.float32)
    with pytest.raises(ValueError, match="zero root quaternion"):
        _convert_g1_qpos(raw, list(map(str, range(29))), list(map(str, range(23))))


@needs_generator
def test_hymotion_verified_mainline_route(tmp_path):
    request = GenerationRequest(
        intent="A robot stands and waves its right hand once",
        canonical_skill="hymotion_wave_right_hand",
        params={},
        task_context=TaskContext(),
        constraints=GenerationConstraints(),
        action_category="upper_body_gesture",
        motion_semantics="hymotion_wave_right_hand",
        semantic_category="upper_body_gesture",
        input_conditions={},
        complete_event=True,
        seed=42,
    )
    decision = RuleBasedSourceSelector(
        generator_registry=GeneratorRegistry.from_yaml(require_verified=True)
    ).select(request)
    assert decision.source_type == MotionSource.TEXT_MOTION
    assert decision.metadata["generator_id"] == "motius_hymotion_g1_wave_right"
    candidate = CandidateGenerator(candidate_root=tmp_path, reuse_verified_motion=False).generate(
        request, decision, execute=False
    )
    assert candidate.status == "dry_run"
    assert "--cpu-text-encoder" in candidate.metadata["generation_status"]["entrypoint"]
    asset_id = SkillRegistry.from_yaml("configs/skills.yaml").get("hymotion_wave_right_hand").asset_id
    skill = load_skill("assets/actions/skills", asset_id)
    assert skill.qpos.shape == (180, 30)
    assert skill.fps == 30.0
