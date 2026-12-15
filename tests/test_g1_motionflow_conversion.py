"""Verify the official G1-MotionFlow layout maps by joint name into GMT."""

import numpy as np
import pytest
import yaml

from source_adapter.generation import CandidateGenerator, GenerationConstraints, GenerationRequest, GeneratorRegistry, TaskContext
from source_adapter.generation.source_selector import MotionSource, RuleBasedSourceSelector
from source_adapter.skill import load_skill
from task_plan.skill_registry import SkillRegistry

from scripts.generation.generate_g1_motionflow_motion import (
    XML,
    _convert_g1_qpos,
    _source_joint_names,
)
from pathlib import Path

needs_xml = pytest.mark.skipif(not Path(XML).exists(), reason="G1-MotionFlow MJCF not shipped (external repo)")

def _generator_available(name):
    from source_adapter.generation import GeneratorRegistry
    return name in GeneratorRegistry.from_yaml(require_verified=True).profiles


@needs_xml
def test_motionflow_native_g1_to_gmt_joint_mapping():
    source_names = _source_joint_names(XML)
    target_names = yaml.safe_load(open("configs/trackers/gmt_g1.yaml", encoding="utf-8"))["native_joint_names"]
    raw = np.zeros((2, 36), dtype=np.float32)
    raw[:, :3] = [[1, 2, 0.8], [1.1, 2, 0.8]]
    raw[:, 3:7] = [[2, 0, 0, 0], [0, 0, 0, 2]]
    raw[:, 7:] = np.arange(29, dtype=np.float32)

    result = _convert_g1_qpos(raw, source_names, target_names)

    assert result.shape == (2, 30)
    np.testing.assert_array_equal(result[:, :3], raw[:, :3])
    np.testing.assert_allclose(result[:, 3:7], [[0, 0, 0, 1], [0, 0, 1, 0]])
    np.testing.assert_array_equal(
        result[:, 7:],
        raw[:, 7 + np.asarray([source_names.index(name) for name in target_names])],
    )


@needs_xml
def test_motionflow_rejects_bad_root_quaternion():
    names = _source_joint_names(XML)
    target_names = yaml.safe_load(open("configs/trackers/gmt_g1.yaml", encoding="utf-8"))["native_joint_names"]
    with pytest.raises(ValueError, match="zero root quaternion"):
        _convert_g1_qpos(np.zeros((2, 36), dtype=np.float32), names, target_names)


@pytest.mark.skipif(not _generator_available("g1_motionflow_wave_right"), reason="G1-MotionFlow generator resources not shipped")
def test_motionflow_verified_mainline_route(tmp_path):
    request = GenerationRequest(
        intent="A robot stands and waves its right hand once",
        canonical_skill="motionflow_wave_right_hand",
        params={},
        task_context=TaskContext(),
        constraints=GenerationConstraints(),
        action_category="upper_body_gesture",
        motion_semantics="motionflow_wave_right_hand",
        semantic_category="upper_body_gesture",
        input_conditions={},
        complete_event=True,
        seed=42,
    )
    decision = RuleBasedSourceSelector(
        generator_registry=GeneratorRegistry.from_yaml(require_verified=True)
    ).select(request)
    assert decision.source_type == MotionSource.TEXT_MOTION
    assert decision.metadata["generator_id"] == "g1_motionflow_wave_right"
    candidate = CandidateGenerator(candidate_root=tmp_path, reuse_verified_motion=False).generate(
        request, decision, execute=False
    )
    assert candidate.status == "dry_run"
    asset_id = SkillRegistry.from_yaml("configs/skills.yaml").get("motionflow_wave_right_hand").asset_id
    skill = load_skill("assets/actions/skills", asset_id)
    assert skill.qpos.shape == (137, 30)
    assert skill.fps == 30.0
