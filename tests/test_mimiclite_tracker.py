import hashlib
from dataclasses import replace
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from execution_runtime.canonical import CanonicalReference
from execution_runtime.tracker.adapter import load_tracker_spec
from execution_runtime.tracker.external import (
    ExternalTrackerAdapter,
    G1_23_JOINT_NAMES,
    G1_29_JOINT_NAMES,
    reference_to_g1_29,
)
from execution_runtime.tracker.registry import TrackerFactory, TrackerRegistry
from execution_runtime.tracker.mimiclite import MimicLitePolicy, _validate_state


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def profile():
    return load_tracker_spec(str(ROOT / "configs/trackers/mimiclite_g1.yaml"))


def test_profile_maps_canonical_reference_to_named_native_g1_joints(profile):
    assert profile.adapter_type == "mimiclite"
    assert profile.native_joint_names == G1_29_JOINT_NAMES
    assert profile.reference_joint_dimension == profile.controlled_joint_dimension == 29
    assert profile.policy_output_dimension == 29
    assert profile.secondary_checkpoint and profile.secondary_checkpoint_sha256
    assert profile.checkpoint_sha256
    reference = CanonicalReference(
        fps=profile.reference_frequency_hz,
        root_pos=np.array([[1, 2, .8], [1, 2, .8]], np.float32),
        root_rot=np.tile([0, 0, 0, 1], (2, 1)).astype(np.float32),
        dof_pos=np.tile(np.arange(23), (2, 1)).astype(np.float32),
    )
    payload = reference_to_g1_29(reference, profile.reference_frequency_hz)
    assert payload["joint_names"].tolist() == profile.native_joint_names
    np.testing.assert_array_equal(payload["qpos"][:, 3:7], [[1, 0, 0, 0]] * 2)
    indices = [G1_29_JOINT_NAMES.index(name) for name in G1_23_JOINT_NAMES]
    np.testing.assert_array_equal(payload["qpos"][:, 7:][:, indices], reference.dof_pos)
    wrists = [index for index, name in enumerate(G1_29_JOINT_NAMES) if "wrist" in name]
    np.testing.assert_array_equal(payload["qpos"][:, 7:][:, wrists], np.zeros((2, 6)))


def test_factory_creates_external_adapter_without_starting_a_policy(profile, monkeypatch):
    monkeypatch.setattr(ExternalTrackerAdapter, "initialize", lambda _self: pytest.fail("policy must stay unloaded"))
    factory = TrackerFactory(TrackerRegistry([profile]), repo_root=ROOT)
    try:
        adapter = factory.create(profile.name)
        assert isinstance(adapter, ExternalTrackerAdapter)
        assert adapter.spec is profile
        assert adapter._initialization is None
    finally:
        factory.close()


def test_preflight_rejects_modified_frozen_runtime_config(profile, tmp_path):
    checkpoint = tmp_path / "policy.onnx"
    checkpoint.write_bytes(b"frozen policy placeholder for resource checks only")
    runtime_config = tmp_path / "policy.yaml"
    runtime_config.write_text("policy_path: policy.onnx\n", encoding="utf-8")
    model = tmp_path / "robot.xml"
    model.write_text("not loaded by resource checks", encoding="utf-8")
    frozen = replace(
        profile,
        checkpoint=str(checkpoint),
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        secondary_checkpoint=str(runtime_config),
        secondary_checkpoint_sha256=hashlib.sha256(runtime_config.read_bytes()).hexdigest(),
        robot_model=str(model),
        upstream_root=str(tmp_path),
        upstream_revision="",
        runtime_python=sys.executable,
        runtime_imports=[],
    )
    registry = TrackerRegistry([frozen])
    before = TrackerFactory(registry, repo_root=ROOT).preflight(frozen.name)
    assert before["available"]
    runtime_config.write_text("policy_path: replaced.onnx\n", encoding="utf-8")
    after = TrackerFactory(registry, repo_root=ROOT).preflight(frozen.name)
    assert not after["available"]
    assert after["missing"] == ["secondary_checkpoint_sha256:mismatch"]
    assert after["checkpoint_sha256"]["checkpoint"] == frozen.checkpoint_sha256


def native_state():
    quat = Rotation.from_euler("xyz", [0.4, -0.3, 0.8]).as_quat()
    qpos = np.r_[[1, 2, .8], quat[[3, 0, 1, 2]], np.arange(29) * .01].astype(np.float32)
    qvel = np.r_[[.1, .2, .3], [.4, -.5, .6], np.arange(29) * .02].astype(np.float32)
    return qpos, qvel


def test_state_bridge_preserves_local_angular_velocity_at_nonzero_roll_pitch():
    bridge = MimicLitePolicy.__new__(MimicLitePolicy)
    bridge.env = SimpleNamespace(state_processor=SimpleNamespace())
    qpos, qvel = native_state()
    bridge._set_state(qpos, qvel)
    state = bridge.env.state_processor
    np.testing.assert_array_equal(state.root_quat_w, qpos[3:7])
    np.testing.assert_array_equal(state.root_ang_vel_b, qvel[3:6])
    np.testing.assert_array_equal(state.joint_pos, qpos[7:])
    world_angular_velocity = Rotation.from_quat(qpos[[4, 5, 6, 3]]).apply(qvel[3:6])
    assert not np.allclose(state.root_ang_vel_b, world_angular_velocity)


@pytest.mark.parametrize("invalid", ["wrong_dof", "nan_velocity", "unnormalized_quaternion"])
def test_state_bridge_rejects_invalid_contract(invalid):
    qpos, qvel = native_state()
    if invalid == "wrong_dof":
        qpos = qpos[:-1]
    elif invalid == "nan_velocity":
        qvel[4] = np.nan
    else:
        qpos[3:7] *= 2
    with pytest.raises(ValueError, match="MimicLite"):
        _validate_state(qpos, qvel)


@pytest.mark.parametrize("index,expected", [
    (0, [0, 0, 0, 1, 3]),
    (2, [0, 1, 2, 3, 3]),
    (3, [1, 2, 3, 3, 3]),
])
def test_motion_window_clips_past_and_future_to_real_boundary_frames(index, expected):
    bridge = MimicLitePolicy.__new__(MimicLitePolicy)
    bridge.future_steps = np.array([-2, -1, 0, 1, 4])
    bridge.env = SimpleNamespace(motion_t=np.array([0]))
    bridge._reference = {"joint_pos": np.arange(4)[:, None].repeat(29, axis=1)}
    bridge._set_motion(index)
    np.testing.assert_array_equal(bridge.env.motion_data.joint_pos[0, :, 0], expected)
    assert bridge.env.motion_t.tolist() == [index]


def test_recurrent_inference_keeps_both_observation_groups_and_policy_joint_order():
    bridge = MimicLitePolicy.__new__(MimicLitePolicy)
    bridge.default_joint_pos = np.arange(29, dtype=np.float32) * .1
    bridge.controlled_joint_indices = np.arange(28, -1, -1)
    bridge.action_scale = np.full(29, .5, np.float32)
    bridge.report = {}
    bridge.state_dict = {"hidden": np.array([0.], np.float32)}
    bridge.prepare_observations = lambda *_args: {
        "command": np.arange(304, dtype=np.float32),
        "policy": np.arange(535, dtype=np.float32),
    }
    calls = []

    def runtime(inputs):
        calls.append({key: value.copy() for key, value in inputs.items()})
        return {
            "action": np.arange(29, dtype=np.float32),
            ("next", "hidden"): inputs["hidden"] + 1,
        }

    bridge.runtime = runtime
    qpos, qvel = native_state()
    first_target, raw_action = bridge.step(0, qpos, qvel)
    bridge.step(1, qpos, qvel)
    assert set(calls[0]) == {"hidden", "command", "policy", "is_init"}
    assert calls[0]["command"].shape == (304,)
    assert calls[0]["policy"].shape == (535,)
    assert calls[0]["is_init"].dtype == np.bool_
    np.testing.assert_array_equal(calls[1]["hidden"], [1.])
    np.testing.assert_allclose(first_target, bridge.default_joint_pos + raw_action[::-1] * .5)
    bridge.feedback_target(first_target)
    np.testing.assert_allclose(bridge.state_dict["action"], raw_action, atol=1e-6)
    assert bridge.report["observation_group_dimensions"] == {"command": 304, "policy": 535}


def test_warm_start_seeds_only_available_action_history_in_native_policy_order():
    bridge = MimicLitePolicy.__new__(MimicLitePolicy)
    bridge.default_joint_pos = np.arange(29, dtype=np.float32) * .1
    bridge.controlled_joint_indices = np.arange(28, -1, -1)
    bridge.action_scale = np.full(29, .5, np.float32)
    bridge.state_dict = {}
    updates = []
    action_history = type("prev_actions", (), {
        "steps": 3,
        "update": lambda _self, state: updates.append(state["action"].copy()),
    })()
    bridge.observations = {"policy": {"prev_actions": action_history}}
    target = bridge.default_joint_pos + np.arange(29, dtype=np.float32)
    assert bridge.seed_action(target, 20) == 3
    assert len(updates) == 3
    np.testing.assert_allclose(updates[0], np.arange(28, -1, -1) / .5, atol=1e-6)
    with pytest.raises(ValueError, match="nonnegative"):
        bridge.seed_action(target, -1)
