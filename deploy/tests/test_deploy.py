"""Software contract tests only: no checkpoint inference, simulator or DDS I/O."""
from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from deploy.diagnostics import inspect_recording
from deploy.io import write_json
from deploy.config import ROOT, load_config, load_profile, resolve_path
from deploy.controller import Mode, PolicyController
from deploy.joints import G1_29, GMT_23, GMT_INDICES, WRIST_INDICES, expand_gmt, reorder
from deploy.policies import GMTPolicy, SonicPolicy, GMT_DEFAULT
from deploy.reference import PreparedReference
from deploy.safety import CommandGuard, SafetyFault
from deploy.types import JointCommand, SensorState
from deploy.unitree import decode_lowstate


def state(index=0, **overrides):
    values = dict(
        received_at=index * 0.02,
        tick=index,
        q=np.zeros(29),
        dq=np.zeros(29),
        quat=[1, 0, 0, 0],
        gyro=[0, 0, 0],
    )
    values.update(overrides)
    return SensorState(**values)


def command(q=0, kp=10, kd=1):
    return JointCommand(np.full(29, q), np.full(29, kp), np.full(29, kd))


def reference():
    return PreparedReference(
        np.tile([0, 0, 0.8], (110, 1)), np.tile([1, 0, 0, 0], (110, 1)), np.zeros((110, 29))
    )


class FakePolicy:
    """Unit test double; never used by deployment commands."""

    history_size = 20

    def __init__(self, value=0):
        self.value, self.warmed = value, False

    def warm(self, history):
        if len(history) != 20:
            raise ValueError("bad history")
        self.warmed = True

    def step(self, state, reference, index):
        if not self.warmed:
            raise ValueError("not warmed")
        return command(self.value, kp=20 if self.value else 10)


def controller(routes=()):
    config = load_config()
    config["offline_routes"] = list(routes)
    config["handoff_ramp_steps"] = 2
    engine = PolicyController({"gmt_g1": FakePolicy(), "sonic_g1": FakePolicy(0.04)}, config)
    for i in range(20):
        engine.observe(state(i), command(), now=i * 0.02)
    return engine


class JointTests(unittest.TestCase):
    def test_gmt_right_arm_is_not_first_23_sdk_motors(self):
        self.assertEqual(GMT_INDICES.tolist(), list(range(19)) + [22, 23, 24, 25])
        values = expand_gmt(np.arange(23), np.full(29, 0.7))
        np.testing.assert_equal(values[GMT_INDICES], np.arange(23))
        np.testing.assert_allclose(values[WRIST_INDICES], 0.7)

    def test_reordered_hardware_and_missing_joint(self):
        result = reorder(np.arange(29), G1_29[::-1], G1_29)
        np.testing.assert_equal(result, np.arange(29)[::-1])
        with self.assertRaisesRegex(ValueError, "missing hardware"):
            reorder(np.zeros(23), GMT_23, G1_29)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            reorder([0, 0], ["a", "a"], ["a"])

    def test_reference_round_trip_and_exclusive_output(self):
        ref = reference()
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "ref.npz"
            ref.save(path)
            np.testing.assert_equal(PreparedReference.load(path).joint_pos, ref.joint_pos)
            with self.assertRaises(FileExistsError):
                ref.save(path)

    def test_canonical_requires_explicit_wrist_mapping(self):
        from execution_runtime.canonical import CanonicalReference

        ref = CanonicalReference(
            50, np.tile([0, 0, 0.8], (2, 1)), np.tile([0, 0, 0, 1], (2, 1)), np.zeros((2, 23))
        )
        native = PreparedReference.from_canonical(
            ref, wrist_defaults_29=np.full(29, 0.25), end_behavior="hold"
        )
        np.testing.assert_allclose(native.joint_pos[:, WRIST_INDICES], 0.25)
        np.testing.assert_equal(native.root_quat_wxyz[0], [1, 0, 0, 0])


class SafetyTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.guard = CommandGuard(self.config["safety"], self.config["hardware"])

    def test_stale_future_duplicate_mode_and_gap(self):
        cases = [
            (state(), 0.2),
            (state(), -0.1),
            (state(0), 0),
            (state(1, mode_machine=1), 0.02),
            (state(20), 0.4),
        ]
        for sample, now in cases:
            guard = CommandGuard(self.config["safety"], self.config["hardware"])
            guard.state(state(), 0)
            with self.subTest(now=now, tick=sample.tick), self.assertRaises(SafetyFault):
                guard.state(sample, now)

    def test_tick_rollover_is_supported(self):
        self.guard.state(state(0, tick=2**32 - 1), 0)
        self.guard.state(state(1, tick=0), 0.02)

    def test_stop_tilt_nonfinite(self):
        for sample in (
            state(stop_requested=True),
            state(motor_fault=True),
            state(quat=[np.cos(0.4), np.sin(0.4), 0, 0]),
        ):
            with self.assertRaises(SafetyFault):
                self.guard.state(sample, 0)
        with self.assertRaises(ValueError):
            state(q=np.full(29, np.nan))
        with self.assertRaises(ValueError):
            state(quat=[0, 0, 0, 0])

    def test_target_jump_and_actual_position_error(self):
        with self.assertRaisesRegex(SafetyFault, "discontinuity"):
            self.guard.command(command(0.2), state(), command())
        with self.assertRaisesRegex(SafetyFault, "too far"):
            self.guard.command(command(0.5), state(), command(0.5))

    def test_hardware_torque_and_bounds(self):
        hardware = dict(
            joint_lower_rad=[-1] * 29,
            joint_upper_rad=[1] * 29,
            max_torque_nm=[0.1] * 29,
            max_kp=[50] * 29,
            max_kd=[5] * 29,
        )
        guard = CommandGuard(self.config["safety"], hardware)
        with self.assertRaisesRegex(SafetyFault, "torque"):
            guard.command(command(0.05), state(), command())
        with self.assertRaisesRegex(SafetyFault, "measured joint"):
            guard.state(state(q=np.full(29, 2)), 0)
        hardware["max_kp"] = None
        with self.assertRaises(ValueError):
            CommandGuard(self.config["safety"], hardware)


class ControllerTests(unittest.TestCase):
    route = dict(
        source_tracker="gmt_g1", target_tracker="sonic_g1", source_asset="a", target_asset="b"
    )

    def test_directed_switch_blends_target_and_gains(self):
        engine, ref = controller([self.route]), reference()
        self.assertEqual(engine.mode, Mode.READY)
        for i in range(2):
            engine.step(state(20 + i), ref, i, "gmt_g1", "a", now=(20 + i) * 0.02)
        result, event = engine.step(state(22), ref, 0, "sonic_g1", "b", now=0.44)
        self.assertTrue(event["switch_committed"])
        np.testing.assert_allclose(result.q, 0.02)
        np.testing.assert_allclose(result.kp, 15)
        result, _ = engine.step(state(23), ref, 1, "sonic_g1", "b", now=0.46)
        np.testing.assert_allclose(result.q, 0.04)
        np.testing.assert_allclose(result.kp, 20)
        with self.assertRaisesRegex(SafetyFault, "not admitted"):
            engine.step(state(24), ref, 0, "gmt_g1", "a", now=0.48)

    def test_unlisted_asset_pair_latches_fault(self):
        engine, ref = controller([self.route]), reference()
        for i in range(2):
            engine.step(state(20 + i), ref, i, "gmt_g1", "a", now=(20 + i) * 0.02)
        with self.assertRaises(SafetyFault):
            engine.step(state(22), ref, 0, "sonic_g1", "wrong_asset", now=0.44)
        self.assertEqual(engine.mode, Mode.FAULT)
        self.assertEqual(engine.active, "gmt_g1")
        with self.assertRaises(SafetyFault):
            engine.step(state(23), ref, 2, "gmt_g1", "a", now=0.46)
        engine.stop()
        self.assertEqual(engine.mode, Mode.FAULT)

    def test_reference_exhaustion_and_phase_skip(self):
        for bad_index in (1, 999):
            engine = controller()
            with self.assertRaises(SafetyFault):
                engine.step(state(20), reference(), bad_index, "gmt_g1", "a", now=0.4)

    def test_target_failure_does_not_fallback_or_commit(self):
        engine, ref = controller([self.route]), reference()
        for i in range(2):
            engine.step(state(20 + i), ref, i, "gmt_g1", "a", now=(20 + i) * 0.02)
        with patch.object(
            engine.policies["sonic_g1"], "step", side_effect=RuntimeError("decoder failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "decoder failed"):
                engine.step(state(22), ref, 0, "sonic_g1", "b", now=0.44)
        self.assertEqual(engine.active, "gmt_g1")
        self.assertEqual(engine.mode, Mode.FAULT)

    def test_inference_deadline_fault(self):
        engine = controller()
        with patch("deploy.controller.time.monotonic", side_effect=[1, 1.1]):
            with self.assertRaisesRegex(SafetyFault, "deadline"):
                engine.step(state(20), reference(), 0, "gmt_g1", "a", now=0.4)

    def test_repeated_asset_uses_explicit_segment_id(self):
        engine, ref = controller(), reference()
        for i in range(2):
            engine.step(
                state(20 + i), ref, i, "gmt_g1", "a", now=(20 + i) * 0.02, segment_id="first"
            )
        engine.step(state(22), ref, 0, "gmt_g1", "a", now=0.44, segment_id="second")
        self.assertEqual(engine.mode, Mode.TRACKING)

    def test_500hz_history_cannot_be_used_as_50hz(self):
        engine = controller()
        with self.assertRaisesRegex(SafetyFault, "50 Hz"):
            engine.step(state(20, received_at=0.382), reference(), 0, "gmt_g1", "a", now=0.382)


class ObservationTests(unittest.TestCase):
    def test_gmt_proprio_layout_and_ankle_mask(self):
        profile = load_profile("configs/trackers/gmt_g1.yaml", "gmt_g1")
        policy = GMTPolicy(profile, {"kp": 5, "kd": 0.5})
        measured = state(q=expand_gmt(GMT_DEFAULT, np.zeros(29)), dq=np.ones(29), gyro=[1, 2, 3])
        obs = policy.proprio(measured, np.full(23, 0.4))
        self.assertEqual(obs.shape, (74,))
        np.testing.assert_allclose(obs[:3], [0.25, 0.5, 0.75])
        np.testing.assert_allclose(obs[5:28], 0)
        np.testing.assert_allclose(obs[28 + np.array([4, 5, 10, 11])], 0)
        np.testing.assert_allclose(obs[-23:], 0.4)

    def test_sonic_future_orientation_joint_and_history_layout(self):
        profile = load_profile("configs/trackers/sonic_g1.yaml", "sonic_g1")
        policy = SonicPolicy(profile)
        ref = reference()
        ref.joint_pos[:] = np.arange(29) * 0.01
        measured = state(q=policy.default)
        prior = JointCommand(policy.default, policy.kp, policy.kd)
        policy.warm([(measured, prior)] * 10)
        obs = policy.encoder_observation(measured, ref, 0)
        self.assertEqual(obs.shape, (1762,))
        np.testing.assert_equal(obs[:4], 0)
        np.testing.assert_allclose(
            obs[4:294].reshape(10, 29), np.tile(ref.joint_pos[0, policy.to_isaac], (10, 1))
        )
        np.testing.assert_allclose(obs[601:607], [1, 0, 0, 1, 0, 0])
        decoder = policy.decoder_observation(measured, np.ones(64))
        self.assertEqual(decoder.shape, (994,))
        np.testing.assert_equal(decoder[:64], 1)
        np.testing.assert_allclose(decoder[94:384], 0)
        np.testing.assert_allclose(decoder[-30:].reshape(10, 3), np.tile([0, 0, -1], (10, 1)))

    @unittest.skipUnless(importlib.util.find_spec("torch"), "existing GMT helper imports torch")
    def test_gmt_complete_observation_matches_existing_runner(self):
        from execution_runtime.tracker.gmt_runner import GMTTrackingRunner, _ReferenceSampler
        from execution_runtime.robot_state import ReferenceFrames

        profile = load_profile("configs/trackers/gmt_g1.yaml", "gmt_g1")
        policy = GMTPolicy(profile, {"kp": 5, "kd": 0.5})
        ref = reference()
        ref.root_pos[:, 0] = np.arange(len(ref.root_pos)) * 0.003
        ref.joint_pos[:, GMT_INDICES] = GMT_DEFAULT
        measured = state(q=expand_gmt(GMT_DEFAULT, np.zeros(29)), gyro=[0.1, 0.2, 0.3])
        prior = JointCommand(measured.q, np.ones(29), np.ones(29))
        policy.warm([(measured, prior)] * 20)
        runner = GMTTrackingRunner(ROOT, "g1", device="cpu", render=False)
        runner._extract_data = lambda: (
            measured.q[GMT_INDICES],
            measured.dq[GMT_INDICES],
            measured.quat,
            measured.gyro,
        )
        runner.last_action = policy.last_action.copy()
        runner.proprio_history_buf = copy.deepcopy(policy.history)
        sampler = _ReferenceSampler(
            ReferenceFrames(
                50, ref.root_pos, ref.root_quat_wxyz[:, [1, 2, 3, 0]], ref.joint_pos[:, GMT_INDICES]
            )
        )
        for index in (0, 40, 109):
            expected = runner._build_observation(
                sampler, index, future_reference_end_behavior="hold"
            )
            actual = policy.observation(measured, ref, index)
            np.testing.assert_allclose(actual, expected, atol=2e-6)


class TransportAndIOTests(unittest.TestCase):
    def test_decode_motor_index_and_status(self):
        message = SimpleNamespace(
            mode_pr=0,
            mode_machine=3,
            tick=1,
            motor_state=[
                SimpleNamespace(q=i * 0.01, dq=0.0, motorstate=int(i == 25)) for i in range(35)
            ],
            imu_state=SimpleNamespace(quaternion=[1, 0, 0, 0], gyroscope=[0, 0, 0]),
        )
        decoded = decode_lowstate(message, received_at=1)
        self.assertTrue(decoded.motor_fault)
        self.assertEqual(decoded.mode_machine, 3)
        np.testing.assert_allclose(decoded.q[GMT_INDICES][-4:], [0.22, 0.23, 0.24, 0.25])
        message.mode_pr = 1
        with self.assertRaisesRegex(ValueError, "AB"):
            decode_lowstate(message, received_at=1)

    def test_paths_do_not_depend_on_cwd_and_old_windows_path_rejected(self):
        self.assertEqual(
            resolve_path("configs/trackers/gmt_g1.yaml"), ROOT / "configs/trackers/gmt_g1.yaml"
        )
        with self.assertRaises(ValueError):
            resolve_path("G:/old/project")

    def test_recording_stale_gap_rejected_and_output_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "states.jsonl"
            path.write_text(
                "\n".join(
                    json.dumps({"kind": "state", "state": state(i).to_dict()}) for i in (0, 1)
                )
            )
            self.assertEqual(inspect_recording(path, load_config())["records"], 2)
            path.write_text(
                "\n".join(
                    json.dumps({"kind": "state", "state": state(i).to_dict()}) for i in (0, 20)
                )
            )
            with self.assertRaises(SafetyFault):
                inspect_recording(path, load_config())
            report = Path(temp) / "report.json"
            write_json(report, {"a": 1})
            with self.assertRaises(FileExistsError):
                write_json(report, {"a": 2})


if __name__ == "__main__":
    unittest.main()
