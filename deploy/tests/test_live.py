"""Fault injection uses synthetic sensors only; it never initializes SDK DDS."""
import importlib.util
import ctypes
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import shutil
import subprocess
import tempfile
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from deploy.config import load_config, load_profile, sha256
from deploy.config import validate_live_config
from deploy.bundle import load_bundle, prepare, align_heading, validate_timeline
from deploy.reference import PreparedReference
from deploy.safety import SafetyFault
from deploy.transport import Mailbox, ArmLatch, remote_buttons, command_from_mailbox, writer_process, acquire_host_lock
from deploy.types import SensorState, JointCommand
from deploy.policies import SonicPolicy


def live_config():
    # TEST FIXTURE ONLY; arbitrary bounds are not a physical robot calibration.
    c = load_config()
    c["mode"] = "hardware"
    c["hardware"].update(
        model="g1_29dof_unlocked_waist",
        serial="TEST_ONLY",
        firmware="TEST_ONLY",
        sdk_revision="0" * 40,
        interface="TEST_NO_NETWORK",
        joint_mapping_verified=True,
        imu_frame_verified=True,
        joint_lower_rad=[-3] * 29,
        joint_upper_rad=[3] * 29,
        max_torque_nm=[200] * 29,
        max_kp=[200] * 29,
        max_kd=[20] * 29,
    )
    c["live"].update(
        remote_verified=True,
        stop_behavior_verified=True,
        limits_verified=True,
        review_notes="TEST_ONLY synthetic fixture",
        hold_kp=[10] * 29,
        hold_kd=[1] * 29,
        stop_kd=[1] * 29,
        gain_ramp_s=1.0,
        command_timeout_s=0.09,
        startup_timeout_s=3.0,
        arm_timeout_s=5.0,
        stop_duration_s=1.0,
        max_temperature_c=70.0,
        entry_tolerance_rad=0.1,
        max_loop_lag_s=0.09,
        arm_mask=2,
        deadman_mask=1,
        stop_mask=512,
    )
    return c


class FakeTransport:
    """Transport injection is available to tests, never exposed as a CLI backend."""

    def __init__(self, config):
        self.count = 0

    def read(self):
        self.count += 1
        s = SensorState(
            time.monotonic(), self.count, np.zeros(29), np.zeros(29), [1, 0, 0, 0], np.zeros(3)
        )
        raw = [0] * 40
        raw[2] = 0 if self.count < 5 else 3
        return s.to_dict() | {"wireless_remote": raw, "motor_temperature": [[25, 25]] * 29}

    def acquire(self):
        pass

    def write(self, command, state):
        pass

    def close(self):
        pass


class LiveGateTests(unittest.TestCase):
    def test_host_lock_excludes_another_writer(self):
        first = acquire_host_lock("TEST_NO_NETWORK", 231)
        try:
            with self.assertRaises(OSError):
                acquire_host_lock("TEST_NO_NETWORK", 231)
        finally:
            first.close()

    def test_template_cannot_actuate_and_envelope_is_required(self):
        with self.assertRaises(ValueError):
            validate_live_config(load_config())
        c = live_config()
        validate_live_config(c)
        c["hardware"]["max_torque_nm"] = None
        with self.assertRaises(ValueError):
            validate_live_config(c)

    def test_remote_release_then_press_and_deadman_stop_latches(self):
        arm = ArmLatch(live_config()["live"])
        self.assertFalse(arm.update(3))
        self.assertFalse(arm.update(0))
        self.assertTrue(arm.update(3))
        with self.assertRaises(SafetyFault):
            arm.update(2)
        with self.assertRaises(SafetyFault):
            arm.update(512)
        self.assertEqual(remote_buttons([0, 0, 0, 2] + [0] * 36), 512)

    def test_mailbox_and_expired_command(self):
        box = Mailbox(mp.get_context("spawn"))
        command = JointCommand(np.zeros(29), np.ones(29), np.ones(29))
        packet = {"sequence": 1, "issued_at": 1.0, "command": command.to_dict()}
        self.assertTrue(box.put(packet))
        self.assertEqual(box.get(), packet)
        command_from_mailbox(packet, 1.01, 0.09, 0)
        with self.assertRaises(SafetyFault):
            command_from_mailbox(packet, 1.10, 0.09, 1)
        with self.assertRaises(SafetyFault):
            command_from_mailbox(packet, 1.01, 0.09, 2)

    def test_child_watchdog_survives_parent_policy_stall(self):
        context = mp.get_context("spawn")
        box, telemetry, stop = Mailbox(context), Mailbox(context), context.Event()
        with tempfile.TemporaryDirectory() as temp:
            child = context.Process(
                target=writer_process,
                args=(live_config(), box, telemetry, stop, temp, FakeTransport),
            )
            child.start()
            try:
                until = time.monotonic() + 8
                while time.monotonic() < until:
                    sample = telemetry.get()
                    if sample and sample["stage"] == "warmup":
                        break
                    self.assertTrue(
                        child.is_alive(), f"writer failed before synthetic warmup: {sample}"
                    )
                    time.sleep(0.01)
                else:
                    self.fail("test writer did not warm")
                command = JointCommand(np.zeros(29), np.ones(29) * 10, np.ones(29))
                box.put(
                    {"sequence": 1, "issued_at": time.monotonic(), "command": command.to_dict()}
                )
                # Parent deliberately performs no more inference/IPC. Child must stop itself.
                child.join(4)
                self.assertFalse(child.is_alive())
                result = json.loads((Path(temp) / "writer_summary.json").read_text())
                self.assertIn("heartbeat expired", result["fault"])
                self.assertTrue(result["control_acquired"])
                self.assertIsNone(result["damping_error"])
            finally:
                stop.set()
                child.join(4)
                if child.is_alive():  # only a test fake with no motors
                    child.terminate()
                    child.join()

    @unittest.skipUnless(
        importlib.util.find_spec("unitree_sdk2py"), "SDK optional outside deployment env"
    )
    def test_real_sdk_lowcmd_crc_and_disabled_extra_slots(self):
        from deploy.unitree import encode_candidate_lowcmd
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.utils.crc import CRC

        self.assertEqual(CRC().Crc(unitree_hg_msg_dds__LowCmd_()), 4262932383)
        q = np.linspace(-0.1, 0.1, 29)
        message = encode_candidate_lowcmd(JointCommand(q, np.ones(29) * 10, np.ones(29)), 7)
        self.assertEqual(CRC().Crc(unitree_hg_msg_dds__LowCmd_()), 4262932383)
        self.assertEqual(message.mode_machine, 7)
        self.assertEqual(message.crc, CRC().Crc(message))
        self.assertEqual(len(message.motor_cmd), 35)
        self.assertTrue(all(m.mode == 0 and m.kp == 0 for m in message.motor_cmd[29:]))
        np.testing.assert_allclose([m.q for m in message.motor_cmd[:29]], q)
        # Actual CycloneDDS serialization/deserialization, without opening a participant.
        decoded = type(message).deserialize(message.serialize())
        self.assertEqual(decoded.crc, CRC().Crc(decoded))
        self.assertEqual(message.crc, CRC()._crc_py(CRC()._CRC__PackHGLowCmd(message)))

    @unittest.skipUnless(os.name != "nt" and shutil.which("cc"), "Linux C compiler required")
    def test_native_crc_source_matches_pinned_sdk(self):
        from unitree_sdk2py.utils.crc import CRC

        with tempfile.TemporaryDirectory() as temp:
            library_path = Path(temp) / "choreo_crc.so"
            subprocess.run(
                ["cc", "-O2", "-shared", "-fPIC", "-o", str(library_path),
                 str(Path(__file__).resolve().parents[1] / "native_crc/crc.c")],
                check=True,
                capture_output=True,
            )
            library = ctypes.CDLL(str(library_path))
            library.crc32_core.argtypes = (ctypes.POINTER(ctypes.c_uint32), ctypes.c_uint32)
            library.crc32_core.restype = ctypes.c_uint32
            rng = random.Random(7)
            for length in (0, 1, 8, 250, 522):
                for _ in range(10):
                    data = [rng.getrandbits(32) for _ in range(length)]
                    words = (ctypes.c_uint32 * length)(*data)
                    self.assertEqual(library.crc32_core(words, length), CRC()._crc_py(data))

    @unittest.skipUnless(
        importlib.util.find_spec("unitree_sdk2py"), "SDK optional outside deployment env"
    )
    def test_windows_channel_config_omits_unix_log_path(self):
        from deploy.unitree import initialize_channel
        from unitree_sdk2py.core import channel

        original = channel.ChannelConfigHasInterface
        with (
            patch("deploy.unitree.os", SimpleNamespace(name="nt")),
            patch("deploy.unitree.enable_windows_crc"),
            patch.object(channel, "ChannelConfigHasInterface", original),
            patch.object(channel, "ChannelFactoryInitialize") as initialize,
        ):
            initialize_channel(0, "Ethernet")
            self.assertNotIn("/tmp", channel.ChannelConfigHasInterface)
            initialize.assert_called_once_with(0, "Ethernet")


class BundleTests(unittest.TestCase):
    def test_preparation_roundtrip_and_tamper_refusal(self):
        import yaml

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source = root / "canonical.npz"
            np.savez(
                source,
                fps=30,
                root_pos=np.tile([0, 0, 0.75], (61, 1)),
                root_rot=np.tile([0, 0, 0, 1], (61, 1)),
                dof_pos=np.zeros((61, 23)),
            )
            (root / "plan.json").write_text('{"synthetic_test": true}')
            recipe = dict(
                schema_version=1,
                protocol="real_robot_deploy_v1",
                reference_stage="after_transition_planning",
                plan_provenance={
                    "task_plan": "plan.json",
                    "task_plan_sha256": sha256(root / "plan.json"),
                },
                wrist_defaults_29=[0] * 29,
                segments=[
                    dict(
                        segment_id="a",
                        asset_id="test",
                        action_id="stand",
                        tracker_id="gmt_g1",
                        format="canonical_xyzw_gmt23",
                        reference="canonical.npz",
                        sha256=sha256(source),
                    )
                ],
            )
            (root / "recipe.yaml").write_text(yaml.safe_dump(recipe))
            bundle = prepare(root / "recipe.yaml", root / "output")
            manifest, segments = load_bundle(bundle)
            self.assertEqual(len(segments[0][1].joint_pos), 101)
            validate_timeline(segments, live_config())
            manifest = json.loads(bundle.read_text())
            manifest["segments"][0]["tracker_id"] = "opentrack_g1"
            bundle.write_text(json.dumps(manifest))
            self.assertEqual(load_bundle(bundle)[1][0][0]["tracker_id"], "opentrack_g1")
            with (root / "output/0000.npz").open("ab") as stream:
                stream.write(b"tamper")
            with self.assertRaisesRegex(ValueError, "hash"):
                load_bundle(bundle)

    def test_heading_alignment_preserves_intended_turns(self):
        from scipy.spatial.transform import Rotation

        def ref(yaw):
            q = Rotation.from_euler("z", yaw).as_quat()[[3, 0, 1, 2]]
            return PreparedReference(
                np.tile([0, 0, 0.75], (60, 1)), np.tile(q, (60, 1)), np.zeros((60, 29))
            )

        a, b = ref(0.3), ref(0.8)
        measured = Rotation.from_euler("z", 1.3).as_quat()[[3, 0, 1, 2]]
        delta = align_heading([({}, a), ({}, b)], measured)
        self.assertAlmostEqual(delta, 1.0, places=5)
        rb = Rotation.from_quat(b.root_quat_wxyz[0, [1, 2, 3, 0]])
        self.assertAlmostEqual(rb.as_euler("xyz")[2], 1.8, places=5)

    def test_moving_terminal_pose_is_rejected(self):
        ref = PreparedReference(
            np.tile([0, 0, 0.75], (60, 1)),
            np.tile([1, 0, 0, 0], (60, 1)),
            np.tile(np.arange(60)[:, None] * 0.002, (1, 29)),
        )
        with self.assertRaisesRegex(ValueError, "terminal"):
            validate_timeline([({"segment_id": "moving"}, ref)], live_config())


class RunnerIntegrationTests(unittest.TestCase):
    @unittest.skipUnless(importlib.util.find_spec("torch"), "GMT sampler needs torch")
    def test_finite_multi_tracker_run_uses_real_writer_process(self):
        from unittest.mock import patch
        import yaml
        from deploy.runner import run
        from deploy.transport import Writer
        from deploy.tests.test_deploy import FakePolicy

        class TestWriter(Writer):
            def __init__(self, config, output_dir):
                super().__init__(config, output_dir)
                ctx = mp.get_context("spawn")
                self.process = ctx.Process(
                    target=writer_process,
                    args=(
                        config,
                        self.commands,
                        self.telemetry,
                        self.stop_event,
                        str(output_dir),
                        FakeTransport,
                    ),
                )

        policies = {"gmt_g1": FakePolicy(), "sonic_g1": FakePolicy()}
        policies["gmt_g1"].profile = {"pd_gains": {"stiffness": [20] * 23, "damping": [1] * 23}}
        policies["sonic_g1"].kp, policies["sonic_g1"].kd = np.ones(29) * 20, np.ones(29)
        with tempfile.TemporaryDirectory() as temp:
            base = Path(temp)
            config = live_config()
            (base / "config.yaml").write_text(yaml.safe_dump(config))
            (base / "plan.json").write_text('{"synthetic_test": true}')
            reference = PreparedReference(
                np.tile([0, 0, 0.75], (60, 1)), np.tile([1, 0, 0, 0], (60, 1)), np.zeros((60, 29))
            )
            reference.save(base / "reference.npz")
            rows = [
                dict(
                    segment_id=f"s{i}",
                    asset_id=f"a{i}",
                    action_id="test_stand",
                    tracker_id=tracker,
                    format="prepared_g1_29",
                    reference="reference.npz",
                    sha256=sha256(base / "reference.npz"),
                )
                for i, tracker in enumerate(policies)
            ]
            recipe = dict(
                schema_version=1,
                protocol="real_robot_deploy_v1",
                reference_stage="after_transition_planning",
                wrist_defaults_29=[0] * 29,
                plan_provenance={
                    "task_plan": "plan.json",
                    "task_plan_sha256": sha256(base / "plan.json"),
                },
                segments=rows,
                routes=[
                    dict(
                        source_tracker="gmt_g1",
                        target_tracker="sonic_g1",
                        source_asset="a0",
                        target_asset="a1",
                    )
                ],
            )
            (base / "recipe.yaml").write_text(yaml.safe_dump(recipe))
            bundle = prepare(base / "recipe.yaml", base / "bundle")
            with patch("deploy.runner.Writer", TestWriter), patch(
                "deploy.runner.load_policies", return_value=policies
            ), patch("deploy.audit.preflight", return_value={"errors": []}):
                result = run(base / "config.yaml", bundle, base / "run", "real_robot_deploy_v1")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["frames"], 120)
            records = [
                json.loads(line) for line in (base / "run/control.jsonl").read_text().splitlines()
            ]
            switches = [r for r in records if r["event"].get("switch_committed")]
            self.assertEqual(len(switches), 1)
            self.assertEqual(switches[0]["event"]["tracker"], "sonic_g1")
            self.assertEqual(
                json.loads((base / "run/writer_summary.json").read_text())["fault"], None
            )


class NativeSonicTests(unittest.TestCase):
    def test_only_g1_fields_populated_and_previous_actions_remain_historical(self):
        from deploy.sonic_contract import OFFSETS, REQUIRED, verify_layout
        from deploy.config import resolve_path

        profile = load_profile("configs/trackers/sonic_g1.yaml", "sonic_g1")
        verify_layout(resolve_path(profile["checkpoint"]).parent / "observation_config.yaml")
        p = SonicPolicy(profile)
        ref = PreparedReference(
            np.tile([0, 0, 0.9], (60, 1)),
            np.tile([1, 0, 0, 0], (60, 1)),
            np.tile(p.default, (60, 1)),
        )
        s = SensorState(0.0, 0, p.default, np.zeros(29), [1, 0, 0, 0], np.zeros(3))
        previous = JointCommand(p.default, p.kp, p.kd)
        p.warm([(s, previous)] * 10)
        obs = p.encoder_observation(s, ref, 0)
        for key, sl in OFFSETS.items():
            if key not in REQUIRED:
                np.testing.assert_array_equal(obs[sl], 0)
        p.last_action[:] = 3
        p.decoder_observation(s, np.zeros(64))
        p.last_action[:] = 7
        second = p.decoder_observation(s, np.zeros(64))
        history = second[674:964].reshape(10, 29)
        np.testing.assert_array_equal(history[-2], 3)
        np.testing.assert_array_equal(history[-1], 7)


if __name__ == "__main__":
    unittest.main()
