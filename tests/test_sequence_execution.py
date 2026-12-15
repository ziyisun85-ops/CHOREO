"""Synthetic telemetry tests only; these are not physical experiment evidence."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from execution_runtime.validation.sequence_execution import SequenceCapture


class SequenceExecutionTest(unittest.TestCase):
    def test_canonical_native_telemetry_maps_positions_and_velocities_by_name(self):
        from execution_runtime.g1_joints import G1_29_JOINT_NAMES
        from execution_runtime.validation.skill_execution import SkillTrajectory
        links = "".join(f'<body><joint name="{name}" type="hinge"/><geom type="sphere" size=".01"/>'
                        for name in reversed(G1_29_JOINT_NAMES))
        xml = '<mujoco><worldbody><body><freejoint/><geom type="sphere" size=".01"/>'+links+'</body>'*29+'</body></worldbody></mujoco>'
        model = mujoco.MjModel.from_xml_string(xml)
        with TemporaryDirectory() as directory:
            trace = SkillTrajectory.__new__(SkillTrajectory)
            trace.adapter = SimpleNamespace(spec=SimpleNamespace(adapter_type="twist2"))
            trace.model, trace.dt = model, .01
            trace.native_path = Path(directory)/"native.npz"
            q = np.r_[0, 0, .8, 1, 0, 0, 0, np.arange(29)][None]
            v = np.r_[np.zeros(6), np.arange(29)+.5][None]
            np.savez(trace.native_path, evaluation_qpos=q, reference_qpos=q,
                     evaluation_qvel=v, control_dt=.01)
            captured = []
            trace.record = lambda *values: captured.append(values)
            trace.finish_external()
            np.testing.assert_array_equal(captured[0][0][7:], np.arange(29)[::-1])
            np.testing.assert_array_equal(captured[0][2][6:], (np.arange(29)+.5)[::-1])

    def capture(self, directory, error):
        model = mujoco.MjModel.from_xml_path(str(Path(__file__).resolve().parents[1] / "assets/robots/g1/g1.xml"))
        n = len(error)
        actual, reference = np.zeros((n, 24, 3)), np.zeros((n, 24, 3))
        actual[:, 1:, 0] = np.asarray(error)[:, None]
        qpos = np.repeat(model.qpos0[None], n, axis=0)
        qpos[:, 2] = .8
        trace = SimpleNamespace(actual=actual, target=reference, qpos=qpos, ref_qpos=qpos.copy(),
                                qvel=np.zeros((n, model.nv)), torso_tilt_deg=np.zeros(n), model=model, dt=.02)
        capture = SequenceCapture.__new__(SequenceCapture)
        capture.directory = Path(directory)
        capture.traces = [{"trace": trace, "kind": "skill", "action": "a", "segment_id": "a",
                           "tracker_id": "gmt", "planned_frames": n}]
        capture.segments = [{"kind": "skill", "action": "a", "success": True, "reason": None, "trace_indices": [0]}]
        capture.attempts = []
        return capture

    def test_maximum_error_not_mean_decides_tracking(self):
        with TemporaryDirectory() as directory:
            result = self.capture(directory, [0, 0, .31]).evaluate(["a"])
            self.assertAlmostEqual(result["metrics"]["sequence_mpjpe_m"], .31/3)
            self.assertAlmostEqual(result["metrics"]["e_max_m"], .31)
            self.assertFalse(result["success"])
            result = self.capture(directory, [.3, .3, .3]).evaluate(["a"])
            self.assertTrue(result["success"])

    def test_reject_unreached_and_missing_prefix_keep_planned_boundaries(self):
        with TemporaryDirectory() as directory:
            capture = self.capture(directory, [0, 0, 0])
            capture.attempts = [{"index": 1, "trace_index": 1, "decision": "reject", "reason": "no_bridge"}]
            result = capture.evaluate(["a", "b", "c"])
            first, second = result["boundaries"]
            self.assertTrue(first["attempted"] and first["reject"])
            self.assertFalse(first["transition_success"])
            self.assertFalse(second["attempted"])
            self.assertEqual(result["metrics"]["observed_frames"], 3)
            self.assertFalse(result["success"])
            capture.traces, capture.segments, capture.attempts = [], [], []
            result = capture.evaluate(["a", "b"])
            self.assertIsNone(result["metrics"]["sequence_mpjpe_m"])
            self.assertEqual(result["metrics"]["observed_frames"], 0)

    def test_shared_fall_persistence(self):
        with TemporaryDirectory() as directory:
            capture = self.capture(directory, [0]*6)
            capture.traces[0]["trace"].torso_tilt_deg = [121]*4+[0]*2
            self.assertFalse(capture.evaluate(["a"])["fall"])
            capture.traces[0]["trace"].torso_tilt_deg = [121]*5+[0]
            self.assertTrue(capture.evaluate(["a"])["fall"])


if __name__ == "__main__":
    unittest.main()
