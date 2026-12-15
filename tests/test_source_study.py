import unittest
from types import SimpleNamespace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from execution_runtime.validation.skill_execution import skill_metrics, expected_control_steps, SkillTrajectory
from scripts.tools.run_source_study import check_skill


class SourceStudyTests(unittest.TestCase):
    def test_external_fall_contract_retains_default_and_counts_streak(self):
        from execution_runtime.tracker.worker import Worker
        worker=Worker.__new__(Worker)
        low=np.array([0.,0.,.1,1.,0.,0.,0.])
        self.assertTrue(worker._evaluation_fall(low))
        worker._evaluation_fall_config=dict(min_root_height=.2,max_body_tilt=75.,consecutive_frames=5)
        self.assertEqual([worker._evaluation_fall(low) for _ in range(5)],[False,False,False,False,True])
        good=low.copy();good[2]=.8
        self.assertFalse(worker._evaluation_fall(good))
        self.assertFalse(worker._evaluation_fall(low))

    def test_external_recording_uses_backend_aligned_reference(self):
        import mujoco
        from execution_runtime.g1_joints import G1_29_JOINT_NAMES
        body='<body><freejoint/><geom type="sphere" size=".1"/>'
        for name in G1_29_JOINT_NAMES:
            body+='<body pos="0 0 .1"><joint name="'+name+'"/><geom type="sphere" size=".02"/>'
        model=mujoco.MjModel.from_xml_string('<mujoco><worldbody>'+body+'</body>'*30+'</worldbody></mujoco>')
        with TemporaryDirectory() as folder:
            path=Path(folder)/'native.npz'
            actual=np.tile(model.qpos0,(2,1));target=actual.copy();target[:,0]=.123
            np.savez(path,qpos=actual-100,evaluation_qpos=actual,reference_qpos=target,
                     evaluation_qvel=np.zeros((2,35)),control_dt=.02)
            recorder=SkillTrajectory.__new__(SkillTrajectory)
            recorder.adapter=SimpleNamespace(spec=SimpleNamespace(adapter_type='mimiclite',control_frequency_hz=50))
            recorder.native_path=path;recorder.dt=.02;recorder.model=model;recorder.reference=None
            recorded=[];recorder.record=lambda q,r,v:recorded.append((q,r,v))
            recorder.finish_external()
            self.assertEqual(len(recorded),2)
            np.testing.assert_array_equal(recorded[0][0],actual[0])
            self.assertAlmostEqual(recorded[0][1][0],.123)
            self.assertEqual(recorded[0][2].shape,(35,))

    def test_complete_step_count_uses_sampler_duration(self):
        from execution_runtime.canonical import CanonicalReference
        ref = CanonicalReference(fps=30, root_pos=np.zeros((30,3)),
            root_rot=np.tile([0,0,0,1],(30,1)), dof_pos=np.zeros((30,29)))
        spec = SimpleNamespace(adapter_type="gmt",control_frequency_hz=50)
        self.assertEqual(expected_control_steps(ref,spec),49)

    def test_native_reset_frame_is_not_an_executed_interval(self):
        from unittest.mock import patch
        with patch('execution_runtime.tracker.external.reference_to_g1_29',return_value={'qpos':np.zeros((10,36))}):
            for adapter,expected in [('opentrack',9),('humanoid_gpt',9),('sonic',10),('mimiclite',10),('twist2',10)]:
                self.assertEqual(expected_control_steps(None,SimpleNamespace(adapter_type=adapter,control_frequency_hz=50)),expected)

    def test_frozen_tracker_profile_is_explicit_and_needs_no_physics(self):
        from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
        profile = Path(__file__).resolve().parents[1] / "configs/trackers/gmt_g1.yaml"
        runner = GMTTrackingRunner(gmt_root=profile.parents[2], robot="g1", device="cpu",
                                   tracker_spec_path=profile, render=False)
        self.assertEqual(runner.num_dofs, 23)
        self.assertFalse(runner.initialized)
        self.assertEqual(Path(runner.tracker_spec.profile_path), profile)

    def test_global_translation_is_distinct_from_relative_error(self):
        ref = np.zeros((4, 3, 3))
        ref[:, 1, 2], ref[:, 2, 0] = 1, 1
        actual = ref + np.array([2., 0, 0])
        result = skill_metrics(actual, ref, .02)
        self.assertAlmostEqual(result["mpjpe_m"], 0)
        self.assertAlmostEqual(result["global_mpjpe_m"], 2)
        self.assertAlmostEqual(result["velocity_error_mps"], 0)

    def test_body_velocity_and_max_frame_error(self):
        ref = np.zeros((3, 2, 3))
        actual = ref.copy()
        actual[:, 1, 0] = [0, .1, .2]
        result = skill_metrics(actual, ref, .1)
        self.assertAlmostEqual(result["e_max_m"], .2)
        self.assertAlmostEqual(result["mpjpe_m"], .1)
        self.assertAlmostEqual(result["velocity_error_mps"], 1)

    def test_single_frame_has_no_invented_velocity(self):
        result = skill_metrics(np.zeros((1, 2, 3)), np.zeros((1, 2, 3)), .02)
        self.assertIsNone(result["velocity_error_mps"])
        self.assertIsNone(result["root_velocity_error_mps"])

    def test_nan_and_mismatched_traces_rejected(self):
        for actual in (np.full((2, 2, 3), np.nan), np.zeros((3, 2, 3))):
            with self.assertRaises(ValueError):
                skill_metrics(actual, np.zeros((2, 2, 3)), .02)

    def test_missing_contact_is_not_structure_success(self):
        qpos = np.zeros((2, 30)); qpos[:, 6] = 1
        skill = SimpleNamespace(fps=30, num_frames=2, robot="g1", units="meters_radians",
            qpos=qpos, qvel=np.zeros((2, 29)), root_rot=qpos[:, 3:7], features={},
            source=SimpleNamespace(metadata={}))
        with self.assertRaisesRegex(ValueError, "contact"):
            check_skill(skill)


if __name__ == "__main__":
    unittest.main()
