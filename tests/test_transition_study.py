import importlib.util
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from execution_runtime.transition.baselines import BaselineTransitionPlanner
from execution_runtime.transition.registry import TransitionSpec
from execution_runtime.validation.transition_metrics import tracking_errors, seam_metrics
from task_plan.lexicon_planner import plan_phrases


class TransitionStudyTest(unittest.TestCase):
    def test_prompt_only_and_unknown_rejected(self):
        self.assertEqual(plan_phrases("Stand, then wave.", {"stand":"s", "wave":"w"}), ["s","w"])
        with self.assertRaises(ValueError):
            plan_phrases("Fly.", {"stand":"s"})

    def test_root_relative_errors_and_units(self):
        reference = np.zeros((3,2,3))
        executed = reference.copy()
        executed[:,:,0] = np.arange(3)[:,None]*.02
        position, velocity = tracking_errors(executed,reference,.02)
        np.testing.assert_allclose(position,[0,.02,.04])
        np.testing.assert_allclose(velocity,1)
        seam = seam_metrics(np.array([[0.],[.2]]),np.array([[0.],[2.]]),1,.02)
        self.assertAlmostEqual(seam["position_jump_rad"],.2)
        self.assertAlmostEqual(seam["window_mean_abs_acceleration_rad_s2"],100)

    def test_direct_has_no_inserted_frames(self):
        planner = BaselineTransitionPlanner("direct",None)
        plan = planner.plan(TransitionSpec("a","b","interpolation"),None,None,None,SimpleNamespace(start_frame=0))
        self.assertEqual(plan.spec.mode,"direct")
        self.assertEqual(plan.decision,"direct")

    def test_motion_matching_uses_shared_pool_pose_distance(self):
        def motion(name,value):
            return SimpleNamespace(asset_id=name,qpos=np.full((5,9),value),num_frames=5,
                                   boundaries=SimpleNamespace(default_start_frame=0,default_end_frame=5))
        adapter=SimpleNamespace(load_skill=lambda name:motion(name, {"near":.1,"far":2.}[name]))
        planner=BaselineTransitionPlanner("motion_matching",adapter,["far","near"])
        plan=planner.plan(TransitionSpec("a","b","interpolation"),
                          SimpleNamespace(dof_pos=np.zeros(2)),None,
                          SimpleNamespace(dof_pos=np.zeros((5,2))),SimpleNamespace(start_frame=0))
        self.assertEqual(plan.spec.bridge_skill,"near")
        self.assertEqual(plan.diagnostics["candidate_ids"],["far","near"])

    def test_motion_matching_searches_shared_frame_windows(self):
        motion=SimpleNamespace(asset_id="asset",qpos=np.zeros((5,9)),num_frames=5,
                  boundaries=SimpleNamespace(default_start_frame=0,default_end_frame=5))
        motion.qpos[0,7:]=3
        motion.qpos[4,7:]=4
        adapter=SimpleNamespace(load_skill=lambda name:motion)
        planner=BaselineTransitionPlanner("motion_matching",adapter,["c"],
                                          windows={"c":{"entry":[0,1],"exit":[3,4]}})
        plan=planner.plan(TransitionSpec("a","b","interpolation"),
             SimpleNamespace(dof_pos=np.zeros(2)),None,
             SimpleNamespace(dof_pos=np.zeros((5,2))),SimpleNamespace(start_frame=0))
        self.assertEqual(plan.diagnostics["selected_transitions"][0]["entry_frame"],1)
        self.assertEqual(plan.diagnostics["selected_transitions"][0]["exit_frame"],3)

    def test_reject_and_unreached_boundaries_preserved(self):
        path=Path(__file__).resolve().parents[1]/"scripts/tools/run_transition_study.py"
        spec=importlib.util.spec_from_file_location("transition_study",path)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        recorder=SimpleNamespace(samples=[],segments=[],attempts=[dict(index=1,decision="reject",sample_index=0)])
        success,boundaries,metrics,arrays=module.evaluate(recorder,["a","b","c"],{})
        self.assertFalse(success)
        self.assertTrue(boundaries[0]["attempted"])
        self.assertTrue(boundaries[0]["rejected"])
        self.assertFalse(boundaries[1]["attempted"])
        self.assertIsNone(metrics["sequence_mpjpe_m"])


if __name__=="__main__":
    unittest.main()
