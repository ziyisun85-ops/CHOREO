from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import yaml
from execution_runtime.g1_joints import GMT_INDICES
from execution_runtime.orchestrator import HarnessOrchestrator
from execution_runtime.robot_state import RobotState, KinematicFrame
from execution_runtime.tracker.registry import configure_tracker_selection
from execution_runtime.tracker.trajectory import aligned_g1_trace
from execution_runtime.tracker.worker import Worker
from execution_runtime.transition.builder import TransitionBuilder
from execution_runtime.transition.registry import TransitionSpec
from execution_runtime.validation.transition_metrics import fall_events

ROOT=Path(__file__).resolve().parents[1]


class TransitionAutoTrackerTest(unittest.TestCase):
    def test_auto_keeps_same_candidate_set_for_every_transition_method(self):
        base=yaml.safe_load((ROOT/"configs/harness.yaml").read_text())
        automatic=configure_tracker_selection(base,"auto")
        self.assertEqual(automatic["trackers"]["enabled_tracker_ids"],base["trackers"]["enabled_tracker_ids"])
        # Paper Eq. (2): one tracker per instruction, no in-sequence switching.
        self.assertFalse(automatic["tracker_routing"]["autonomous"])
        self.assertEqual(automatic["tracker_routing"]["mode"],"evidence_lexicographic")
        self.assertEqual(automatic["tracker_routing"]["max_switches_per_sequence"],0)
        self.assertNotIn("single_tracker_id",automatic["tracker_routing"])
        legacy=configure_tracker_selection(base,"risk_aware")
        self.assertEqual(legacy["trackers"]["enabled_tracker_ids"],base["trackers"]["enabled_tracker_ids"])
        self.assertTrue(legacy["tracker_routing"]["require_validated_handoff_routes"])
        single=configure_tracker_selection(base,"sonic_g1")
        self.assertEqual(single["trackers"]["enabled_tracker_ids"],["sonic_g1"])
        self.assertFalse(base["tracker_routing"]["autonomous"])

    def test_native_100hz_trace_maps_named_joints_and_clock(self):
        actual=np.zeros((4,36));actual[:,3]=1
        actual[:,7:]=np.arange(29)[None,:]+np.arange(4)[:,None]
        reference=actual.copy();reference[:,7:]+=.25
        trace=dict(evaluation_qpos=actual,evaluation_qvel=np.ones((4,35)),reference_qpos=reference,control_dt=.01)
        result=aligned_g1_trace(trace)
        np.testing.assert_allclose(result["time"],[.02,.04])
        np.testing.assert_allclose(result["q"],actual[[1,3],7:][:,GMT_INDICES])
        np.testing.assert_allclose(result["ref_q"]-result["q"],.25)
        self.assertEqual(result["qpos"].shape,(2,30))
        with self.assertRaises(ValueError):aligned_g1_trace(dict(qpos=actual))

    def test_worker_telemetry_preserves_actual_reference_pairing(self):
        worker=Worker.__new__(Worker);worker._record_trajectory=True
        actual=np.zeros((3,36));velocity=np.zeros((3,35));reference=np.ones((4,36))
        with patch("execution_runtime.tracker.worker._tracking_metrics",return_value={"completed":True}):
            result=worker._tracking_metrics(actual,velocity,reference,None,None,.01)
        self.assertTrue(result["completed"])
        np.testing.assert_array_equal(worker._aligned_trajectory["reference_qpos"],reference[:3])
        self.assertEqual(float(worker._aligned_trajectory["control_dt"]),.01)

    def test_each_boundary_refreshes_live_state_without_reference_teleport(self):
        a,b=object(),object()
        with patch.object(HarnessOrchestrator,"_get_robot_state",side_effect=[a,b]) as provider:
            harness=HarnessOrchestrator.__new__(HarnessOrchestrator)
            harness.config={"matching":{"live_state_before_transition":True}}
            self.assertIs(harness._refresh_transition_state(None),a)
            self.assertIs(harness._refresh_transition_state(a),b)
            self.assertEqual(provider.call_count,2)
            harness.config["matching"]["live_state_before_transition"]=False
            self.assertIs(harness._refresh_transition_state(a),a)
            self.assertEqual(provider.call_count,2)

    def test_hermite_starts_at_measured_pose_and_uses_measured_velocity(self):
        state=RobotState(np.array([1.,2.,.8]),np.array([1.,0.,0.,0.]),np.array([.5,-.5]),
                         np.array([.2,0.,0.]),np.array([0.,0.,.1]),np.array([.4,-.2]))
        target=KinematicFrame(np.array([0.,0.,.9]),np.array([0.,0.,0.,1.]),np.array([1.,1.]))
        motion=SimpleNamespace(dof_pos=np.zeros((2,2)))
        spec=TransitionSpec("a","b","interpolation",interpolation_mode="hermite")
        builder=TransitionBuilder(None,None)
        def build():return builder._build_interp_frames(spec,state,target,motion,0,12,30,
                             target_velocities=(np.zeros(3),np.zeros(3),np.zeros(2)))
        frames=build()
        np.testing.assert_allclose(frames.root_pos[0],state.root_pos)
        np.testing.assert_allclose(frames.dof_pos[0],state.dof_pos)
        original=frames.dof_pos.copy();state.dof_vel[:]=0
        self.assertGreater(np.max(np.abs(build().dof_pos[1:-1]-original[1:-1])),1e-4)

    def test_sustained_fall_uses_shared_50hz_evaluation(self):
        np.testing.assert_array_equal(fall_events([.5]*7,[0,80,80,80,80,80,0]),
                                      [False,False,False,False,False,True,False])


if __name__=="__main__":unittest.main()
