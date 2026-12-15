import unittest
import tempfile
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from execution_runtime.canonical import CanonicalRobotState
from execution_runtime.tracker.external import ExternalTrackerAdapter
from scripts.tools.commission_tracker_routing import quality, Commissioning, evaluate_case, handoff_key
from execution_runtime.tracker.registry import CompatibilityMatrix
from execution_runtime.tracker.adapter import load_tracker_spec


class TrackerCommissioningTest(unittest.TestCase):
    def test_handoff_identity_does_not_depend_on_score_rounding(self):
        pair=dict(source_asset='a',target_asset='b',source_action='walk',target_action='stand',
                  source_tracker='gmt_g1',target_tracker='sonic_g1',gain=.1)
        original=handoff_key(pair);pair['gain']=.10000000000000002
        self.assertEqual(handoff_key(pair),original)
        pair['target_tracker']='opentrack_g1'
        self.assertNotEqual(handoff_key(pair),original)

    def test_parallel_processes_reuse_existing_trials_without_shared_writes(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);jobs=[]
            for index in range(2):
                task=dict(task_id=f'unit_{index}',sequence_length=1,actions=['dummy'])
                evidence=root/'case/episodes/choreo'/task['task_id']/'101'
                evidence.mkdir(parents=True)
                row=dict(trial_key=task['task_id'],success=True,fall=False,failure_category=None,evidence_dir=str(evidence))
                (evidence/'episode.json').write_text(json.dumps(row))
                (evidence/'segments.json').write_text('[]')
                jobs.append(dict(case=str(root/'case'),task=task,seed=101))
            job=Commissioning.__new__(Commissioning);job.workers=2;job.out=root
            job.cores=sorted(os.sched_getaffinity(0) if hasattr(os,'sched_getaffinity') else range(os.cpu_count() or 1))[:2];job.guard={}
            observed=[];job.run_trials(jobs,lambda spec,row,segments:observed.append(row['trial_key']))
            self.assertEqual(set(observed),{'unit_0','unit_1'})
            recorded=[json.loads(x) for x in (root/'raw_validation_trials.jsonl').read_text().splitlines()]
            self.assertEqual(len(recorded),2)
            job.record_row(recorded[0])
            self.assertEqual(len((root/'raw_validation_trials.jsonl').read_text().splitlines()),2)
            metadata=list((root/'workers').glob('*/metadata.json'))
            self.assertTrue(metadata)
            for path in metadata:
                record=json.loads(path.read_text())
                if hasattr(os,'sched_setaffinity'):  # CPU pinning is Linux-only
                    self.assertEqual(len(record['cpu_affinity']),1)
                self.assertEqual(record['CUDA_VISIBLE_DEVICES'],'')
                self.assertEqual(record['JAX_PLATFORMS'],'cpu')

    def test_trial_lock_reuses_a_completed_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory);case=root/'case';case.mkdir()
            (case/'manifest.json').write_text('{}')
            task=dict(task_id='unit',sequence_length=1,actions=['dummy'])
            evidence=case/'episodes/choreo/unit/101'
            row=dict(trial_key='unit',success=True,fall=False,failure_category=None,evidence_dir=str(evidence))
            def fake_trial(*args):
                evidence.mkdir(parents=True)
                (evidence/'episode.json').write_text(json.dumps(row))
                return row
            spec=dict(case=str(case),task=task,seed=101)
            with patch('scripts.tools.commission_tracker_routing.study.trial',side_effect=fake_trial) as trial:
                self.assertTrue(evaluate_case(spec,{},root/'workers')[2])
                self.assertFalse(evaluate_case(spec,{},root/'workers')[2])
                self.assertEqual(trial.call_count,1)

    def test_calibration_updates_existing_matrix_interface(self):
        with tempfile.TemporaryDirectory() as directory:
            (Path(directory)/'manifest.json').write_text('{}')
            job=Commissioning.__new__(Commissioning)
            job.matrix_path=Path(directory)/'matrix.json'
            job.assets={'asset':dict(action='walk',fingerprint='fingerprint')}
            job.trackers=['gmt_g1']
            profile=load_tracker_spec('configs/trackers/gmt_g1.yaml')
            job.registry=SimpleNamespace(get=lambda tracker:profile)
            job.status=lambda **kwargs:None
            job.case=lambda tracker,seed:(Path(directory),{})
            row=dict(success=True,fall=False,trial_key='calibration')
            segments=[dict(kind='skill',mean_maje_rad=.03,tracker_report=dict(attempts=[
                dict(real_playback=True,quality_admitted=True,foot_slip_mean_mps=.01,
                     joint_limit_violation_frame_ratio=0.)]))]
            job.episode=lambda *args:(row,segments)
            with patch('scripts.tools.commission_tracker_routing.SEEDS',(101,)):
                job.calibrate()
            record=CompatibilityMatrix(job.matrix_path).records('asset','fingerprint')['gmt_g1']
            self.assertEqual(record['runs'],1)
            self.assertEqual(record['admitted_runs'],1)

    def test_quality_requires_observed_pass_and_real_completed_switch(self):
        row=dict(success=True,fall=False,tracker_switches_completed=0)
        segments=[dict(tracker_report=dict(attempts=[dict(real_playback=True,quality_admitted=True)]))]
        self.assertTrue(quality(row,segments))
        self.assertFalse(quality(row,segments,handoff=True))
        row['tracker_switches_completed']=1
        self.assertTrue(quality(row,segments,handoff=True))
        segments[0]['tracker_report']['attempts'][0]['quality_admitted']=False
        self.assertFalse(quality(row,segments,handoff=True))
        self.assertFalse(quality(row,[]))

    def test_velocity_impulse_uses_measured_state_and_preserves_pose(self):
        adapter=ExternalTrackerAdapter.__new__(ExternalTrackerAdapter)
        state=CanonicalRobotState(np.array([1.,2.,.8]),np.array([1.,0,0,0]),np.ones(29),
            np.array([.1,.2,.3]),np.zeros(3),np.zeros(29))
        adapter._state=state
        result=adapter.apply_perturbation(dict(kind='velocity',direction=[0,2,0],magnitude=.02))
        np.testing.assert_allclose(adapter.get_state().root_lin_vel,[.1,.22,.3])
        np.testing.assert_allclose(state.root_lin_vel,[.1,.2,.3])
        np.testing.assert_array_equal(adapter.get_state().dof_pos,state.dof_pos)
        self.assertEqual(result['kind'],'velocity')
        with self.assertRaises(ValueError):adapter.apply_perturbation(dict(kind='velocity',direction=[0,0,0]))
        with self.assertRaises(ValueError):adapter.apply_perturbation(dict(kind='pose'))


if __name__=='__main__':unittest.main()
