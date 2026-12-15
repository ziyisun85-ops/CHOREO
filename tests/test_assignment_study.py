import importlib.util
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from execution_runtime.validation.assignment_metrics import (
    assignment_stability, body_tracking, fall_evidence, random_assignment, summarize)
from execution_runtime.tracker.assignment import (
    SkillAssignmentRouter, AssignmentRejected, FixedTrackerValidationAdapter,
    rank_skill_trackers, summarize_skill_validation)

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("assignment_study", ROOT/"scripts/tools/run_assignment_study.py")
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class AssignmentStudyTest(unittest.TestCase):
    def test_root_translation_removed_root_not_in_denominator(self):
        reference = np.zeros((3, 3, 3))
        actual = reference+10
        actual[:, 1:, 0] += np.arange(3)[:, None]*.02
        result = body_tracking(actual, reference, .02)
        self.assertAlmostEqual(result["mpjpe_m"], .02)
        self.assertAlmostEqual(result["e_max_m"], .04)
        self.assertAlmostEqual(result["velocity_error_mps"], 1)

    def test_single_frame_and_invalid_trace(self):
        result = body_tracking(np.zeros((1,2,3)),np.zeros((1,2,3)),.02)
        self.assertIsNone(result["velocity_error_mps"])
        for bad in (np.zeros((0,2,3)),np.full((2,2,3),np.nan),np.zeros((2,2,2))):
            with self.assertRaises(ValueError):
                body_tracking(bad,bad,.02)

    def test_random_assignment_independent_of_order_and_global_rng(self):
        choices = {"b":["sonic","gmt"],"a":["gmt"]}
        first = random_assignment(choices,123)
        np.random.seed(99)
        self.assertEqual(first,random_assignment({"a":["gmt"],"b":["gmt","sonic"]},123))
        self.assertEqual(first["a"],"gmt")
        with self.assertRaises(ValueError):
            random_assignment({"a":[]},123)

    def test_stability_all_ten_pairs_and_no_silent_missing_assets(self):
        groups = [{"a":"gmt","b":"sonic"} for _ in range(5)]
        result = assignment_stability(groups)
        self.assertEqual(result["pairs"],10)
        self.assertEqual(result["mean_percent"],100)
        with self.assertRaises(ValueError):
            assignment_stability([groups[0],{"a":"gmt"}])

    def test_missing_trials_and_failed_prefixes_keep_full_denominator(self):
        rows = [dict(trial_key="a",success=True,fall=False,metrics={"mpjpe_m":.1,"velocity_error_mps":1}),
                dict(trial_key="b",success=False,fall=True,failure_category="physical",
                     metrics={"mpjpe_m":.3,"velocity_error_mps":3})]
        result = summarize(rows,4)
        self.assertEqual(result["ssr_percent"],25)
        self.assertEqual(result["fall_rate_percent"],25)
        self.assertAlmostEqual(result["mpjpe_m"],.2)
        self.assertEqual(result["missing"],2)
        self.assertFalse(result["complete"])
        with self.assertRaises(ValueError):
            summarize([rows[0],rows[0]],4)

    def test_job_counts_validation_separation_and_base_reuse(self):
        import yaml
        with TemporaryDirectory() as directory:
            out = Path(directory)
            c = yaml.safe_load((ROOT/"configs/studies/tracker_assignment.yaml").read_text())
            study.write(out/"study.json",c)
            tasks = [{"task_id":f"{length}_{i}","sequence_length":length,"prompt":"unused",
                      "actions":["a"]*length} for length in c["lengths"] for i in range(100)]
            study.write(out/"tasks.json",tasks)
            study.write(out/"assets.json",{"a":{"asset_id":"asset"},"alias":{"asset_id":"asset"}})
            study.write(out/"manifest.json",{"methods":[f"fixed:{t}" for t in c["trackers"]]+["random","choreo"]})
            base = list(study.jobs(out,"test"))
            sensitivity = list(study.jobs(out,"sensitivity"))
            validation = list(study.jobs(out,"validation"))
            self.assertEqual(len(base),12000)
            self.assertEqual(len(sensitivity),40000)
            self.assertEqual(len(validation),400)
            keys = {study.key(j) for j in base}
            self.assertEqual(len(keys),12000)
            self.assertEqual(len(keys & {study.key(j) for j in sensitivity}),2000)
            self.assertFalse(keys & {study.key(j) for j in validation})
            self.assertFalse(set(c["rollout_seeds"]) & {j["seed"] for j in validation})

    def test_nine_tracker_design_uses_same_fixed_rows_for_both_formal_tables(self):
        import yaml
        with TemporaryDirectory() as directory:
            out = Path(directory)
            c = yaml.safe_load((ROOT/"configs/studies/tracker_assignment_9trackers.yaml").read_text())
            self.assertEqual(len(c["trackers"]),9)
            self.assertEqual(len(set(c["trackers"])),9)
            study.write(out/"study.json",c)
            study.write(out/"tasks.json",[
                {"task_id":f"{length}_{i}","sequence_length":length,"prompt":"unused",
                 "actions":["a"]*length} for length in c["lengths"] for i in range(100)])
            study.write(out/"assets.json",{"a":{"asset_id":"one"}})
            methods=[f"fixed:{t}" for t in c["trackers"]]+["random","choreo"]
            study.write(out/"manifest.json",{"methods":methods})
            base=list(study.jobs(out,"test"))
            self.assertEqual(len(base),22000)
            self.assertEqual(len({study.key(j) for j in base}),22000)
            self.assertEqual(len(list(study.jobs(out,"validation"))),900)
            self.assertEqual({j["method"] for j in base},set(methods))
            self.assertEqual({j["sequence_length"] for j in base},{2,3,5,8})
            self.assertEqual(len(list(study.jobs(out,"sensitivity"))),40000)

    def test_duplicate_worker_records_are_rejected(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            for worker in ("a","b"):
                path = out/"workers"/worker/"raw.jsonl"
                path.parent.mkdir(parents=True)
                path.write_text(json.dumps({"trial_key":"same"})+"\n")
            with self.assertRaises(ValueError):
                study.records(out)

    def test_assignments_use_validation_only_and_never_overwrite_frozen_inputs(self):
        import yaml
        with TemporaryDirectory() as directory:
            out = Path(directory)
            config = yaml.safe_load((ROOT/"configs/studies/tracker_assignment.yaml").read_text())
            config["trackers"] = ["gmt_g1","sonic_g1","twist2_g1","opentrack_g1"]
            study.write(out/"study.json",config)
            study.write(out/"assets.json",{"wave":{"asset_id":"a","fingerprint":"frozen"}})
            (out/"harness.yaml").write_text(yaml.safe_dump({"tracker_routing":{"autonomous":True}}))
            path = out/"workers/validation/raw.jsonl"
            path.parent.mkdir(parents=True)
            rows = [{**j,"trial_key":study.key(j),"completed":True,"fall":False,
                     "success":j["method"] == "fixed:gmt_g1", "elapsed_s":1,
                     "metrics":{"mpjpe_m":.1,"velocity_error_mps":.2},
                     "tracking_error_mean":.1,"foot_slip_mean_mps":.01,
                     "joint_limit_violation_frame_ratio":0}
                    for j in study.jobs(out,"validation")]
            # A test record preferring SONIC must have no influence.
            rows.append({"phase":"test","trial_key":"test-only","success":True,
                         "method":"fixed:sonic_g1"})
            path.write_text("".join(json.dumps(row)+"\n" for row in rows))
            study.freeze_assignments(out)
            assignments = study.load(out/"assignments.json")
            self.assertTrue(all(a["choreo"] == {"a":"gmt_g1"} for a in assignments.values()))
            self.assertEqual(assignments["v3_g0"]["validation_cost_s"],12)
            comparison=study.load(out/"rule_comparison.json")
            self.assertFalse(comparison["test_results_used"])
            self.assertEqual(comparison["selected_rule"],"success_then_tracking")
            self.assertEqual(study.load(out/"matrices/v20_g4.json")["skills"]["a"]["trackers"]["sonic_g1"]["runs"],20)
            study.freeze_assignments(out)
            original = (out/"assignments.json").read_bytes()
            study.write(out/"matrices/v3_g0.json",{"conflict":True})
            with self.assertRaisesRegex(ValueError,"already exists and differs"):
                study.freeze_assignments(out)
            self.assertEqual((out/"assignments.json").read_bytes(),original)

    def test_frozen_router_retains_directed_admission_checks(self):
        # Exercise the real shared optimizer with deterministic candidate scores.
        router = object.__new__(SkillAssignmentRouter)
        router.assignments = {"a":"gmt","b":"sonic"}
        router.routing_config = {"mode":"sequence_risk_aware","autonomous":True,
            "max_switches_per_sequence":7,"min_dwell_segments":1,
            "preferred_tracker_bonus":0,"execution_protocol":"one_shot"}
        router.matrix = SimpleNamespace(read_only=True)
        router.registry = SimpleNamespace(default_tracker_id="gmt")
        router._handoff_cost = lambda *args:0
        router._autonomous_edge_allowed = lambda previous,current,*args: previous == current
        def scores(**kwargs):
            return [{"tracker_id":t,"utility":1,"uncertainty":0,"profile":None}
                    for t in kwargs["allowed_tracker_ids"]]
        router._candidate_scores = scores
        segments = [{"asset_id":"a"},{"asset_id":"b"}]
        with self.assertRaisesRegex(AssignmentRejected,"Directed handoff not admitted"):
            router.plan_sequence(segments)
        router._autonomous_edge_allowed = lambda *args:True
        self.assertEqual(router.plan_sequence(segments)["planned_tracker_path"],["gmt","sonic"])

    def test_native_sonic_trace_uses_named_joints_without_physics(self):
        import yaml
        scene = ROOT/"external_baselines/sonic/gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml"
        if not scene.exists():
            self.skipTest("SONIC robot model not shipped (external baseline)")
        from execution_runtime.canonical import CanonicalReference
        from execution_runtime.tracker.external import reference_to_g1_29
        with TemporaryDirectory() as directory:
            out = Path(directory)
            profile = yaml.safe_load((ROOT/"configs/trackers/sonic_g1.yaml").read_text())
            adapter = SimpleNamespace(spec=SimpleNamespace(name="sonic_g1",adapter_type="sonic",
                robot_model=profile["robot_model"],control_frequency_hz=50))
            reference = CanonicalReference(fps=50,root_pos=np.tile([0,0,.8],(3,1)),
                root_rot=np.tile([0,0,0,1],(3,1)),dof_pos=np.zeros((3,23)))
            def track(ref, **kwargs):
                np.savez(kwargs["trajectory_output_path"],qpos=reference_to_g1_29(ref,50)["qpos"])
                return SimpleNamespace(num_frames=3,success=True,failed_reason=None,metrics=None,
                                       diagnostics={"tracker_report":{"metrics":{"maje":0}}})
            adapter.track = track
            harness = SimpleNamespace(tracker_adapter=SimpleNamespace(factory=SimpleNamespace(create=lambda _:adapter)))
            capture = study.Capture(harness,out)
            wrapped = harness.tracker_adapter.factory.create("sonic_g1")
            wrapped.track(reference)
            self.assertEqual(len(capture.actual),3)
            self.assertAlmostEqual(capture.segments[0]["metrics"]["mpjpe_m"],0)
            self.assertTrue((out/"bodies_0.npz").exists())

    def test_hierarchy_and_weighted_rule_can_disagree_without_unit_mixing(self):
        records={"a":{"runs":10,"admitted_runs":8,"mpjpe_m":.01,"velocity_error_mps":.1,"utility":9},
                 "b":{"runs":10,"admitted_runs":9,"mpjpe_m":.1,"velocity_error_mps":2.,"utility":1},
                 "c":{"runs":10,"admitted_runs":9,"mpjpe_m":.1,"velocity_error_mps":.5,"utility":1}}
        self.assertEqual(rank_skill_trackers(records)[0]["tracker_id"],"c")
        self.assertEqual(rank_skill_trackers(records,"runtime_utility")[0]["tracker_id"],"a")
        converted={k:{**v,"mpjpe_m":1000*v["mpjpe_m"],"velocity_error_mps":1000*v["velocity_error_mps"]} for k,v in records.items()}
        self.assertEqual([r["tracker_id"] for r in rank_skill_trackers(records)],
                         [r["tracker_id"] for r in rank_skill_trackers(converted)])
        records["c"]["compatible"]=False
        records["b"]["mpjpe_m"]=None
        self.assertEqual([r["tracker_id"] for r in rank_skill_trackers(records)],["a"])

    def test_validation_stats_refuse_test_data_and_do_not_impute_missing_errors(self):
        row=dict(phase="validation",completed=True,success=True,fall=False,
                 foot_slip_mean_mps=.01,joint_limit_violation_frame_ratio=0,
                 selection_metrics={"mpjpe_m":.1,"velocity_error_mps":.2})
        stats=summarize_skill_validation([row,{**row,"success":False,"selection_metrics":{}}])
        self.assertEqual(stats["admitted_runs"],1)
        self.assertEqual(stats["runs"],2)
        self.assertEqual(stats["mpjpe_m"],.1)
        with self.assertRaises(ValueError):
            summarize_skill_validation([{**row,"phase":"test"}])

    def test_rejects_do_not_inflate_assignment_stability(self):
        result=assignment_stability([{"a":None,"b":"gmt"},{"a":None,"b":"gmt"}])
        self.assertEqual(result["mean_percent"],50)
        self.assertEqual(result["unassigned_per_group"],[1,1])

    def test_shared_fall_definition_covers_height_torso_and_illegal_contact(self):
        evidence=fall_evidence([.8,.1,.8],[0,0,np.pi],[False,False,True])
        self.assertTrue(evidence["fall"])
        self.assertEqual(evidence["low_height_frames"],1)
        self.assertEqual(evidence["excess_tilt_frames"],1)
        self.assertEqual(evidence["illegal_contact_frames"],1)

    def test_candidate_validation_is_explicit_fixed_and_preserves_joint_semantics(self):
        from execution_runtime.canonical import CanonicalReference
        states=[]
        native=SimpleNamespace(spec=SimpleNamespace(name="candidate"),reset=states.append)
        with self.assertRaises(ValueError):
            FixedTrackerValidationAdapter(native,purpose="production")
        proxy=FixedTrackerValidationAdapter(native,purpose="offline_skill_validation")
        frames=CanonicalReference(fps=50,root_pos=np.tile([0,0,.8],(2,1)),
            root_rot=np.tile([0,0,0,1],(2,1)),dof_pos=np.zeros((2,23))).to_reference_frames()
        proxy.reset_to_reference_frame(frames)
        self.assertEqual(states[0].dof_order,"g1_29")
        self.assertEqual(states[0].dof_pos.shape,(29,))
        with self.assertRaises(AssignmentRejected):
            proxy.track(None,tracker_context={"planned_tracker":"other"})
        native.track=lambda ref,**kwargs:kwargs
        self.assertEqual(proxy.track(None,tracker_context={"planned_tracker":"candidate"}),{})

    def test_gmt_capture_accepts_mainline_29_joint_reference_without_physics(self):
        import mujoco
        from execution_runtime.canonical import CanonicalReference
        model = mujoco.MjModel.from_xml_path(str(ROOT/"assets/robots/g1/g1.xml"))
        data = mujoco.MjData(model)
        reference = CanonicalReference(fps=50,
            root_pos=np.tile(data.qpos[:3],(3,1)),
            root_rot=np.tile(data.qpos[3:7][[1,2,3,0]],(3,1)),
            dof_pos=np.zeros((3,29)),dof_order="g1_29")
        data.qpos[7:] = 0
        def sample(sampler, step):
            values = sampler.sample(np.array([step*.02]))
            self.assertEqual(values[4].shape[-1],23)
            return tuple(values[index][0] for index in (0,1,4,2))
        runner = SimpleNamespace(model=model,data=data,_sample_reference_at_step=sample)
        adapter = SimpleNamespace(runner=runner,spec=SimpleNamespace(
            name="gmt_g1",adapter_type="gmt",control_frequency_hz=50))
        def track(ref, **kwargs):
            kwargs["step_callback"](step=0)
            return SimpleNamespace(num_frames=1,success=True,failed_reason=None,metrics=None,diagnostics={})
        adapter.track = track
        harness = SimpleNamespace(tracker_adapter=SimpleNamespace(factory=SimpleNamespace(create=lambda _:adapter)))
        with TemporaryDirectory() as directory:
            capture = study.Capture(harness,Path(directory))
            harness.tracker_adapter.factory.create("gmt_g1").track(reference)
            self.assertAlmostEqual(capture.segments[0]["metrics"]["mpjpe_m"],0)


if __name__ == "__main__":
    unittest.main()
