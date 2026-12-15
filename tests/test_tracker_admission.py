"""Execution evidence remains admissible when slip/limit diagnostics are high."""
import unittest
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import yaml

from execution_runtime.tracker.assignment import summarize_skill_validation
from execution_runtime.tracker.adapter import load_tracker_spec
from execution_runtime.tracker.registry import (
    CompatibilityMatrix, TrackerRegistry, tracker_attempt_admitted,
)
from scripts.tools.admit_single_action_tracker_evidence import trial_admitted


class TrackerAdmissionTest(unittest.TestCase):
    def test_runtime_admits_high_diagnostics_but_rejects_execution_failures(self):
        attempt = dict(completed=True, fell=False, early_terminated=False,
                       foot_slip_mean_mps=1.0, joint_limit_violation_frame_ratio=.5)
        self.assertTrue(tracker_attempt_admitted(attempt))
        self.assertTrue(tracker_attempt_admitted(attempt, require_quality=False))
        for field, value in (("completed", False), ("fell", True), ("early_terminated", True)):
            with self.subTest(field=field):
                self.assertFalse(tracker_attempt_admitted({**attempt, field: value}))

    def test_admitted_metrics_survive_matrix_update_and_still_penalize_scores(self):
        root = Path(__file__).resolve().parents[1]
        profile = load_tracker_spec(root / "configs/trackers/sonic_g1.yaml")
        report = dict(completed=True, fell=False, early_terminated=False,
                      tracking_error_mean=.1, foot_slip_mean_mps=1.0,
                      joint_limit_violation_frame_ratio=.5)
        report["quality_admitted"] = tracker_attempt_admitted(report)
        with TemporaryDirectory() as directory:
            matrix = CompatibilityMatrix(Path(directory) / "matrix.json")
            matrix.update(asset_id="asset", action_id="walk", fingerprint="current",
                          profile=profile, report=report)
            record = matrix.records("asset", "current")[profile.name]
            self.assertEqual(record["status"], "passed")
            self.assertEqual(record["admitted_runs"], 1)
            self.assertEqual(record["foot_slip_mean_mps"], 1.0)
            self.assertEqual(record["joint_limit_violation_frame_ratio"], .5)
            registry = TrackerRegistry([profile])
            config = dict(autonomous=True, require_asset_evidence=True, prior_strength=0)
            high = registry.score_candidates("locomotion", {profile.name: record}, config=config)
            low_record = {**record, "foot_slip_mean_mps": 0., "joint_limit_violation_frame_ratio": 0.}
            low = registry.score_candidates("locomotion", {profile.name: low_record}, config=config)
            self.assertEqual(len(high), 1)
            self.assertLess(high[0]["utility"], low[0]["utility"])
            self.assertEqual(matrix.records("asset", "stale"), {})
            self.assertEqual(registry.score_candidates("locomotion",
                {profile.name: {**record, "checkpoint_sha256": "stale"}}, config=config), [])

    def test_experiment_admission_uses_success_and_preserves_failed_trials(self):
        row = dict(phase="validation", completed=True, success=True, fall=False,
                   foot_slip_mean_mps=1.0, joint_limit_violation_frame_ratio=.5,
                   selection_metrics={"mpjpe_m": .1, "velocity_error_mps": .2})
        failed = {**row, "success": False, "fall": True}
        stats = summarize_skill_validation([row, failed])
        self.assertEqual(stats["runs"], 2)
        self.assertEqual(stats["admitted_runs"], 1)
        self.assertEqual(stats["quality_runs"], 1)
        self.assertEqual(stats["fall_rate"], .5)
        self.assertTrue(stats["compatible"])
        self.assertEqual(stats["status"], "passed")
        self.assertEqual(summarize_skill_validation([failed])["status"], "failed")

    def test_overlay_admits_high_metrics_with_complete_successful_evidence(self):
        row = dict(success=True, completed=True, fall=False, failure_category=None,
                   expected_control_steps=100, observed_control_steps=100,
                   native_metrics={"maje": .1, "foot_sliding_mean_mps": 1.0,
                                   "joint_limit_violation_frame_ratio": .5})
        self.assertTrue(trial_admitted(row))
        for change in ({"success": False}, {"completed": False}, {"fall": True},
                       {"failure_category": "runtime"}, {"observed_control_steps": 99},
                       {"expected_control_steps": None, "observed_control_steps": None},
                       {"expected_control_steps": 0, "observed_control_steps": 0}):
            with self.subTest(change=change):
                self.assertFalse(trial_admitted({**row, **change}))
        for field in row["native_metrics"]:
            for invalid in (None, float("nan"), float("inf")):
                with self.subTest(field=field, invalid=invalid):
                    metrics = {**row["native_metrics"], field: invalid}
                    self.assertFalse(trial_admitted({**row, "native_metrics": metrics}))
            metrics = dict(row["native_metrics"])
            del metrics[field]
            self.assertFalse(trial_admitted({**row, "native_metrics": metrics}))

    def test_source_admission_keeps_tracking_error_gate_without_slip_limit_gates(self):
        from source_adapter.validation_gate import checks

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "configs").mkdir()
            (root / "configs/skills.yaml").write_text(
                yaml.safe_dump({"skills": {"stable_stand_bridge": {"description": "stand"}}}))
            config = root / "harness.yaml"
            config.write_text("{}")
            motion = SimpleNamespace(action_id="walk", asset_id="asset", name="walk", fps=30,
                                     num_frames=100, role=SimpleNamespace(
                                         skill_type="locomotion", recovery_tag=None))
            metrics = dict(maje=.1, foot_sliding_mean_mps=1., joint_limit_violation_frame_ratio=.5)

            def run(**kwargs):
                task_id = yaml.safe_load(kwargs["sequence_path"].read_text())["task_id"]
                runs = Path(kwargs["harness"]["runtime"]["output_root"]) / task_id
                (runs / "skill").mkdir(parents=True)
                (runs / "run_summary.json").write_text(json.dumps({"success": True}))
                (runs / "skill/result.json").write_text(json.dumps(dict(
                    action_id="walk", success=True, start_frame=0, end_frame=100,
                    metrics=metrics, diagnostics={"tracker_report": {"attempts": [
                        dict(real_playback=True, admitted=True, tracker_id="gmt_g1")
                    ]}})))
                return 0, "test runtime receipt"

            with patch.object(checks, "REPO_ROOT", root), \
                    patch.object(checks, "load_skill", return_value=motion), \
                    patch.object(checks, "_persistent_validation_runtime",
                                 return_value=SimpleNamespace(run=run)):
                result = checks._validate_candidate_runtime.__wrapped__(str(root / "asset"), str(config))
                self.assertTrue(result["single_skill_ok"])
                self.assertEqual(result["candidate_results"][0]["metrics"], metrics)
                metrics["maje"] = .5
                result = checks._validate_candidate_runtime.__wrapped__(str(root / "asset"), str(config))
                self.assertFalse(result["single_skill_ok"])
                self.assertIn("maje>", result["single_skill_reason"])


if __name__ == "__main__":
    unittest.main()
