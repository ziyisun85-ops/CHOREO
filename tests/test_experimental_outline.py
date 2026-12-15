"""Arithmetic checks use synthetic arrays; they are never experiment results."""
import importlib.util
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

from execution_runtime.validation.assignment_metrics import (
    sequence_assignment_quality, sequence_assignment_stability,
)

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("outline_preflight", ROOT / "scripts/tools/preflight_experimental_outline.py")
preflight = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preflight)


class ExperimentalOutlineTest(unittest.TestCase):
    def test_opt_in_transition_default_preserves_strict_and_explicit_pairs(self):
        from execution_runtime.transition.registry import TransitionRegistry, TransitionSpec
        with self.assertRaises(KeyError):
            TransitionRegistry({}).get("a", "b")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "transitions.yaml"
            path.write_text("default: {mode: interpolation, num_frames: 24, interpolation_mode: hermite}\ntransitions:\n- {from_skill: a, to_skill: b, mode: direct}\n")
            registry = TransitionRegistry.from_yaml(path)
            self.assertEqual(registry.get("a", "b").mode, "direct")
            fallback = registry.get("b", "c")
            self.assertEqual((fallback.from_skill, fallback.to_skill, fallback.num_frames), ("b", "c", 24))
            fallback.num_frames = 10
            self.assertEqual(registry.get("c", "d").num_frames, 24)

    def test_actual_400_prompt_only_inputs_and_exact_plan_denominators(self):
        tasks, hashes = preflight.load_sequences(ROOT)
        self.assertEqual(len(hashes), 4)
        self.assertEqual(len(tasks), 400)
        self.assertTrue(all(t["plan_status"] == "available" and "gold_action_ids" not in t for t in tasks))
        trackers = ["gmt_g1"] + [f"tracker{i}" for i in range(8)]
        rows = list(preflight.planned_trials(tasks, [11, 23, 37, 53, 71], trackers))
        self.assertEqual(len(rows), 30000)
        self.assertEqual(len({r["trial_key"] for r in rows}), 30000)
        self.assertTrue(all(r["status"] == "planned" and not r["execution_started"] for r in rows))
        for method in preflight.METHODS:
            subset = [r for r in rows if r["experiment_id"] == "experiment3" and r["method"] == method]
            self.assertEqual(len(subset), 2000)
            self.assertEqual(sum(r["planned_boundaries"] for r in subset), 7000)
            self.assertEqual([sum(r["sequence_length"] == n for r in subset) for n in (2, 3, 5, 8)], [500]*4)
        self.assertEqual(sum(r["method"] == "fixed:gmt_g1" for r in rows), 2000)

    def test_stability_is_mode_frequency_not_pairwise_agreement(self):
        groups = [{"s1": "a" if i < 8 else "b", "s2": "a" if i < 5 else "b"} for i in range(10)]
        result = sequence_assignment_stability(groups, ["s1", "s2"], ["a", "b"])
        self.assertEqual(result["mean_percent"], 65)
        self.assertEqual(result["per_sequence"]["s1"]["mode_percent"], 80)
        self.assertEqual(result["status"], "complete")
        with self.assertRaises(ValueError):
            sequence_assignment_stability(groups[:5], ["s1", "s2"], ["a", "b"])

    def test_missing_selections_are_not_a_stable_tracker(self):
        groups = [{"s": None} for _ in range(10)]
        result = sequence_assignment_stability(groups, ["s"], ["a", "b"])
        self.assertIsNone(result["mean_percent"])
        self.assertEqual(result["status"], "incomplete")
        self.assertEqual(result["unassigned_decisions"], 10)
        groups[0]["s"] = "unregistered"
        with self.assertRaises(ValueError):
            sequence_assignment_stability(groups, ["s"], ["a", "b"])

    def quality_rows(self):
        return [{"sequence_id": sequence, "tracker_id": tracker, "seed": seed,
                 "status": "completed", "success": success}
                for sequence, tracker, results in [("s1", "a", [True, False]), ("s1", "b", [True, True]),
                                                    ("s2", "a", [False, False]), ("s2", "b", [False, False])]
                for seed, success in zip([11, 23], results)]

    def test_regret_percentage_points_and_exact_ties(self):
        result = sequence_assignment_quality(self.quality_rows(), {"s1": "a", "s2": "a"}, ["a", "b"], [11, 23])
        self.assertEqual(result["mean_regret_pp"], 25)
        self.assertEqual(result["top1_hit_percent"], 50)
        self.assertEqual(result["per_sequence"]["s2"]["best_trackers"], ["a", "b"])

    def test_blocked_missing_or_duplicate_tests_cannot_claim_optimality(self):
        rows = self.quality_rows()
        rows[0].update(status="blocked", success=None)
        result = sequence_assignment_quality(rows, {"s1": "a", "s2": "a"}, ["a", "b"], [11, 23])
        self.assertIsNone(result["mean_regret_pp"])
        self.assertIsNone(result["top1_hit_percent"])
        self.assertEqual(result["status"], "incomplete")
        with self.assertRaises(ValueError):
            sequence_assignment_quality(rows + [rows[0]], {"s1": "a", "s2": "a"}, ["a", "b"], [11, 23])
        result = sequence_assignment_quality(rows[1:], {"s1": "a", "s2": "a"}, ["a", "b"], [11, 23])
        self.assertEqual(result["missing_trials"], 1)


if __name__ == "__main__":
    unittest.main()
