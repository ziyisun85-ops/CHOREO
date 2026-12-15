import unittest

from scripts.tools.report_outline_study import summarize, paired


class OutlineReportTest(unittest.TestCase):
    def test_missing_trials_and_observations_stay_unknown(self):
        row = {"trial_key": "a", "success": False, "observed_frames": 0,
               "failure_category": "resource", "metrics": {}}
        result = summarize([row], 2)
        self.assertIsNone(result["ssr_percent"])
        self.assertIsNone(result["metrics"]["sequence_mpjpe_m"])
        self.assertEqual(result["missing"], 1)
        with self.assertRaises(ValueError):
            summarize([row, row], 2)

    def test_full_denominator_includes_resource_failures(self):
        rows = [{"trial_key": "a", "success": True, "observed_frames": 2,
                 "metrics": {"sequence_mpjpe_m": .1}},
                {"trial_key": "b", "success": False, "observed_frames": 0,
                 "failure_category": "resource", "metrics": {}}]
        result = summarize(rows, 2)
        self.assertEqual(result["ssr_percent"], 50)
        self.assertEqual(result["successes"], 1)
        self.assertAlmostEqual(result["metrics"]["sequence_mpjpe_m"], .1)

    def test_incomplete_pairing_has_no_significance_claim(self):
        result = paired([], [{"task_id": "a", "sequence_length": 2}], {"test_seeds": [11]})
        self.assertEqual(result["comparisons"], [])

    def test_clustered_paired_difference_units_and_holm(self):
        methods = ["direct", "fixed_hermite", "fixed_stand_bridge", "motion_matching", "choreo"]
        tasks = [{"task_id": f"{length}_{i}", "sequence_length": length} for length in (2, 3, 5, 8) for i in range(100)]
        rows = [{"method": method, "sequence_id": task["task_id"], "seed": seed, "success": method == "choreo"}
                for method in methods for task in tasks for seed in (11, 23, 37, 53, 71)]
        result = paired(rows, tasks, {"test_seeds": [11, 23, 37, 53, 71], "bootstrap_seed": 20261022,
                                     "bootstrap_iterations": 20, "randomization_iterations": 1000})
        for comparison in result["comparisons"]:
            self.assertEqual(comparison["ssr_difference_pp"], 100)
            self.assertEqual(comparison["ci95_pp"], [100, 100])
            self.assertGreaterEqual(comparison["holm_p"], comparison["p_two_sided"])
            self.assertTrue(comparison["supports_ssr_advantage"])


if __name__ == "__main__":
    unittest.main()
