import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.tools.run_outline_study import jobs, key, write, run


class OutlineRunnerTest(unittest.TestCase):
    def test_formal_execution_requires_bound_readiness_evidence(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            write(out / "manifest.json", {"hashes": {}})
            with self.assertRaisesRegex(ValueError, "requires reviewed"):
                run(out, "fixed", 1, 0, 1)
            self.assertFalse((out / "episodes").exists())

    def test_validation_is_unique_assets_ten_groups_three_seeds_without_test_seed_overlap(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            write(out / "manifest.json", {"trackers": ["gmt_g1", "twist2_g1"],
                  "validation_seed": 2026102203, "test_seeds": [11, 23, 37, 53, 71]})
            write(out / "assets.json", {"a": {"asset_id": "asset_a"}, "alias": {"asset_id": "asset_a"},
                                       "b": {"asset_id": "asset_b"}})
            write(out / "tasks.json", [{"task_id": "sequence", "actions": ["a", "b"], "missing_actions": []}])
            rows = list(jobs(out, "validation"))
            self.assertEqual(len(rows), 2 * 2 * 10 * 3)
            self.assertEqual(len({key(r) for r in rows}), len(rows))
            self.assertEqual({r["group"] for r in rows}, set(range(10)))
            self.assertFalse({r["seed"] for r in rows} & {11, 23, 37, 53, 71})
            self.assertTrue(all(len(r["actions"]) == 1 for r in rows))

    def test_all_transition_methods_reuse_exact_frozen_sequence_assignment(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            write(out / "manifest.json", {"trackers": ["gmt_g1", "twist2_g1"], "test_seeds": [11, 23]})
            write(out / "assets.json", {})
            write(out / "tasks.json", [{"task_id": "s", "actions": ["a", "b"]},
                                       {"task_id": "unassigned", "actions": ["b", "a"]}])
            write(out / "assignments.json", {"groups": [{"s": {"tracker": "gmt_g1"}, "unassigned": {"tracker": None}}]})
            rows = list(jobs(out, "transition"))
            self.assertEqual(len(rows), 20)
            self.assertEqual(len({key(r) for r in rows}), 20)
            self.assertEqual({r["tracker"] for r in rows if r["sequence_id"] == "s"}, {"gmt_g1"})
            self.assertTrue(all(r["tracker"] is None for r in rows if r["sequence_id"] == "unassigned"))


if __name__ == "__main__":
    unittest.main()
