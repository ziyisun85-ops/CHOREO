import importlib.util
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location('parallel', Path(__file__).resolve().parents[1] / 'scripts/tools/parallel_assignment_study.py')
parallel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(parallel)
frozen_spec = importlib.util.spec_from_file_location('frozen', Path(spec.origin).with_name('run_frozen_assignment.py'))
frozen = importlib.util.module_from_spec(frozen_spec)
frozen_spec.loader.exec_module(frozen)


class ParallelTests(unittest.TestCase):
    def test_frozen_source_keeps_original_resource_location(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / 'live'
            snapshot = Path(tmp) / 'snapshot'
            for base in [root, snapshot]:
                (base / 'task_plan').mkdir(parents=True)
                (base / 'task_plan/__init__.py').write_text('')
            original = root / 'task_plan/probe.py'
            original.write_text("VALUE = 'changed live source'\n")
            (snapshot / 'task_plan/probe.py').write_text("VALUE = 'frozen source'\n")
            module_spec = frozen.FrozenFinder(root, snapshot).find_spec('task_plan.probe')
            module = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module)
            self.assertEqual(module.VALUE, 'frozen source')
            self.assertEqual(module.__file__, str(original))

    def test_shared_inheritance_deduplicates_and_retains_failed_trials(self):
        failed = dict(trial_key='a', success=False)
        passed = dict(trial_key='b', success=True)
        merged = parallel.merge_rows([[failed], [failed, passed]])
        self.assertEqual(list(merged.values()), [failed, passed])
        with self.assertRaises(ValueError):
            parallel.merge_rows([[failed], [dict(trial_key='a', success=True)]])

    def test_live_partial_append_is_only_ignored_for_status_reads(self):
        with tempfile.TemporaryDirectory() as tmp:
            raw = Path(tmp) / 'raw.jsonl'
            raw.write_text('{"trial_key":"a"}\n{"trial_')
            self.assertEqual(parallel.read_rows(raw, partial=True), [dict(trial_key='a')])
            with self.assertRaises(ValueError):
                parallel.read_rows(raw)


if __name__ == '__main__':
    unittest.main()
