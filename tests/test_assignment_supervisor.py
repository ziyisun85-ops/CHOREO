import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
import fcntl

spec = importlib.util.spec_from_file_location('supervisor', Path(__file__).resolve().parents[1] / 'scripts/tools/supervise_assignment_study.py')
supervisor = importlib.util.module_from_spec(spec)
spec.loader.exec_module(supervisor)


class SupervisorTests(unittest.TestCase):
    def test_preserves_failures_completed_episodes_and_interrupted_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            control = out / 'supervisor'
            control.mkdir()
            raw = out / 'workers/validation_1_0/raw.jsonl'
            raw.parent.mkdir(parents=True)
            good = json.dumps(dict(trial_key='failed', success=False)).encode() + b'\n'
            raw.write_bytes(good + b'{"trial_key":')
            for key in ['failed', 'completed_not_appended', 'interrupted']:
                d = out / 'episodes' / key
                d.mkdir(parents=True)
                (d / 'stdout.log').write_text('original evidence')
            (out / 'episodes/completed_not_appended/episode.json').write_text('{}')
            self.assertEqual(supervisor.recover(out, control), 1)
            self.assertEqual(raw.read_bytes(), good)
            self.assertTrue((out / 'episodes/failed/stdout.log').exists())
            self.assertTrue((out / 'episodes/completed_not_appended/episode.json').exists())
            archived = list((control / 'interrupted_attempts').iterdir())
            self.assertEqual((archived[0] / 'stdout.log').read_text(), 'original evidence')
            self.assertEqual(next(control.glob('partial_jsonl*')).read_bytes(), b'{"trial_key":')

    def test_exit_signal_and_normal_error_are_distinct(self):
        self.assertEqual(supervisor.exit_details(-9), dict(returncode=-9, signal='SIGKILL'))
        self.assertEqual(supervisor.exit_details(1), dict(returncode=1, signal=None))

    def test_existing_worker_lock_prevents_recovery_or_duplicate_launch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            with (out / 'run.lock').open('a') as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(BlockingIOError):
                    supervisor.recover(out, out)

    def test_real_child_exit_is_logged_and_success_does_not_restart(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'episodes').mkdir()
            (out / 'resume.py').write_text("print('test worker finished')\n")
            result = subprocess.run([sys.executable, spec.origin, '--output-dir', str(out)],
                                    capture_output=True, text=True, timeout=20)
            self.assertEqual(result.returncode, 0, result.stderr)
            events = [json.loads(line) for line in (out / 'supervisor/events.jsonl').read_text().splitlines()]
            exits = [row for row in events if row['event'] == 'worker_exited']
            self.assertEqual(len(exits), 1)
            self.assertEqual(exits[0]['returncode'], 0)
            self.assertTrue((out / 'supervisor/completed.json').exists())


if __name__ == '__main__':
    unittest.main()
