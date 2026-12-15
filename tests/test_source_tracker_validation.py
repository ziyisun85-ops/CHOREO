import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from scripts.tools import run_source_study as study


class SourceTrackerValidationTest(unittest.TestCase):
    def test_default_path_keeps_normal_router(self):
        with patch.object(study, 'make_router') as router:
            result = study.make_episode_tracker(Path('/tmp/run'), {}, {}, None)
            self.assertIs(result, router.return_value)

    def test_candidate_uses_explicit_validation_without_promotion(self):
        native = MagicMock()
        native.spec.name = 'from_w1_g1'
        config = {'trackers': {'profiles_dir': '/tmp/profiles'}}
        with patch('execution_runtime.tracker.registry.TrackerRegistry') as registry, \
             patch('execution_runtime.tracker.registry.TrackerFactory') as factory, \
             patch.object(study, 'make_router') as production:
            factory.return_value.create.return_value = native
            adapter = study.make_episode_tracker(Path('/tmp/run'), config,
                {'offline_skill_validation': True, 'fixed_tracker': 'from_w1_g1'}, None)
            self.assertIs(adapter.native, native)
            self.assertEqual(adapter.active_tracker_id, 'from_w1_g1')
            self.assertEqual(native.canonical_dof_order, 'g1_29')
            factory.return_value.create.assert_called_once_with('from_w1_g1')
            registry.from_directory.assert_called_once_with('/tmp/profiles')
            production.assert_not_called()
            self.assertEqual(config, {'trackers': {'profiles_dir': '/tmp/profiles'}})


if __name__ == '__main__':
    unittest.main()
