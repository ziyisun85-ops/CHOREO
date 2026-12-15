"""One frozen policy/scene integration check for Sunny G1 forward walking."""
from pathlib import Path
import unittest

import numpy as np

from source_adapter.rl.rl_policy_rollout import RLRolloutSourceConfig, RLPolicyRolloutAdapter
from source_adapter.rl.sunny_g1_rollout import rollout


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/sources/rl_sunny_g1_velocity.yaml"


class SunnyG1PolicyTest(unittest.TestCase):
    def test_rejects_unvalidated_six_second_request(self):
        config = RLRolloutSourceConfig.from_yaml(str(CONFIG))
        with self.assertRaisesRegex(ValueError, "4.0 s total duration"):
            rollout(config, {"requested_duration_s": 6.0,
                             "input_conditions": {"linear_velocity_x": 0.2}}, repo_root=ROOT)

    def test_frozen_forward_rollout_and_gmt_projection(self):
        if not CONFIG.is_file():
            self.skipTest("Sunny source config unavailable")
        config = RLRolloutSourceConfig.from_yaml(str(CONFIG))
        policy = ROOT / config.policy_path
        scene = ROOT / config.model_path
        if not policy.is_file() or not scene.is_file():
            self.skipTest("pinned Sunny policy or G1 scene unavailable")
        recording, quality = rollout(
            config,
            {"requested_duration_s": 4.0, "input_conditions": {"linear_velocity_x": 0.2}},
            repo_root=ROOT,
        )
        self.assertEqual(recording.qpos.shape, (200, 36))
        self.assertGreater(quality["forward_displacement_m"], 0.15)
        self.assertGreater(quality["min_root_height_m"], 0.45)
        skill = RLPolicyRolloutAdapter(config).convert(recording)
        self.assertEqual((skill.dof, skill.dof_order), (29, "g1_29"))
        self.assertEqual(skill.qpos.shape[1], 36)
        self.assertTrue(np.isfinite(skill.qpos).all())


if __name__ == "__main__":
    unittest.main()
