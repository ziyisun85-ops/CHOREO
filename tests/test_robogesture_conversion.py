import numpy as np
import pytest

from execution_runtime.g1_joints import JOINT_ORDERS
from scripts.generation.import_robogesture_g1_candidate import convert


def test_fixed_base_gesture_keeps_standing_support_and_named_upper_joints():
    names = list(JOINT_ORDERS["gmt_g1_23"]) + [f"hand_or_wrist_{i}" for i in range(30)]
    source = np.zeros((3, 60), dtype=np.float32)
    source[:, 7 + names.index("right_elbow_joint")] = [0.1, 0.3, 0.5]
    stand = np.zeros((3, 30), dtype=np.float32)
    stand[:, 2] = 0.78
    stand[:, 7:19] = 0.2

    qpos = convert(source, names, stand)

    assert qpos.shape == (3, 30)
    np.testing.assert_allclose(qpos[:, 7:19], 0.2)
    np.testing.assert_allclose(qpos[:, 29], [0.1, 0.3, 0.5])
    np.testing.assert_allclose(qpos[:, 3:7], np.tile([0, 0, 0, 1], (3, 1)))
    source[0, 7] = 0.1
    with pytest.raises(ValueError, match="fixed root and zero legs"):
        convert(source, names, stand)
