import numpy as np
import pytest
from scipy.spatial.transform import Rotation
import yaml

from execution_runtime.transition.library_analysis import (
    directed_matches, read_boundaries, select_bridges, state_vectors,
)


THRESHOLDS = dict(joint_pose=.18, joint_velocity=.25, root_position=.5,
                  root_height=.18, root_orientation=.25,
                  root_linear_velocity=.4, root_angular_velocity=.5, foot_contact=0)


def test_states_ignore_global_translation_and_heading():
    qpos = np.zeros((3, 30)); qpos[:, 6] = 1; qpos[:, 2] = .8
    qpos[:, 3:7] = Rotation.from_euler("y", .15).as_quat()
    qpos[:, 0] = [0, .1, .2]
    qvel = np.zeros((3, 29)); qvel[:, 0] = .3; qvel[:, 3] = .1
    contact = np.ones((3, 2))
    original = state_vectors(qpos, qvel, contact, contact, np.arange(3), 0)
    rotation = Rotation.from_euler("z", 1.2)
    qpos[:, :3] = rotation.apply(qpos[:, :3]) + [100, -50, 0]
    qpos[:, 3:7] = (rotation * Rotation.from_quat(qpos[:, 3:7])).as_quat()
    qvel[:, :3] = rotation.apply(qvel[:, :3]); qvel[:, 3:6] = rotation.apply(qvel[:, 3:6])
    transformed = state_vectors(qpos, qvel, contact, contact, np.arange(3), 0)
    np.testing.assert_allclose(original, transformed, atol=1e-6)


def test_matching_is_directed_and_unknown_contact_is_not_support_evidence():
    states = np.zeros((3, 2, 1, 62)); states[..., 49] = 1
    states[0, 0, :, :23] = 1  # Asset 0 enters far away but exits at neutral.
    edges = directed_matches(states, THRESHOLDS)
    assert edges[0, 1] and not edges[1, 0]
    states[0, 1, :, 58:62] = [0, 0, 1, 1]
    states[1, 0, :, 58:62] = [1, 1, 1, 1]
    assert not directed_matches(states, THRESHOLDS)[0, 1]
    states[1, 0, :, 60:62] = 0
    assert directed_matches(states, THRESHOLDS)[0, 1]
    assert not np.diag(edges).any()


def test_greedy_coverage_ignores_duplicates_and_already_direct_pairs():
    edges = np.zeros((6, 6), dtype=bool)
    edges[0, [1, 2]] = True; edges[[1, 2], 3] = True
    edges[3, 4] = True; edges[4, 5] = True
    picks = select_bridges(edges, [1, 2, 4], [1, 5, 2, 1, 3, 1], 3)
    assert picks == [dict(index=2, additional_ordered_pairs=1), dict(index=4, additional_ordered_pairs=1)]
    edges[0, 3] = True; edges[3, 5] = True
    assert select_bridges(edges, [1, 2, 4], [1]*6, 3) == []


def test_overlapping_windows_are_time_ordered_and_wrists_project_by_name(tmp_path):
    qpos = np.zeros((10, 36)); qpos[:, 6] = 1; qpos[:, 7:] = np.arange(29)
    qvel = np.zeros((10, 35))
    np.save(tmp_path/"qpos.npy", qpos); np.save(tmp_path/"qvel.npy", qvel)
    np.savez(tmp_path/"features.npz", left_foot_contact=np.zeros(10),
             right_foot_contact=np.zeros(10), foot_contact_confidence=np.zeros((10, 2)))
    metadata = dict(identity=dict(asset_id=tmp_path.name, action_id="test", robot="g1",
                                  num_frames=10, dof=29, fps=30),
                    trajectory=dict(root_quat_order="xyzw", dof_order="g1_29", units="meters_radians"),
                    arrays=dict(qpos="qpos.npy", qvel="qvel.npy", features="features.npz"),
                    source=dict(type="test"), boundaries=dict(entry_window_start=0, entry_window_end=10,
                                                              exit_window_start=0, exit_window_end=10))
    path = tmp_path/"metadata.yaml"
    path.write_text(yaml.safe_dump(metadata))
    states, row = read_boundaries(tmp_path)
    assert max(row["sampled_frames"][0]) < min(row["sampled_frames"][1])
    np.testing.assert_array_equal(states[0, 0, :23], list(range(19))+list(range(22, 26)))
    assert row["contact_known_fraction"] == 0 and len(row["input_sha256"]) == 4
    metadata["trajectory"]["root_quat_order"] = "wxyz"
    path.write_text(yaml.safe_dump(metadata))
    with pytest.raises(ValueError, match="unsupported"):
        read_boundaries(tmp_path)
