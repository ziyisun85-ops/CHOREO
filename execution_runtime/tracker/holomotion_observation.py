"""HoloMotion v1.3.2's 604-D schema, absent from the pinned OMG wrapper.

Definitions: HorizonRobotics/HoloMotion at 799302097ac60971db049f3861d3e67c96bffd32,
holomotion/src/evaluation/eval_mujoco_sim2sim.py (Apache-2.0).
CHOREO references are already in the simulation world frame; no extra heading
alignment or synthetic observation padding is applied here.
"""

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
import yaml


CURRENT_TERMS = [
    "ref_gravity_projection_cur", "ref_base_linvel_cur", "ref_base_angvel_cur",
    "ref_dof_pos_cur", "ref_root_height_cur", "ref_robot_yaw_error_sin_cos",
    "projected_gravity", "rel_robot_root_ang_vel", "dof_pos", "dof_vel", "last_action",
]
FUTURE_TERMS = [
    "ref_dof_pos_fut", "ref_root_height_fut", "ref_gravity_projection_fut",
    "ref_base_linvel_fut", "ref_base_angvel_fut", "ref_future_yaw_delta_sin_cos",
    "ref_future_root_ori_robot_frame_6d",
]


def load_metadata(session, config_path: Path):
    from omg.tracking.holomotion.runtime import HoloMotionMetadata, parse_float_array, parse_joint_names

    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    obs_config = config["obs"]
    schema = config["modules"]["actor"]["obs_schema"]
    if obs_config["context_length"] != 1 or obs_config["n_fut_frames"] != 10:
        raise ValueError("HoloMotion v1.3.2 requires context_length=1 and n_fut_frames=10")
    for group, terms in (("flattened_obs", CURRENT_TERMS), ("flattened_obs_fut", FUTURE_TERMS)):
        if schema[group]["terms"] != ["unified/actor_" + name for name in terms]:
            raise ValueError(f"unsupported HoloMotion observation term order: {group}")
    if schema["flattened_obs"]["seq_len"] not in (1, "${obs.context_length}") or schema["flattened_obs_fut"]["seq_len"] not in (10, "${obs.n_fut_frames}"):
        raise ValueError("unsupported HoloMotion observation sequence lengths")
    obs = next(item for item in session.get_inputs() if item.name == "obs")
    if list(obs.shape) != [1, 604]:
        raise ValueError(f"HoloMotion v1.3.2 requires obs shape [1, 604], got {obs.shape}")
    meta = session.get_modelmeta().custom_metadata_map
    arrays = {name: parse_float_array(meta[name], name) for name in (
        "default_joint_pos", "action_scale", "joint_stiffness", "joint_damping",
    )}
    if any(value.shape != (29,) or not np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("invalid HoloMotion v1.3.2 joint metadata")
    return HoloMotionMetadata(joint_names=parse_joint_names(meta["joint_names"]),
                              n_fut_frames=10, context_length=1, **arrays)


def _yaw(wxyz):
    w, x, y, z = np.moveaxis(np.asarray(wxyz), -1, 0)
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def build_observation(**kwargs):
    from omg.tracking.holomotion.reference import build_holomotion_obs, future_indices

    if kwargs.get("context_length", 1) != 1 or kwargs["n_fut_frames"] != 10:
        raise ValueError("unsupported HoloMotion v1.3.2 observation window")
    base = build_holomotion_obs(**kwargs).reshape(-1)
    if base.shape != (522,):
        raise ValueError(f"unexpected base HoloMotion observation shape: {base.shape}")
    reference = kwargs["ref_features"]["qpos_g1"]
    index = int(np.clip(kwargs["frame_idx"], 0, len(reference) - 1))
    future = future_indices(index, len(reference), 10)
    current_quat = reference[index, 3:7]
    future_quat = reference[future, 3:7]
    robot_quat = np.asarray(kwargs["data"].xquat[kwargs["g1_handles"]["pelvis_body_id"]])
    yaw_error = _yaw(current_quat) - _yaw(robot_quat)
    yaw_delta = _yaw(future_quat) - _yaw(current_quat)
    relative = Rotation.from_quat(robot_quat[[1, 2, 3, 0]]).inv() * Rotation.from_quat(future_quat[:, [1, 2, 3, 0]])
    # The official 6-D representation flattens the first two matrix columns in
    # row-major order, not two concatenated column vectors.
    future_orientation = relative.as_matrix()[..., :2].reshape(-1)
    observation = np.concatenate([
        base[:39], [np.sin(yaw_error), np.cos(yaw_error)], base[39:],
        np.stack([np.sin(yaw_delta), np.cos(yaw_delta)], axis=-1).reshape(-1),
        future_orientation,
    ]).astype(np.float32)[None, :]
    if observation.shape != (1, 604) or not np.isfinite(observation).all():
        raise ValueError("invalid HoloMotion v1.3.2 observation")
    return observation
