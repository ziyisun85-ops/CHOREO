"""Released G1 encoder contract at upstream 4141c34280abb67c82e115342a8720f4a83d750d.

GatherEncoderObservations zeroes the buffer, then fills only the mode's required
fields. Offsets still include every enabled YAML field. See NATIVE_CONTRACT.md.
"""
from pathlib import Path
import yaml

FIELDS = (
    ("encoder_mode_4", 4),
    ("motion_joint_positions_10frame_step5", 290),
    ("motion_joint_velocities_10frame_step5", 290),
    ("motion_root_z_position_10frame_step5", 10),
    ("motion_root_z_position", 1),
    ("motion_anchor_orientation", 6),
    ("motion_anchor_orientation_10frame_step5", 60),
    ("motion_joint_positions_lowerbody_10frame_step5", 120),
    ("motion_joint_velocities_lowerbody_10frame_step5", 120),
    ("vr_3point_local_target", 9),
    ("vr_3point_local_orn_target", 12),
    ("smpl_joints_10frame_step1", 720),
    ("smpl_anchor_orientation_10frame_step1", 60),
    ("motion_joint_positions_wrists_10frame_step1", 60),
)
REQUIRED = (FIELDS[0][0], FIELDS[1][0], FIELDS[2][0], FIELDS[6][0])
OFFSETS = {}
_offset = 0
for _name, _size in FIELDS:
    OFFSETS[_name] = slice(_offset, _offset + _size)
    _offset += _size
assert _offset == 1762


def verify_layout(path):
    config = yaml.safe_load(Path(path).read_text())
    enc = config["encoder"]
    names = [r["name"] for r in enc["encoder_observations"] if r.get("enabled", True)]
    modes = [r for r in enc["encoder_modes"] if r["name"] == "g1"]
    if (
        names != [n for n, _ in FIELDS]
        or len(modes) != 1
        or modes[0]["mode_id"] != 0
        or set(modes[0]["required_observations"]) != set(REQUIRED)
    ):
        raise ValueError("SONIC release G1 observation contract changed")
    decoder = [r["name"] for r in config["observations"] if r.get("enabled", True)]
    if decoder != [
        "token_state",
        "his_base_angular_velocity_10frame_step1",
        "his_body_joint_positions_10frame_step1",
        "his_body_joint_velocities_10frame_step1",
        "his_last_actions_10frame_step1",
        "his_gravity_dir_10frame_step1",
    ]:
        raise ValueError("SONIC decoder history layout changed")
