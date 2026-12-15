"""Validate semantic, physical-reference, and GMR refinement contracts."""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.diffusion.humanml3d_retarget import (  # noqa: E402
    G1_DOF_INDICES,
    _qvel_from_qpos,
    load_joint_limits,
)
from source_adapter.feature_extraction import populate_skill_features  # noqa: E402
from source_adapter.motion_profile import populate_motion_profile  # noqa: E402
from source_adapter.physical_refinement import (  # noqa: E402
    refine_gmr_reference,
    reference_dynamics,
)
from source_adapter.skill import (  # noqa: E402
    Skill,
    SkillBoundaries,
    SkillRole,
    SkillSource,
)
from source_adapter.validation_gate.checks import (  # noqa: E402
    check_physical_reference,
    check_semantic_consistency,
)


JOINT_ORDER = [
    name for name, _index in sorted(G1_DOF_INDICES.items(), key=lambda item: item[1])
]


def _motion(name: str, qpos: np.ndarray, fps: float = 30.0) -> Skill:
    motion = Skill(
        name=name,
        action_id=name,
        fps=fps,
        dof=23,
        qpos=np.asarray(qpos, dtype=np.float32),
        qvel=_qvel_from_qpos(np.asarray(qpos, dtype=np.float32), fps, None),
        source=SkillSource(
            type="teleop_demo",
            original_asset="synthetic_validation_only",
            adapter="GMRRetargetAdapter",
            metadata={"coarse_label": name},
        ),
        role=SkillRole(skill_type="full_body"),
        boundaries=SkillBoundaries(
            default_start_frame=0, default_end_frame=int(qpos.shape[0])
        ),
        semantic_metadata={"semantic_label": name},
    )
    return populate_motion_profile(populate_skill_features(motion))


def _base_qpos(frames: int = 31) -> np.ndarray:
    qpos = np.zeros((frames, 30), dtype=np.float32)
    qpos[:, 2] = 0.80
    qpos[:, 6] = 1.0
    return qpos


def main() -> None:
    forward = _base_qpos()
    forward[:, 0] = np.linspace(0.0, 0.6, forward.shape[0])
    assert check_semantic_consistency(_motion("walk_forward", forward)).status == "pass"
    contradicted = check_semantic_consistency(_motion("walk_backward", forward))
    assert contradicted.status == "fail"
    assert "backward_direction" in contradicted.detail

    turn = _base_qpos()
    turn[:, 3:7] = Rotation.from_euler(
        "z", np.linspace(0.0, np.deg2rad(35.0), turn.shape[0])[:, None]
    ).as_quat()
    assert check_semantic_consistency(_motion("turn_left", turn)).status == "pass"

    wave = _base_qpos()
    shoulder = G1_DOF_INDICES["right_shoulder_pitch_joint"]
    wave[:, 7 + shoulder] = 0.4 * np.sin(
        np.linspace(0.0, 2.0 * np.pi, wave.shape[0])
    )
    assert check_semantic_consistency(_motion("wave_right_hand", wave)).status == "pass"

    unsafe = _base_qpos(5)
    unsafe[2:, 7] = 1.0
    assert check_physical_reference(_motion("dynamic_probe", unsafe)).status == "fail"

    limits = load_joint_limits(
        REPO_ROOT / "assets/robots/g1/g1.xml", JOINT_ORDER
    )
    raw = _base_qpos(8)
    raw[:, 0] = np.linspace(0.0, 1.4, raw.shape[0])
    raw[3, 7 + shoulder] = limits["right_shoulder_pitch_joint"][1] + 0.5
    before = reference_dynamics(raw, fps=30.0)
    refined, report = refine_gmr_reference(
        raw,
        fps=30.0,
        joint_limits=limits,
        joint_order=JOINT_ORDER,
        semantic_text="walk_forward_and_wave",
    )
    after = reference_dynamics(refined, fps=30.0)
    assert report["full_semantic_event_preserved"] is True
    assert report["spatial_endpoints_preserved"] is True
    assert refined.shape[0] > raw.shape[0]
    assert after["max_root_speed_mps"] < before["max_root_speed_mps"]
    assert after["max_joint_speed_rad_s"] < before["max_joint_speed_rad_s"]
    assert "joint_limit_margin_projection" in report["interventions"]
    assert "global_time_stretch" in report["interventions"]
    refined_motion = _motion("walk_forward_and_wave", refined)
    refined_motion.semantic_metadata["diagnostics"] = {
        "physical_refinement": report
    }
    assert check_physical_reference(refined_motion).status == "pass"
    assert check_semantic_consistency(refined_motion).status == "pass"

    print("Source Adapter semantic/physical validation passed.")


if __name__ == "__main__":
    main()
