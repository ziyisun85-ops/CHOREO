"""Validate the MDM/HumanML3D -> G1 upper-body diffusion retarget MVP.

This uses a clearly labeled synthetic HumanML3D 22-joint right-hand wave fixture.
It does not claim a real MDM checkpoint was downloaded or executed.
"""
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.skill import load_skill
from source_adapter.diffusion.diffusion_motion import (
    DiffusionMotionAdapter,
    DiffusionRetargetingNotImplemented,
    DiffusionSourceConfig,
    RawDiffusionMotion,
)
from source_adapter.diffusion.humanml3d_retarget import (
    G1_DOF_INDICES,
    HUMANML3D_22_JOINTS,
    RIGHT_ARM_JOINTS,
    SUPPORTED_PROFILE,
    load_joint_limits,
)
from task_plan.skill_registry import SkillRegistry


CONFIG_PATH = REPO_ROOT / "configs" / "sources" / "diffusion_mdm.yaml"
SCRATCH = REPO_ROOT / "outputs" / "diffusion_retarget_validation"
LIBRARY = REPO_ROOT / "assets/actions/skills"
BASE_SKILL = "stable_stand_bridge"
REGISTRY = SkillRegistry.from_yaml(REPO_ROOT / "configs" / "skills.yaml")
BASE_ASSET = REGISTRY.get(BASE_SKILL).library_entry


def _synthetic_humanml3d_wave(frames: int = 60, fps: float = 20.0) -> RawDiffusionMotion:
    joints = np.zeros((frames, 22, 3), dtype=np.float32)
    phase = np.linspace(0.0, 1.0, frames, dtype=np.float32)
    wave = np.sin(4.0 * np.pi * phase).astype(np.float32)
    flick = np.sin(8.0 * np.pi * phase).astype(np.float32)
    lift = np.sin(np.pi * phase).astype(np.float32)

    pelvis = np.asarray([0.0, 1.00, 0.0], dtype=np.float32)
    chest = np.asarray([0.0, 1.36, 0.0], dtype=np.float32)
    shoulder = np.asarray([0.22, 1.46, 0.02], dtype=np.float32)

    joints[:, HUMANML3D_22_JOINTS["pelvis"], :] = pelvis
    joints[:, HUMANML3D_22_JOINTS["spine"], :] = np.asarray([0.0, 1.18, 0.0], dtype=np.float32)
    joints[:, HUMANML3D_22_JOINTS["chest"], :] = chest
    joints[:, HUMANML3D_22_JOINTS["neck"], :] = np.asarray([0.0, 1.55, 0.0], dtype=np.float32)
    joints[:, HUMANML3D_22_JOINTS["right_shoulder"], :] = shoulder

    elbow = np.zeros((frames, 3), dtype=np.float32)
    wrist = np.zeros((frames, 3), dtype=np.float32)
    elbow[:, 0] = shoulder[0] + 0.15 + 0.03 * wave
    elbow[:, 1] = shoulder[1] - 0.18 + 0.08 * lift
    elbow[:, 2] = shoulder[2] + 0.05 + 0.02 * flick
    wrist[:, 0] = elbow[:, 0] + 0.18 + 0.10 * wave
    wrist[:, 1] = elbow[:, 1] - 0.06 + 0.18 * lift
    wrist[:, 2] = elbow[:, 2] + 0.06 + 0.04 * flick

    joints[:, HUMANML3D_22_JOINTS["right_elbow"], :] = elbow
    joints[:, HUMANML3D_22_JOINTS["right_wrist"], :] = wrist
    return RawDiffusionMotion(
        joints=joints,
        skeleton="humanml3d_22",
        fps=fps,
        text="synthetic fixture: a person stands still and waves the right hand",
        source_path="synthetic_fixture://humanml3d_wave_right_hand_v1",
        metadata={
            "synthetic_fixture": True,
            "fixture_purpose": "retargeter validation only",
        },
    )


def _ensure_base_skill() -> None:
    if (LIBRARY / BASE_ASSET / "metadata.yaml").exists():
        return
    subprocess.check_call(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "convert_qpos_clips_to_skill.py"),
            "--skills",
            str(REPO_ROOT / "configs" / "skills.yaml"),
            "--output",
            str(LIBRARY),
        ],
        cwd=str(REPO_ROOT),
    )


def _assert_unsupported_profile_blocks(base_config: dict, raw: RawDiffusionMotion) -> None:
    unsupported = copy.deepcopy(base_config)
    unsupported["retargeting"] = {
        "retarget_profile": "full_body_v1",
        "base_pose_skill": BASE_SKILL,
        "active_side": "right",
        "controlled_joints": list(RIGHT_ARM_JOINTS),
        "output_fps": 50.0,
    }
    unsupported["output"]["skill_export_path"] = str(
        SCRATCH / "unsupported_should_not_exist"
    )
    path = SCRATCH / "unsupported_diffusion.yaml"
    path.write_text(yaml.safe_dump(unsupported, sort_keys=False), encoding="utf-8")
    adapter = DiffusionMotionAdapter(DiffusionSourceConfig.from_yaml(str(path)))
    try:
        adapter.export_skill(raw, library_root=str(SCRATCH / "library"))
        raise AssertionError("unsupported retarget profile must not export Skill")
    except DiffusionRetargetingNotImplemented:
        pass
    assert not (SCRATCH / "library" / "unsupported_should_not_exist").exists()


def _assert_motion_contract(motion) -> None:
    assert motion.name == "diffusion_wave_right_hand"
    assert motion.source.type == "diffusion_generated"
    assert motion.source.metadata["model"] == "mdm"
    assert motion.source.metadata["raw_skeleton"] == "humanml3d_22"
    assert motion.source.metadata["retarget_profile"] == SUPPORTED_PROFILE
    assert motion.source.metadata["retarget_scope"] == "upper_body_only"
    assert motion.source.metadata["synthetic_fixture"] is True
    assert "lower_body_stand_ready_fixed" in motion.semantic_metadata["limitations"]
    assert motion.role.skill_type == "upper_body_gesture"
    assert motion.fps == 30.0
    assert motion.qpos.shape[1] == 30, motion.qpos.shape
    assert motion.qvel.shape == (motion.num_frames, 29), motion.qvel.shape

    base = load_skill(str(LIBRARY), BASE_ASSET)
    base_idx = int(base.boundaries.entry_window_start or base.boundaries.default_start_frame)
    base_qpos = base.qpos[base_idx]
    base_dof = base_qpos[7:]
    dof = motion.qpos[:, 7:]

    controlled = [G1_DOF_INDICES[name] for name in RIGHT_ARM_JOINTS]
    uncontrolled = [idx for idx in range(23) if idx not in controlled]
    unchanged = np.max(np.abs(dof[:, uncontrolled] - base_dof[uncontrolled]))
    assert float(unchanged) < 1e-5, unchanged

    ptp = np.ptp(dof[:, controlled], axis=0)
    assert float(np.max(ptp)) > 0.05, ptp
    assert float(np.min(ptp[:3])) > 0.015, ptp

    limits = load_joint_limits(str(REPO_ROOT / "assets" / "robots" / "g1" / "g1.xml"), RIGHT_ARM_JOINTS)
    for joint in RIGHT_ARM_JOINTS:
        idx = G1_DOF_INDICES[joint]
        lo, hi = limits[joint]
        values = dof[:, idx]
        assert float(np.min(values)) >= lo - 1e-6, (joint, np.min(values), lo)
        assert float(np.max(values)) <= hi + 1e-6, (joint, np.max(values), hi)

    assert np.max(np.abs(motion.root_pos - base_qpos[0:3])) < 1e-5
    assert np.max(np.abs(motion.root_rot - base_qpos[3:7])) < 1e-5
    for key in ["left_foot_contact", "right_foot_contact", "foot_contact_confidence"]:
        assert key in motion.features, key
    for key in ["left_foot_contact", "right_foot_contact"]:
        switches = int(np.sum(np.abs(np.diff(motion.features[key]))))
        assert switches == 0, (key, switches)


def _run_runtime_demo() -> None:
    subprocess.check_call(
        [
            sys.executable,
            str(REPO_ROOT / "scripts" / "run_harness_sequence.py"),
            "--sequence",
            str(REPO_ROOT / "configs" / "sequences" / "demo_diffusion_wave.yaml"),
            "--skills",
        str(REPO_ROOT / "configs" / "skills.yaml"),
            "--motion-source",
            "skill",
        ],
        cwd=str(REPO_ROOT),
    )
    task_dirs = []
    for manifest_path in (REPO_ROOT / "outputs").glob("*/trial_manifest.json"):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (
            manifest.get("task_id") == "demo_diffusion_wave"
            and (manifest_path.parent / "run_summary.json").is_file()
        ):
            task_dirs.append(manifest_path.parent)
    assert len(task_dirs) == 1, task_dirs
    task_dir = task_dirs[0]
    summary = json.loads((task_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert summary["success"] is True, summary
    execution_log = json.loads(
        (task_dir / "execution_log.json").read_text(encoding="utf-8")
    )
    skill_record = next(
        item for item in execution_log
        if item.get("segment_id") == "skill_001_diffusion_wave_right_hand"
    )
    result_path = REPO_ROOT / skill_record["log_path"]
    result = json.loads(result_path.read_text(encoding="utf-8"))
    assert result["success"] is True, result
    source = result["motion_source"]
    assert source["type"] == "skill", source
    assert source["asset_id"] == REGISTRY.get("diffusion_wave_right_hand").library_entry, source
    assert source["source_type"] == "diffusion_generated", source


def main() -> int:
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True)
    _ensure_base_skill()

    base_config = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    config = DiffusionSourceConfig.from_yaml("configs/sources/diffusion_mdm.yaml")
    assert config.retarget_profile == SUPPORTED_PROFILE
    assert config.base_pose_skill == BASE_SKILL
    assert config.output_fps == 50.0
    assert config.controlled_joints == RIGHT_ARM_JOINTS
    print("diffusion retarget config OK")

    raw = _synthetic_humanml3d_wave()
    np.save(SCRATCH / "synthetic_humanml3d_wave.npy", raw.joints)
    _assert_unsupported_profile_blocks(base_config, raw)
    print("unsupported retarget profile still blocks OK")

    adapter = DiffusionMotionAdapter(config)
    export_library = SCRATCH / "library"
    exported = adapter.export_skill(raw, library_root=str(export_library))
    assert exported.parent.resolve() == export_library.resolve(), exported
    assert (exported / "metadata.yaml").exists()
    motion = load_skill(str(export_library), exported.name)
    _assert_motion_contract(motion)
    print("diffusion_wave_right_hand Skill contract OK")

    _run_runtime_demo()
    print("runtime demo_diffusion_wave OK")
    print("Diffusion upper-body retarget validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
