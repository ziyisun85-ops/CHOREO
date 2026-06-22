"""Smoke validation for DiffusionMotionAdapter (no real diffusion model needed).

Tests the adapter contract honestly:
  1. configs/sources/diffusion_mdm.yaml parses and validates.
  2. Invalid configs raise ValueError naming the file and key.
  3. model_available() reports NOT available (repo/checkpoint absent here).
  4. generate(execute=False) -> dry_run; generate(execute=True) with the model
     absent -> 'blocked' (nothing fabricated).
  5. load_raw_motion handles the MDM results.npy dict and a plain ndarray.
  6. unsupported retarget profiles still raise DiffusionRetargetingNotImplemented.
  7. export_raw writes raw joints + a 'blocked' status and writes NOTHING into
     skillmotion_library/. Supported SkillMotion conversion is covered by
     validate_diffusion_retarget_upper_body.py.

A tiny synthetic MDM-style results.npy is created in a scratch dir purely to
exercise ingestion; it is never claimed to be real diffusion output and never
becomes a SkillMotion.
"""
import copy
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from middle_architecture.source_adapters.diffusion_formats import (
    DiffusionMotionFormatDetector,
    DiffusionMotionType,
)
from middle_architecture.source_adapters.diffusion_motion import (
    DiffusionMotionAdapter,
    DiffusionRetargetingNotImplemented,
    DiffusionSourceConfig,
)

CONFIG_PATH = REPO_ROOT / "configs" / "sources" / "diffusion_mdm.yaml"
EXAMPLE_CONFIGS = [
    REPO_ROOT / "configs" / "sources" / "diffusion_mdm_wave_real.yaml",
    REPO_ROOT / "configs" / "sources" / "diffusion_humanml3d_fixture.yaml",
    REPO_ROOT / "configs" / "sources" / "diffusion_robot_qpos_example.yaml",
    REPO_ROOT / "configs" / "sources" / "diffusion_unsupported_full_body.yaml",
    REPO_ROOT / "configs" / "sources" / "diffusion_unknown_format_example.yaml",
]
SCRATCH = REPO_ROOT / "outputs" / "diffusion_smoke"
LIBRARY = REPO_ROOT / "skillmotion_library"


def expect_value_error(build, must_mention):
    try:
        build()
    except ValueError as exc:
        msg = str(exc)
        for token in must_mention:
            assert token in msg, f"ValueError must mention {token!r}: {msg}"
        return
    raise AssertionError(f"expected ValueError mentioning {must_mention}")


def main() -> int:
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True)

    # 1. config parses
    config = DiffusionSourceConfig.from_yaml(str(CONFIG_PATH))
    assert config.model_name == "mdm"
    assert config.skeleton == "humanml3d_22"
    assert config.skill_type == "upper_body_gesture"
    for example in EXAMPLE_CONFIGS:
        parsed = DiffusionSourceConfig.from_yaml(str(example))
        assert parsed.source_name
    robot_example = DiffusionSourceConfig.from_yaml(
        str(REPO_ROOT / "configs" / "sources" / "diffusion_robot_qpos_example.yaml")
    )
    assert robot_example.output_representation == "robot_qpos"
    assert robot_example.skeleton == ""
    assert robot_example.joint_order == "gmt_g1_23"
    print("config parse OK")

    # 2. invalid configs raise ValueError naming file + key
    base = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        bad = Path(tmp) / "bad.yaml"

        broken = copy.deepcopy(base)
        broken["source_type"] = "qpos_clip"
        bad.write_text(yaml.safe_dump(broken), encoding="utf-8")
        expect_value_error(lambda: DiffusionSourceConfig.from_yaml(str(bad)),
                           ["bad.yaml", "source_type"])

        broken = copy.deepcopy(base)
        broken["output"]["skeleton"] = "g1_qpos"
        bad.write_text(yaml.safe_dump(broken), encoding="utf-8")
        expect_value_error(lambda: DiffusionSourceConfig.from_yaml(str(bad)),
                           ["bad.yaml", "skeleton"])

        broken = copy.deepcopy(base)
        del broken["generation"]["prompt"]
        bad.write_text(yaml.safe_dump(broken), encoding="utf-8")
        expect_value_error(lambda: DiffusionSourceConfig.from_yaml(str(bad)),
                           ["bad.yaml", "prompt"])
    print("invalid config rejection OK")

    adapter = DiffusionMotionAdapter(config)

    # 3. model not available (nothing downloaded)
    availability = adapter.model_available()
    assert availability["available"] is False
    assert availability["checkpoint_present"] is False
    print("model availability OK (not present, as expected)")

    # 4. generate dry-run + blocked
    dry = adapter.generate(execute=False)
    assert dry["status"] == "dry_run"
    blocked = adapter.generate(execute=True)
    assert blocked["status"] == "blocked", blocked
    assert "not present" in blocked["reason"]
    print("generate dry-run + blocked-without-model OK")

    # 5. raw ingestion: MDM dict and plain ndarray
    frames, njoints = 40, 22
    mdm_results = {
        "motion": np.random.randn(1, njoints, 3, frames).astype(np.float32),
        "text": ["a person stands still and waves the right hand"],
        "lengths": [frames],
    }
    mdm_path = SCRATCH / "results.npy"
    np.save(mdm_path, mdm_results, allow_pickle=True)
    raw = adapter.load_raw_motion(str(mdm_path))
    assert raw.joints.shape == (frames, njoints, 3), raw.joints.shape
    assert raw.skeleton == "humanml3d_22"
    assert "wave" in (raw.text or "")

    plain_path = SCRATCH / "plain.npy"
    np.save(plain_path, np.zeros((10, njoints, 3), dtype=np.float32))
    raw_plain = adapter.load_raw_motion(str(plain_path))
    assert raw_plain.joints.shape == (10, njoints, 3)
    print("raw ingestion OK (MDM dict + plain ndarray)")

    # 5b. general format detection and canonical parsing
    detector = DiffusionMotionFormatDetector()
    mdm_detection = detector.detect(str(mdm_path))
    assert mdm_detection.detected_type == DiffusionMotionType.HUMAN_JOINTS
    assert mdm_detection.required_parser == "MDMHumanML3DParser"
    assert mdm_detection.required_conversion_path == "human_to_g1_retarget"
    assert mdm_detection.confidence >= 0.90

    canonical_human = adapter.load_canonical_motion(str(mdm_path))
    assert canonical_human.motion_type == "human_joints"
    assert canonical_human.joint_positions.shape == (frames, njoints, 3)
    assert canonical_human.skeleton_type == "humanml3d_22"

    robot_qpos = np.zeros((12, 30), dtype=np.float32)
    robot_qpos[:, 2] = 0.78
    robot_qpos[:, 6] = 1.0
    robot_qpos[:, 7:] = raw_plain.joints.shape[0] * 0.0
    robot_npz = SCRATCH / "robot_qpos_diffusion.npz"
    np.savez(
        robot_npz,
        qpos=robot_qpos,
        fps=np.asarray([50.0], dtype=np.float32),
        robot=np.asarray(["g1"]),
        joint_order=np.asarray(["gmt_g1_23"]),
        prompt=np.asarray(["robot qpos diffusion fixture"]),
    )
    robot_detection = detector.detect(str(robot_npz))
    assert robot_detection.detected_type == DiffusionMotionType.ROBOT_QPOS
    assert robot_detection.required_parser == "RobotQposParser"
    assert robot_detection.required_conversion_path == "robot_qpos_normalize"
    canonical_robot = adapter.load_canonical_motion(str(robot_npz))
    assert canonical_robot.motion_type == "robot_qpos"
    assert canonical_robot.qpos.shape == (12, 30)
    robot_motion = adapter.convert(canonical_robot)
    assert robot_motion.name == config.skill_name
    assert robot_motion.source.metadata["detected_type"] == "robot_qpos"
    assert robot_motion.source.metadata["conversion_path"] == "robot_qpos_normalize"
    assert robot_motion.qpos.shape == (12, 30)
    assert robot_motion.qvel.shape == (12, 29)
    robot_library = SCRATCH / "robot_qpos_library"
    robot_status_dir = SCRATCH / "robot_qpos_status"
    robot_status = adapter.convert_file(
        str(robot_npz),
        library_root=str(robot_library),
        status_dir=str(robot_status_dir),
    )
    assert robot_status["status"] == "converted", robot_status
    robot_entry = robot_library / config.skill_name
    assert (robot_entry / "metadata.yaml").exists()
    assert (robot_entry / "qpos.npy").exists()
    assert (robot_entry / "qvel.npy").exists()
    assert (robot_entry / "features.npz").exists()

    unknown_path = SCRATCH / "unknown.csv"
    unknown_path.write_text("not,motion\n1,2\n", encoding="utf-8")
    unknown = detector.detect(str(unknown_path))
    assert unknown.detected_type == DiffusionMotionType.UNKNOWN
    assert unknown.required_conversion_path == "blocked_unknown_format"
    assert unknown.missing_fields
    blocked_status = adapter.convert_file(str(unknown_path), status_dir=str(SCRATCH / "statuses"))
    assert blocked_status["status"] == "blocked_unknown_format"
    assert blocked_status["output_skillmotion"] is None
    assert (SCRATCH / "statuses" / f"{config.skill_name}_conversion_status.json").exists()
    print("format detection + canonical parsing OK")

    # 6. unsupported profiles still refuse to fabricate qpos
    unsupported = copy.deepcopy(base)
    unsupported["retargeting"] = {
        "retarget_profile": "full_body_v1",
        "base_pose_skill": "stable_stand_bridge",
        "active_side": "right",
        "controlled_joints": [
            "right_shoulder_pitch_joint",
            "right_shoulder_roll_joint",
            "right_shoulder_yaw_joint",
            "right_elbow_joint",
        ],
        "output_fps": 50.0,
    }
    with tempfile.TemporaryDirectory() as tmp:
        unsupported_path = Path(tmp) / "unsupported.yaml"
        unsupported_path.write_text(
            yaml.safe_dump(unsupported, sort_keys=False), encoding="utf-8"
        )
        unsupported_adapter = DiffusionMotionAdapter(
            DiffusionSourceConfig.from_yaml(str(unsupported_path))
        )
        try:
            unsupported_adapter.convert(raw)
            raise AssertionError("unsupported profile must raise, not fabricate qpos")
        except DiffusionRetargetingNotImplemented as exc:
            assert "full_body_v1" in str(exc)
    print("unsupported retarget profile correctly blocked OK")

    # 7. export_raw writes raw + status, never a SkillMotion
    lib_before = set(p.name for p in LIBRARY.iterdir()) if LIBRARY.exists() else set()
    status = adapter.export_raw(raw, out_dir=str(SCRATCH / "generated"))
    assert status["skillmotion_export"] == "blocked"
    assert status["frames"] == frames and status["njoints"] == njoints
    raw_joints = Path(status["raw_joints_path"])
    assert raw_joints.exists() and raw_joints.suffix == ".npy"
    assert (SCRATCH / "generated" / f"{config.skill_name}_status.json").exists()
    lib_after = set(p.name for p in LIBRARY.iterdir()) if LIBRARY.exists() else set()
    assert lib_before == lib_after, "export_raw must NOT create a skillmotion_library entry"
    assert not (LIBRARY / f"diffusion_{config.skill_name}").exists()
    print("export_raw OK (raw + status written; no SkillMotion created)")

    assert adapter.conversion_supported is True
    assert "upper_body_wave_v1" in adapter.supported_retarget_profiles
    print("Diffusion adapter smoke validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
