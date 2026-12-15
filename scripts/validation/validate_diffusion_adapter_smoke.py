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
     assets/actions/skills/. Supported Skill conversion is covered by
     validate_diffusion_retarget_upper_body.py.

A tiny synthetic MDM-style results.npy is created in a scratch dir purely to
exercise ingestion; it is never claimed to be real diffusion output and never
becomes a Skill. The one real-wave full-body check prefers the shared
`external/.../generated/results.npy` sample only when its embedded prompt still
matches the wave prompt; otherwise it regenerates a local wave sample in the
scratch area when the isolated MDM env is available.
"""
import copy
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.diffusion.diffusion_formats import (
    DiffusionMotionFormatDetector,
    DiffusionMotionType,
)
from source_adapter.diffusion.diffusion_motion import (
    DiffusionMotionAdapter,
    DiffusionRetargetingNotImplemented,
    DiffusionSourceConfig,
)

CONFIG_PATH = REPO_ROOT / "configs" / "sources" / "diffusion_mdm.yaml"
EXAMPLE_CONFIGS = [
    REPO_ROOT / "configs" / "sources" / "diffusion_mdm_wave_real.yaml",
    REPO_ROOT / "configs" / "sources" / "diffusion_full_body_crouch_subclip_gmr.yaml",
    REPO_ROOT / "configs" / "sources" / "diffusion_full_body_kick_subclip_gmr.yaml",
    REPO_ROOT / "configs" / "sources" / "diffusion_humanml3d_fixture.yaml",
    REPO_ROOT / "configs" / "sources" / "diffusion_robot_qpos_example.yaml",
    REPO_ROOT / "configs" / "sources" / "diffusion_unsupported_full_body.yaml",
    REPO_ROOT / "configs" / "sources" / "diffusion_unknown_format_example.yaml",
]
SCRATCH = REPO_ROOT / "outputs" / "diffusion_smoke"
LIBRARY = REPO_ROOT / "assets/actions/skills"
REAL_MDM_RESULTS = (
    REPO_ROOT
    / "external"
    / "motion_sources"
    / "diffusion_models"
    / "mdm"
    / "generated"
    / "results.npy"
)
MDM_ROOT = Path(
    os.path.expandvars(
        os.environ.get(
            "HUMASKILL_MDM_ROOT",
            str(
                REPO_ROOT
                / "external"
                / "motion_sources"
                / "diffusion_models"
                / "mdm"
            ),
        )
    )
).resolve()


def _mdm_python() -> Path:
    configured = os.environ.get("HUMASKILL_MDM_PYTHON")
    if configured:
        # Keep the venv launcher path intact. Resolving its symlink to the base
        # interpreter bypasses the venv's site-packages on POSIX.
        return Path(os.path.expandvars(configured)).expanduser().absolute()
    candidates = (
        MDM_ROOT / "venv" / "bin" / "python",
        MDM_ROOT / "venv" / "Scripts" / "python.exe",
    )
    return next((candidate for candidate in candidates if candidate.exists()), candidates[0])


MDM_PYTHON = _mdm_python()
MDM_SCRIPT = REPO_ROOT / "scripts" / "diffusion" / "generate_mdm_motion.py"
MDM_REPO = MDM_ROOT / "repo"
MDM_CHECKPOINT = (
    MDM_ROOT / "checkpoints" / "humanml_enc_512_50steps" / "model000750000.pt"
)
WAVE_PROMPT = "a person stands still and waves their right hand"


def expect_value_error(build, must_mention):
    try:
        build()
    except ValueError as exc:
        msg = str(exc)
        for token in must_mention:
            assert token in msg, f"ValueError must mention {token!r}: {msg}"
        return
    raise AssertionError(f"expected ValueError mentioning {must_mention}")


def _results_prompt(path: Path) -> str:
    try:
        payload = np.load(path, allow_pickle=True)
        payload = payload.item() if hasattr(payload, "item") else payload
        text = payload.get("text") if isinstance(payload, dict) else None
    except Exception:
        return ""
    if isinstance(text, np.ndarray):
        text = text.tolist()
    if isinstance(text, (list, tuple)):
        return str(text[0] if text else "")
    return str(text or "")


def _ensure_real_wave_sample(scratch_root: Path) -> Path:
    if REAL_MDM_RESULTS.exists() and _results_prompt(REAL_MDM_RESULTS).strip() == WAVE_PROMPT:
        return REAL_MDM_RESULTS

    if all(path.exists() for path in (MDM_PYTHON, MDM_SCRIPT, MDM_REPO, MDM_CHECKPOINT)):
        out_path = scratch_root / "real_wave_results.npy"
        completed = subprocess.run(
            [
                str(MDM_PYTHON),
                str(MDM_SCRIPT),
                "--text",
                WAVE_PROMPT,
                "--motion-length",
                "4.0",
                "--seed",
                "10",
                "--out",
                str(out_path),
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=600.0,
        )
        assert completed.returncode == 0, {
            "cmd": completed.args,
            "stdout_tail": (completed.stdout or "")[-2000:],
            "stderr_tail": (completed.stderr or "")[-2000:],
        }
        assert out_path.exists(), out_path
        assert _results_prompt(out_path).strip() == WAVE_PROMPT, _results_prompt(out_path)
        return out_path

    raise AssertionError(
        "real wave MDM sample missing or overwritten, and isolated MDM assets are not "
        "available to regenerate it"
    )


def main() -> int:
    if SCRATCH.exists():
        shutil.rmtree(SCRATCH)
    SCRATCH.mkdir(parents=True)

    # 1. config parses
    config = DiffusionSourceConfig.from_yaml(str(CONFIG_PATH))
    assert config.model_name == "mdm"
    assert config.skeleton == "humanml3d_22"
    assert config.skill_type == "upper_body_gesture"
    previous_cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            cwd_config = DiffusionSourceConfig.from_yaml(
                "configs/sources/diffusion_mdm.yaml"
            )
            assert Path(cwd_config.repo_dir).is_absolute()
            assert Path(cwd_config.base_library_root).resolve() == LIBRARY.resolve()
            assert DiffusionMotionAdapter(cwd_config)._resolve(
                cwd_config.raw_output_dir
            ).is_absolute()
        finally:
            os.chdir(previous_cwd)
    print("diffusion config paths are launch-directory independent OK")
    for example in EXAMPLE_CONFIGS:
        parsed = DiffusionSourceConfig.from_yaml(str(example))
        assert parsed.source_name
    robot_example = DiffusionSourceConfig.from_yaml(
        str(REPO_ROOT / "configs" / "sources" / "diffusion_robot_qpos_example.yaml")
    )
    assert robot_example.output_representation == "robot_qpos"
    assert robot_example.skeleton == ""
    assert robot_example.joint_order == "gmt_g1_23"
    crouch_subclip = DiffusionSourceConfig.from_yaml(
        str(REPO_ROOT / "configs" / "sources" / "diffusion_full_body_crouch_subclip_gmr.yaml")
    )
    assert crouch_subclip.start_frame == 20
    assert crouch_subclip.end_frame == 60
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

        broken = copy.deepcopy(base)
        broken["retargeting"] = {
            "retarget_profile": "full_body_humanml3d_gmr_v1",
            "base_pose_skill": "stable_stand_bridge",
            "output_fps": 30.0,
            "start_frame": 60,
            "end_frame": 20,
        }
        bad.write_text(yaml.safe_dump(broken), encoding="utf-8")
        expect_value_error(lambda: DiffusionSourceConfig.from_yaml(str(bad)),
                           ["bad.yaml", "retargeting.end_frame"])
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
    previous_cwd = Path.cwd()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            os.chdir(tmp)
            cwd_motion = adapter.convert(raw)
            assert cwd_motion.qpos.shape[1] == 30
            assert cwd_motion.source.type == "diffusion_generated"
        finally:
            os.chdir(previous_cwd)
    print("upper-body retarget resolves semantic base skill outside repo cwd OK")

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
    assert robot_motion.source.metadata["temporal_smoothing"] == {
        "window_frames": 5,
        "method": "centered_moving_average",
        "applied_to": "dof_pos",
    }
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
    robot_entry = Path(robot_status["output_skill"])
    assert robot_entry.parent == robot_library
    assert robot_entry.name.startswith("sm_")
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
    assert blocked_status["output_skill"] is None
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

    # 6b. file-based full-body diffusion path should surface the GMR bridge block
    full_body_cfg = DiffusionSourceConfig.from_yaml(
        str(REPO_ROOT / "configs" / "sources" / "diffusion_unsupported_full_body.yaml")
    )
    full_body_adapter = DiffusionMotionAdapter(full_body_cfg)
    full_body_status = full_body_adapter.convert_file(
        str(mdm_path),
        status_dir=str(SCRATCH / "full_body_status"),
    )
    assert full_body_status["status"] == "blocked_retarget_not_implemented", full_body_status
    assert full_body_status["reason"] == "retarget_profile_not_supported", full_body_status
    assert full_body_status["diagnostics"]["requested_retarget_profile"] == "full_body_dance_v1"
    assert (
        full_body_status["diagnostics"]["supported_full_body_profiles"]
        == ["full_body_humanml3d_gmr_v1"]
    )
    print("unsupported full-body diffusion profile still blocked honestly OK")

    # 6c. real MDM HumanML3D wave can take the GMR full-body path when a
    # dedicated bridge profile is requested.
    real_mdm_path = _ensure_real_wave_sample(SCRATCH)
    assert real_mdm_path.exists(), real_mdm_path
    supported = copy.deepcopy(base)
    supported["source_name"] = "diffusion_full_body_wave_gmr"
    supported["output"]["skill_name"] = "diffusion_full_body_wave_gmr"
    supported["output"]["skill_export_path"] = "assets/actions/skills/diffusion_full_body_wave_gmr"
    supported["role"]["skill_type"] = "full_body"
    supported["retargeting"] = {
        "retarget_profile": "full_body_humanml3d_gmr_v1",
        "base_pose_skill": "stable_stand_bridge",
        "base_library_root": "assets/actions/skills",
        "active_side": "full_body",
        "controlled_joints": [],
        "output_fps": 30.0,
    }
    with tempfile.TemporaryDirectory() as tmp:
        supported_path = Path(tmp) / "supported_full_body.yaml"
        supported_path.write_text(
            yaml.safe_dump(supported, sort_keys=False), encoding="utf-8"
        )
        supported_adapter = DiffusionMotionAdapter(
            DiffusionSourceConfig.from_yaml(str(supported_path))
        )
        supported_library = SCRATCH / "full_body_wave_gmr_library"
        supported_status_dir = SCRATCH / "full_body_wave_gmr_status"
        supported_status = supported_adapter.convert_file(
            str(real_mdm_path),
            library_root=str(supported_library),
            status_dir=str(supported_status_dir),
        )
        assert supported_status["status"] == "converted", supported_status
        assert supported_status["conversion_path"] == "gmr_full_body_retarget"
        assert supported_status["retarget_profile"] == "full_body_humanml3d_gmr_v1"
        assert supported_status["output_skill"] is not None
        assert supported_status["reason"] == "gmr_retarget_ok"
        assert supported_status["diagnostics"]["tracker_audit"]["status"] == "tracked"
        supported_entry = Path(supported_status["output_skill"])
        assert supported_entry.parent == supported_library
        assert supported_entry.name.startswith("sm_")
        assert supported_entry.exists()
    print("full-body diffusion GMR path now clears tracker audit on the wave sample OK")

    # 7. export_raw writes raw + status, never a Skill
    lib_before = set(p.name for p in LIBRARY.iterdir()) if LIBRARY.exists() else set()
    status = adapter.export_raw(raw, out_dir=str(SCRATCH / "generated"))
    assert status["skill_export"] == "blocked"
    assert status["frames"] == frames and status["njoints"] == njoints
    raw_joints = Path(status["raw_joints_path"])
    assert raw_joints.exists() and raw_joints.suffix == ".npy"
    assert (SCRATCH / "generated" / f"{config.skill_name}_status.json").exists()
    lib_after = set(p.name for p in LIBRARY.iterdir()) if LIBRARY.exists() else set()
    assert lib_before == lib_after, "export_raw must NOT create a assets/actions/skills entry"
    assert not (LIBRARY / f"diffusion_{config.skill_name}").exists()
    print("export_raw OK (raw + status written; no Skill created)")

    assert adapter.conversion_supported is True
    assert "upper_body_wave_v1" in adapter.supported_retarget_profiles
    print("Diffusion adapter smoke validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
