"""Run a headless upstream GMR retarget pass in the isolated GMR environment."""
from __future__ import annotations

import argparse
import contextlib
import importlib
import inspect
import io
import json
import os
from pathlib import Path
import sys
import traceback
import types

import numpy as np
from scipy.spatial.transform import Rotation


HUMANML3D_22_NAMES = [
    "pelvis",
    "left_hip",
    "right_hip",
    "spine",
    "left_knee",
    "right_knee",
    "spine1",
    "left_ankle",
    "right_ankle",
    "chest",
    "left_foot",
    "right_foot",
    "neck",
    "left_collar",
    "right_collar",
    "head",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
]
HUMANML3D_INDEX = {name: idx for idx, name in enumerate(HUMANML3D_22_NAMES)}
HUMANML3D_BRIDGE_JOINTS = [
    "pelvis",
    "chest",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_foot",
    "right_foot",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
]
IDENTITY_QUAT_WXYZ = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float32)


def _humanml3d_root_quaternions(joints: np.ndarray) -> np.ndarray:
    """Recover the root frame already implicit in HumanML3D joint positions."""
    pelvis = joints[:, HUMANML3D_INDEX["pelvis"]]
    up = joints[:, HUMANML3D_INDEX["chest"]] - pelvis
    left = (
        joints[:, HUMANML3D_INDEX["left_hip"]]
        - joints[:, HUMANML3D_INDEX["right_hip"]]
    )
    up /= np.clip(np.linalg.norm(up, axis=1, keepdims=True), 1e-6, None)
    left -= np.sum(left * up, axis=1, keepdims=True) * up
    left /= np.clip(np.linalg.norm(left, axis=1, keepdims=True), 1e-6, None)
    forward = np.cross(left, up)
    forward /= np.clip(np.linalg.norm(forward, axis=1, keepdims=True), 1e-6, None)
    # Robot body axes are x-forward, y-left, z-up.  This is orientation recovery
    # from the source skeleton, while GMR/Mink remains responsible for all IK.
    matrices = np.stack([forward, left, up], axis=2)
    return Rotation.from_matrix(matrices).as_quat(scalar_first=True).astype(np.float32)


def _bootstrap_gmr_modules(gmr_root: Path) -> None:
    pkg_root = gmr_root / "general_motion_retargeting"
    pkg = types.ModuleType("general_motion_retargeting")
    pkg.__path__ = [str(pkg_root)]
    sys.modules["general_motion_retargeting"] = pkg

    utils_pkg = types.ModuleType("general_motion_retargeting.utils")
    utils_pkg.__path__ = [str(pkg_root / "utils")]
    sys.modules["general_motion_retargeting.utils"] = utils_pkg


def _humanml3d_to_gmr_axes(joints: np.ndarray) -> np.ndarray:
    # ponytail: fixed HumanML3D y-up -> GMR z-up remap; revisit only if a future
    # source proves a different axis convention.
    out = np.asarray(joints, dtype=np.float32)[..., [0, 2, 1]].copy()
    out[..., 1] *= -1.0
    return out


def _load_mdm_results(args):
    raw = np.load(str(args.source_motion), allow_pickle=True)
    payload = raw.item() if hasattr(raw, "item") else raw
    if not isinstance(payload, dict) or "motion" not in payload:
        raise ValueError("mdm_results_npy requires a dict payload with key 'motion'")

    motion = np.asarray(payload["motion"], dtype=np.float32)
    if motion.ndim == 4:
        motion = motion[0]
        motion = np.transpose(motion, (2, 0, 1))
    if motion.ndim != 3 or motion.shape[1] < 22 or motion.shape[2] != 3:
        raise ValueError(f"unexpected HumanML3D motion shape: {motion.shape}")
    start = max(int(args.start_frame or 0), 0)
    end = int(args.end_frame) if args.end_frame is not None else int(motion.shape[0])
    motion = motion[start:end]

    joints = _humanml3d_to_gmr_axes(motion)
    frame_time = 1.0 / float(payload.get("fps", 20.0))
    head_z = joints[:, HUMANML3D_INDEX["head"], 2]
    foot_z = np.minimum(
        joints[:, HUMANML3D_INDEX["left_foot"], 2],
        joints[:, HUMANML3D_INDEX["right_foot"], 2],
    )
    human_height = float(np.median(head_z - foot_z))
    human_height = float(np.clip(human_height, 1.0, 2.2))

    root_quaternions = _humanml3d_root_quaternions(joints)
    frames = []
    for frame, root_quat in zip(joints, root_quaternions):
        frames.append(
            {
                name: [
                    frame[HUMANML3D_INDEX[name]].copy(),
                    root_quat.copy() if name == "pelvis" else IDENTITY_QUAT_WXYZ.copy(),
                ]
                for name in HUMANML3D_BRIDGE_JOINTS
            }
        )

    prompt = None
    texts = payload.get("text")
    if isinstance(texts, (list, tuple)) and texts:
        prompt = str(texts[0])
    return frames, human_height, frame_time, "humanml3d_positions", {
        "bridge_mode": "humanml3d_positions_pose_only",
        "bridge_rotation_source": "pelvis_frame_from_hips_and_chest; identity_other_joints",
        "human_frame_axes": "humanml3d[x,y,z]_to_gmr[x,-z,y]",
        "human_height_estimate_m": human_height,
        "bridge_joint_names": list(HUMANML3D_BRIDGE_JOINTS),
        "input_motion_shape": [int(v) for v in motion.shape],
        "text_prompt": prompt,
    }


def _load_frames(args, source_format: str, runtime=None):
    if source_format == "xsens_bvh":
        xsens = importlib.import_module("general_motion_retargeting.utils.xsens")
        load_args = types.SimpleNamespace(
            bvh_file=str(args.source_motion),
            scale=float(args.scale),
            start=args.start_frame,
            end=args.end_frame,
            reset_to_zero=bool(args.reset_to_zero),
            bvh_format=args.bvh_format,
        )
        frames, human_height, frame_time = xsens.load_xsens_file(load_args)
        return frames, float(human_height), float(frame_time), "bvh_xsens", {}
    if source_format == "mdm_results_npy":
        return _load_mdm_results(args)
    if source_format == "amass_smplx":
        if not args.smplx_body_model_path:
            raise ValueError("amass_smplx requires --smplx-body-model-path")
        smpl = importlib.import_module("general_motion_retargeting.utils.smpl")
        data, body_model, output, human_height = smpl.load_smplx_file(
            args.source_motion,
            args.smplx_body_model_path,
            body_model_cache=None if runtime is None else runtime["body_models"],
            device="cpu" if runtime is None else runtime["smplx_device"],
            batch_size=None if runtime is None else runtime["smplx_batch_size"],
        )
        frames, fps = smpl.get_smplx_data_offline_fast(
            data, body_model, output, tgt_fps=30
        )
        start = max(int(args.start_frame or 0), 0)
        end = int(args.end_frame) if args.end_frame is not None else len(frames)
        frames = frames[start:end]
        return frames, float(human_height), 1.0 / float(fps), "smplx", {
            "bridge_mode": "official_gmr_smplx",
            "surface_model_type": str(data.get("surface_model_type", "smplx")),
            "gender": str(data.get("gender", "neutral")),
            "smplx_device": "cpu" if runtime is None else runtime["smplx_device"],
            "input_motion_shape": [int(data["pose_body"].shape[0]), 63],
        }
    raise ValueError(f"unsupported source_format for helper: {source_format}")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", required=True)
    parser.add_argument("--gmr-root", required=True)
    parser.add_argument("--source-motion")
    parser.add_argument("--source-format")
    parser.add_argument("--target-robot", default="unitree_g1_23dof")
    parser.add_argument("--robot-xml-path", required=True)
    parser.add_argument("--ik-config-path", required=True)
    parser.add_argument("--output-path")
    parser.add_argument("--summary-path")
    parser.add_argument("--start-frame", type=int, default=None)
    parser.add_argument("--end-frame", type=int, default=None)
    parser.add_argument("--scale", type=float, default=0.01)
    parser.add_argument("--bvh-format", default="3DSM")
    parser.add_argument("--smplx-body-model-path", default=None)
    parser.add_argument("--smplx-device", choices=("auto", "cpu", "cuda"), default="cpu")
    parser.add_argument("--smplx-batch-size", type=int, default=512)
    parser.add_argument("--reset-to-zero", action="store_true", default=False)
    parser.add_argument("--worker", action="store_true")
    return parser


def _validate_request(args) -> None:
    missing = [
        name
        for name in ("source_motion", "source_format", "output_path", "summary_path")
        if not getattr(args, name, None)
    ]
    if missing:
        raise ValueError(f"missing request fields: {', '.join(missing)}")
    if args.source_format == "amass_smplx" and not args.smplx_body_model_path:
        raise ValueError("amass_smplx requires --smplx-body-model-path")


def _build_runtime(args):
    repo_root = Path(args.repo_root).resolve()
    gmr_root = Path(args.gmr_root).resolve()
    _bootstrap_gmr_modules(gmr_root)
    params = importlib.import_module("general_motion_retargeting.params")
    motion_retarget = importlib.import_module("general_motion_retargeting.motion_retarget")
    torch = importlib.import_module("torch")
    device = args.smplx_device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("smplx_device=cuda requested but this GMR runtime is CPU-only")
    return {
        "repo_root": repo_root,
        "gmr_root": gmr_root,
        "params": params,
        "motion_retarget": motion_retarget,
        "body_models": {},
        "smplx_device": device,
        "smplx_batch_size": int(args.smplx_batch_size) if device == "cuda" else None,
    }


def _run_request(args, runtime) -> None:
    _validate_request(args)

    repo_root = runtime["repo_root"]
    gmr_root = runtime["gmr_root"]
    robot_xml_path = Path(args.robot_xml_path).resolve()
    ik_config_path = Path(args.ik_config_path).resolve()
    output_path = Path(args.output_path).resolve()
    summary_path = Path(args.summary_path).resolve()

    params = runtime["params"]
    motion_retarget = runtime["motion_retarget"]

    if args.source_format == "amass_smplx":
        config = json.loads(ik_config_path.read_text(encoding="utf-8"))
        # ponytail: official SMPL-X IK values, only rename the two toe bodies
        # absent from HumaSkill's 23-DoF G1 XML.
        for table in ("ik_match_table1", "ik_match_table2"):
            for side in ("left", "right"):
                old = f"{side}_toe_link"
                new = f"{side}_ankle_roll_link"
                config[table][new] = config[table].pop(old)
        ik_config_path = summary_path.parent / "smplx_to_g1_23dof.json"
        ik_config_path.write_text(json.dumps(config), encoding="utf-8")

    params.ROBOT_XML_DICT[args.target_robot] = robot_xml_path
    frames, human_height, frame_time, gmr_src_human, bridge_summary = _load_frames(
        args, args.source_format, runtime
    )
    params.IK_CONFIG_DICT.setdefault(gmr_src_human, {})[args.target_robot] = ik_config_path
    retarget_kwargs = {
        "src_human": gmr_src_human,
        "tgt_robot": args.target_robot,
        "actual_human_height": human_height,
        "verbose": False,
        "use_velocity_limit": gmr_src_human == "smplx",
    }
    signature = inspect.signature(motion_retarget.GeneralMotionRetargeting)
    if "joint_limit_margin" in signature.parameters:
        retarget_kwargs["joint_limit_margin"] = 0.01 if gmr_src_human == "smplx" else 0.0
    retargeter = motion_retarget.GeneralMotionRetargeting(**retarget_kwargs)

    qpos = []
    err1 = []
    err2 = []
    if gmr_src_human in {"humanml3d_positions", "smplx"} and frames:
        # The floating base starts at MuJoCo's neutral pose. Let the existing
        # GMR/Mink solver converge to frame zero before recording the clip.
        for _ in range(20 if gmr_src_human == "smplx" else 10):
            retargeter.retarget(frames[0])
    for frame in frames:
        q = retargeter.retarget(frame)
        qpos.append(q.astype(np.float32))
        err1.append(float(retargeter.error1()))
        err2.append(float(retargeter.error2()))

    qpos_arr = np.asarray(qpos, dtype=np.float32)
    source_fps = 1.0 / frame_time
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        output_path,
        qpos_wxyz=qpos_arr,
        source_fps=np.asarray([source_fps], dtype=np.float32),
        error1=np.asarray(err1, dtype=np.float32),
        error2=np.asarray(err2, dtype=np.float32),
    )

    expected_joint_names = [name for name, _idx in sorted(retargeter.robot_dof_names.items(), key=lambda item: item[1])]
    summary = {
        "status": "ok",
        "repo_root": str(repo_root),
        "gmr_root": str(gmr_root),
        "source_motion": str(Path(args.source_motion).resolve()),
        "source_format": args.source_format,
        "gmr_src_human": gmr_src_human,
        "target_robot": args.target_robot,
        "robot_xml_path": str(robot_xml_path),
        "ik_config_path": str(ik_config_path),
        "frames_loaded": len(frames),
        "source_fps": source_fps,
        "human_height": human_height,
        "qpos_shape": [int(v) for v in qpos_arr.shape],
        "robot_dof_names": retargeter.robot_dof_names,
        "robot_motor_names": retargeter.robot_motor_names,
        "gmr_error1_max": max(err1) if err1 else 0.0,
        "gmr_error2_max": max(err2) if err2 else 0.0,
        "gmr_error1_mean": float(np.mean(err1)) if err1 else 0.0,
        "gmr_error2_mean": float(np.mean(err2)) if err2 else 0.0,
        "expected_joint_names": expected_joint_names,
        "persistent_worker_pid": os.getpid(),
        "smplx_body_models_cached": len(runtime["body_models"]),
        **bridge_summary,
    }
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")


def _worker_loop(args) -> int:
    # ponytail: one JSON line per request keeps the official GMR process warm;
    # protocol stays serial inside each worker, parallelism comes from the pool.
    protocol = sys.stdout
    runtime = None
    for line in sys.stdin:
        noise = io.StringIO()
        try:
            payload = json.loads(line)
            if payload.get("command") == "close":
                break
            request = argparse.Namespace(**vars(args))
            for key, value in payload.items():
                if hasattr(request, key):
                    setattr(request, key, value)
            with contextlib.redirect_stdout(noise), contextlib.redirect_stderr(noise):
                if runtime is None:
                    runtime = _build_runtime(request)
                _run_request(request, runtime)
            response = {"status": "ok", "pid": os.getpid()}
        except Exception as exc:  # noqa: BLE001
            response = {
                "status": "error",
                "error": f"{type(exc).__name__}:{exc}",
                "traceback": traceback.format_exc()[-4000:],
                "log_tail": noise.getvalue()[-4000:],
            }
        protocol.write(json.dumps(response) + "\n")
        protocol.flush()
    return 0


def main() -> int:
    args = _parser().parse_args()
    if args.worker:
        return _worker_loop(args)
    runtime = _build_runtime(args)
    _run_request(args, runtime)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
