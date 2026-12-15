"""Convert one RoboGesture inference NPZ into an isolated GMT G1 gesture candidate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from xml.etree import ElementTree

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from execution_runtime.g1_joints import JOINT_ORDERS
from source_adapter.diffusion.diffusion_formats import CanonicalRobotMotion
from source_adapter.qpos.robot_motion_normalizer import RobotMotionNormalizer, RobotMotionNormalizerConfig
from source_adapter.skill import save_skill


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def convert(raw: np.ndarray, source_names: list[str], stand: np.ndarray) -> np.ndarray:
    target_names = JOINT_ORDERS["gmt_g1_23"]
    if raw.ndim != 2 or raw.shape[1] != 60 or len(raw) < 2 or not np.isfinite(raw).all():
        raise ValueError("RoboGesture qpos must be finite [T,60] with at least two frames")
    if len(source_names) != 53 or len(set(source_names)) != 53 or not set(target_names) <= set(source_names):
        raise ValueError("official RoboGesture joint names do not cover GMT G1")
    if stand.ndim != 2 or stand.shape[1] != 30 or not np.isfinite(stand).all():
        raise ValueError("standing anchor must be finite GMT G1 qpos [T,30]")
    if not np.allclose(raw[:, :19], 0.0, atol=1e-5):
        raise ValueError("RoboGesture offline motion no longer has fixed root and zero legs")
    qpos = np.zeros((len(raw), 30), dtype=np.float32)
    qpos[:, 2] = np.median(stand[-min(30, len(stand)):, 2])
    qpos[:, 6] = 1.0  # GMT SkillMotion stores root rotation as xyzw.
    qpos[:, 7:19] = np.median(stand[-min(30, len(stand)):, 7:19], axis=0)
    for index, name in enumerate(target_names[12:], start=19):
        qpos[:, index] = raw[:, 7 + source_names.index(name)]
    return qpos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--official-xml", type=Path, required=True)
    parser.add_argument("--stand-qpos", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--skill-name", required=True)
    args = parser.parse_args()
    with np.load(args.input, allow_pickle=False) as source:
        raw = np.asarray(source["qpos"], dtype=np.float32)
        fps = float(source["fps"]) if "fps" in source else 30.0
    if fps != 30.0 or not args.audio.is_file():
        raise ValueError("RoboGesture input requires a paired WAV and 30 FPS motion")
    source_names = [joint.attrib["name"] for joint in ElementTree.parse(args.official_xml).getroot().findall(".//worldbody//joint")]
    qpos = convert(raw, source_names, np.load(args.stand_qpos))
    metadata = {
        "model_name": "RoboGesture", "model_type": "audio-conditioned gesture generator",
        "official_repository": "https://github.com/GalaxyGeneralRobotics/RoboGesture",
        "source_sha256": sha256(args.input), "audio_sha256": sha256(args.audio),
        "stand_anchor_sha256": sha256(args.stand_qpos),
        "conversion": "official waist and shoulder/elbow angles; validated CHOREO standing root and legs",
        "dropped_source_joints": [name for name in source_names if name not in JOINT_ORDERS["gmt_g1_23"]],
        "test_time_gradient_updates": 0,
    }
    canonical = CanonicalRobotMotion(
        motion_type="robot_qpos", fps=fps, num_frames=len(qpos),
        source_path=str(args.input.resolve()), source_model="RoboGesture",
        prompt=args.skill_name.replace("_", " "), robot="g1", qpos=qpos,
        joint_order="gmt_g1_23", root_quat_order="xyzw", metadata=metadata,
    )
    normalizer = RobotMotionNormalizer(RobotMotionNormalizerConfig(
        robot_xml_path=str(ROOT / "assets/robots/g1/g1.xml"),
    ))
    skill = normalizer.normalize(canonical, args.skill_name, skill_type="upper_body_gesture")
    path = save_skill(skill, str(args.output_root))
    report = {"candidate_asset_id": skill.asset_id, "candidate_asset_path": str(path),
              "frames": skill.num_frames, "fps": skill.fps, "source_sha256": metadata["source_sha256"],
              "audio_sha256": metadata["audio_sha256"], "admitted": False}
    print(json.dumps(report, ensure_ascii=False))


if __name__ == "__main__":
    main()
