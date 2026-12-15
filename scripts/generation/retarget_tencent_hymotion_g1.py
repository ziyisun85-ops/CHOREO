"""Convert one official HY-Motion-1.0 SMPL-H sample into a candidate G1 skill."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def smplh_to_humanml_joints(source: Path, wooden_root: Path) -> np.ndarray:
    """Use the official wooden rest skeleton to recover the first 22 SMPL-H joints."""
    with np.load(source, allow_pickle=False) as sample:
        poses = np.asarray(sample["poses"], dtype=np.float64)
        trans = np.asarray(sample["trans"], dtype=np.float64)
    rest = np.fromfile(wooden_root / "j_template.bin", dtype="<f4").reshape(52, 3)
    parents = np.fromfile(wooden_root / "kintree.bin", dtype="<i4")
    if poses.ndim != 2 or poses.shape[1] != 156 or trans.shape != (len(poses), 3):
        raise ValueError(f"Unexpected HY-Motion pose/trans shapes: {poses.shape}, {trans.shape}")
    if len(parents) != 52 or parents[0] != -1 or not np.isfinite(poses).all() or not np.isfinite(trans).all():
        raise ValueError("Invalid SMPL-H sample or official skeleton")
    local_rot = Rotation.from_rotvec(poses[:, :66].reshape(-1, 3)).as_matrix().reshape(-1, 22, 3, 3)
    world_rot = np.zeros_like(local_rot)
    joints = np.zeros((len(poses), 22, 3), dtype=np.float64)
    world_rot[:, 0] = local_rot[:, 0]
    joints[:, 0] = rest[0] + trans
    for index in range(1, 22):
        parent = int(parents[index])
        if not 0 <= parent < index:
            raise ValueError(f"Invalid official skeleton parent at joint {index}: {parent}")
        world_rot[:, index] = world_rot[:, parent] @ local_rot[:, index]
        joints[:, index] = joints[:, parent] + np.einsum(
            "tij,j->ti", world_rot[:, parent], rest[index] - rest[parent]
        )
    # Official SMPL-H axes are x-left, y-up, z-forward; the existing HumanML3D
    # bridge converts [x, y, z] to GMR [x, -z, y].
    humanml = joints[..., [2, 1, 0]].copy()
    humanml[..., 2] *= -1
    if not np.isfinite(humanml).all():
        raise ValueError("Nonfinite recovered joints")
    return humanml.astype(np.float32)


def main() -> None:
    from source_adapter.diffusion.gmr_retarget import GMRRetargetAdapter
    from source_adapter.skill import save_skill

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--wooden-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--skill-name", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--source-commit", required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--status", type=Path, required=True)
    args = parser.parse_args()

    source_hash = sha256(args.source.read_bytes()).hexdigest()
    trial_key = sha256(f"HY-Motion-1.0-Lite|{source_hash}|{args.skill_name}".encode()).hexdigest()[:16]
    bridge = args.output_root / f"{trial_key}_humanml22.npy"
    args.output_root.mkdir(parents=True, exist_ok=True)
    try:
        joints = smplh_to_humanml_joints(args.source, args.wooden_root)
        np.save(bridge, {"motion": joints, "fps": 30.0, "text": [args.prompt]})
        result = GMRRetargetAdapter(repo_root=Path.cwd(), align_heading_to_stand=True).retarget(
            source_motion=bridge,
            source_format="mdm_results_npy",
            target_robot="g1_23dof",
            output_fps=30,
            skill_name=args.skill_name,
        )
        status = {
            "trial_key": trial_key,
            "status": result.get("status"),
            "reason": result.get("reason"),
            "diagnostics": result.get("diagnostics", {}),
            "source": str(args.source),
            "source_sha256": source_hash,
            "bridge": str(bridge),
            "prompt": args.prompt,
            "admitted": False,
        }
        if result.get("status") == "ok":
            motion = result["skill"]
            motion.source.type = "text_motion_generated"
            motion.source.adapter = "Tencent HY-Motion-1.0-Lite SMPL-H FK + GMRRetargetAdapter"
            motion.source.metadata.update({
                "model_name": "HY-Motion-1.0-Lite",
                "model_type": "text-conditioned flow-matching DiT motion generator",
                "official_repository": "https://github.com/Tencent-Hunyuan/HY-Motion-1.0",
                "official_commit": args.source_commit,
                "checkpoint_sha256": args.checkpoint_sha256,
                "prompt": args.prompt,
                "native_representation": "SMPL-H 52-joint axis-angle, 30 fps",
                "test_time_gradient_updates": 0,
            })
            motion.semantic_metadata["description"] = (
                "HY-Motion-1.0-Lite-generated motion retargeted to G1; pending physical review."
            )
            path = save_skill(motion, str(args.output_root))
            status.update({"candidate_asset_path": str(path), "candidate_asset_id": motion.asset_id,
                           "frames": motion.num_frames, "fps": motion.fps, "dof": motion.dof})
    except Exception as exc:
        status = {"trial_key": trial_key, "status": "failed", "reason": f"{type(exc).__name__}: {exc}",
                  "source": str(args.source), "source_sha256": source_hash, "prompt": args.prompt,
                  "admitted": False}
    args.status.parent.mkdir(parents=True, exist_ok=True)
    args.status.write_text(json.dumps(status, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps(status, ensure_ascii=False, default=str))
    if status["status"] != "ok":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
