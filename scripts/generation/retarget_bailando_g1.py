"""Retarget one Bailando 60 FPS SMPL-24 sample into a candidate G1 skill."""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from source_adapter.diffusion.gmr_retarget import GMRRetargetAdapter
from source_adapter.skill import save_skill


def to_humanml22_30fps(joints: np.ndarray) -> tuple[np.ndarray, float]:
    value = np.asarray(joints, dtype=np.float32)
    if value.ndim != 3 or value.shape[1:] != (24, 3) or not np.isfinite(value).all():
        raise ValueError(f"Invalid Bailando SMPL-24 joints: {value.shape}")
    floor_y = float(np.quantile(np.min(value[:, [10, 11], 1], axis=1), 0.05))
    grounded = value[::2].copy()
    grounded[..., 1] -= floor_y
    result = grounded[:, :22, [2, 1, 0]].copy()
    result[..., 2] *= -1
    return result, floor_y


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--skill-name", required=True)
    parser.add_argument("--status", type=Path, required=True)
    args = parser.parse_args()
    generated = json.loads(args.source.with_suffix(".json").read_text())
    if generated["status"] != "generated":
        raise ValueError("Bailando source has no successful generation record")
    with np.load(args.source, allow_pickle=False) as sample:
        if float(sample["fps"]) != 60.0:
            raise ValueError("Bailando source must be 60 FPS")
        joints, floor_y = to_humanml22_30fps(sample["joints"])
    args.output_root.mkdir(parents=True, exist_ok=True)
    bridge = args.output_root / f"{generated['trial_key']}_humanml22.npy"
    np.save(bridge, {"motion": joints, "fps": 30.0, "text": ["music-conditioned dance"]})
    result = GMRRetargetAdapter(repo_root=Path.cwd(), align_heading_to_stand=True).retarget(
        source_motion=bridge, source_format="mdm_results_npy",
        target_robot="g1_23dof", output_fps=30, skill_name=args.skill_name,
    )
    status = {
        "trial_key": generated["trial_key"], "status": result.get("status"),
        "reason": result.get("reason"), "diagnostics": result.get("diagnostics", {}),
        "source": str(args.source), "source_sha256": sha256(args.source.read_bytes()).hexdigest(),
        "music": generated["music"], "floor_y": floor_y,
        "native_frames": len(joints) * 2, "bridge": str(bridge), "admitted": False,
    }
    if result.get("status") == "ok":
        motion = result["skill"]
        motion.source.type = "diffusion_generated"
        motion.source.adapter = "Bailando SMPL-24 positions + GMRRetargetAdapter"
        motion.source.metadata.update({
            "model_name": "Bailando", "model_type": generated["model_type"],
            "official_repository": generated["official_repository"],
            "official_commit": generated["official_commit"],
            "vqvae_sha256": generated["vqvae_sha256"],
            "gpt_sha256": generated["gpt_sha256"],
            "music_input_sha256": generated["music_sha256"],
            "seed": generated["seed"], "native_fps": 60.0,
            "test_time_gradient_updates": 0,
        })
        motion.semantic_metadata["description"] = "Bailando music-generated dance retargeted to G1; pending physical and semantic review."
        asset = save_skill(motion, str(args.output_root))
        status.update({"candidate_asset_path": str(asset), "candidate_asset_id": motion.asset_id,
                       "frames": motion.num_frames, "fps": motion.fps, "dof": motion.dof})
    args.status.parent.mkdir(parents=True, exist_ok=True)
    args.status.write_text(json.dumps(status, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps(status, ensure_ascii=False, default=str))
    if status["status"] != "ok":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
