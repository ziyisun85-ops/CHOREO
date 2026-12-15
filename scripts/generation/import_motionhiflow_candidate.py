"""Retarget a genuine MotionHiFlow 22-joint sample to a G1 candidate SkillMotion."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from source_adapter.diffusion.gmr_retarget import GMRRetargetAdapter
from source_adapter.skill import save_skill


def digest(path: Path) -> str:
    h = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument("--skill-name", required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    source_hash = digest(args.source)
    trial_key = sha256(f"MotionHiFlow|{source_hash}|{args.skill_name}".encode()).hexdigest()[:16]
    retargeter = GMRRetargetAdapter(repo_root=Path.cwd(), align_heading_to_stand=True)
    result = retargeter.retarget(
        source_motion=args.source,
        source_format="mdm_results_npy",
        target_robot="g1_23dof",
        output_fps=30,
        skill_name=args.skill_name,
    )
    status = {
        "trial_key": trial_key, "status": result.get("status"), "reason": result.get("reason"),
        "diagnostics": result.get("diagnostics", {}), "source": str(args.source),
        "source_sha256": source_hash, "prompt": args.prompt, "seed": args.seed, "admitted": False,
    }
    if result.get("status") == "ok":
        motion = result["skill"]
        motion.source.type = "text_motion_generated"
        motion.source.adapter = "MotionHiFlow recover_from_ric + GMRRetargetAdapter"
        motion.source.metadata.update({
            "model_name": "MotionHiFlow", "model_type": "hierarchical flow matching text-to-motion generator",
            "official_repository": "https://github.com/ai-lh/MotionHiFlow",
            "official_commit": "e0a1605e91438da39da61b7e2bb64c4612824aa6",
            "checkpoint_repository": "https://huggingface.co/heng-li/MotionHiFlow",
            "checkpoint_revision": "953d392d25eab8f64c1d8b11966ef092ae64751d",
            "flow_checkpoint_sha256": "05af680153a26c0da511915956b554a41f6d3f1b9a8c865570045677d18a5da9",
            "vae_checkpoint_sha256": "2c0ce87bccc03e905f57209cdf44fa0be1a8dbd32fa34e56aac1164423ef5bba",
            "clip_checkpoint_sha256": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
            "prompt": args.prompt, "seed": args.seed,
            "native_representation": "HumanML3D 263D / 22 human joints, 20 fps",
            "test_time_gradient_updates": 0,
        })
        motion.semantic_metadata["description"] = (
            "MotionHiFlow-generated human motion retargeted to G1; pending semantic and physical review."
        )
        path = save_skill(motion, str(args.output_root))
        status.update({"candidate_asset_path": str(path), "candidate_asset_id": motion.asset_id,
                       "frames": motion.num_frames, "fps": motion.fps, "dof": motion.dof})
    args.status.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(status, ensure_ascii=False, indent=2,
                         default=lambda value: value.tolist() if hasattr(value, "tolist") else str(value))
    args.status.write_text(encoded + "\n")
    print(encoded)
    if result.get("status") != "ok":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
