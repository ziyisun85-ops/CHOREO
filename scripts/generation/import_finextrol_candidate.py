"""Retarget a genuine FineXtrol 22-joint sample to a G1 candidate SkillMotion."""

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
    parser.add_argument("--detailed-prompt", required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    source_hash = digest(args.source)
    trial_key = sha256(f"FineXtrol|{source_hash}|{args.skill_name}".encode()).hexdigest()[:16]
    retargeter = GMRRetargetAdapter(repo_root=Path.cwd(), align_heading_to_stand=True)
    result = retargeter.retarget(
        source_motion=args.source,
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
        "prompt": args.prompt,
        "detailed_prompt": args.detailed_prompt,
        "seed": args.seed,
        "admitted": False,
    }
    if result.get("status") == "ok":
        motion = result["skill"]
        motion.source.type = "text_motion_generated"
        motion.source.adapter = "FineXtrol HumanML3D XYZ + GMRRetargetAdapter"
        motion.source.metadata.update({
            "model_name": "FineXtrol",
            "model_type": "fine-grained text-conditioned diffusion motion generator",
            "official_repository": "https://github.com/Keming-Shen/FineXtrol",
            "official_commit": "43ac4e80d2117b2b6b9683552ef86297ebd2ff42",
            "checkpoint_sha256": "4dc6c4e73b50cd50e0a9fe70a7f7b1ad23f4f411de2cd854e26e5f12df327a8a",
            "detailed_t5_checkpoint_sha256": "3252d18668b7b04c07c75a611c8245fa4fbed862630e72fbbd957b61b08264ea",
            "prompt": args.prompt,
            "detailed_prompt": args.detailed_prompt,
            "seed": args.seed,
            "native_representation": "HumanML3D 263D / 22 human joints, 20 fps",
            "test_time_gradient_updates": 0,
        })
        motion.semantic_metadata["description"] = (
            "FineXtrol-generated human motion retargeted to G1; pending semantic and physical review."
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
