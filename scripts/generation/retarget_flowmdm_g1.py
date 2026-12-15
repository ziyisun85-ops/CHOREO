"""Convert one FlowMDM HumanML3D result to a candidate G1 SkillMotion."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from source_adapter.diffusion.gmr_retarget import GMRRetargetAdapter
from source_adapter.skill import save_skill


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--skill-name", required=True)
    parser.add_argument("--status", type=Path, required=True)
    args = parser.parse_args()
    source_hash = sha256(args.source.read_bytes()).hexdigest()
    report = json.loads(args.source.with_suffix(".json").read_text())
    retargeter = GMRRetargetAdapter(repo_root=Path.cwd(), align_heading_to_stand=True)
    result = retargeter.retarget(source_motion=args.source,
                                 source_format="mdm_results_npy", target_robot="g1_23dof",
                                 output_fps=30, skill_name=args.skill_name)
    status = {"trial_key": sha256(f"FlowMDM|{source_hash}|{args.skill_name}".encode()).hexdigest()[:16],
              "source": str(args.source), "source_sha256": source_hash,
              "status": result.get("status"), "reason": result.get("reason"),
              "diagnostics": result.get("diagnostics", {}), "admitted": False}
    if result.get("status") == "ok":
        motion = result["skill"]
        motion.source.type = "text_motion_generated"
        motion.source.adapter = "FlowMDM HML263 decode + GMRRetargetAdapter"
        motion.source.metadata.update({
            "model_name": "FlowMDM", "model_type": "text-to-motion diffusion generator",
            "official_repository": "https://github.com/BarqueroGerman/FlowMDM",
            "official_commit": "e81c67fa02c5284b4b32a757c575c9b9fcaaa82a",
            "inference_port_commit": "8ace07573153067079358e6da34e4377bc951001",
            "checkpoint_sha256": report["checkpoint_sha256"],
            "prompts": report["prompts"], "segment_frames": report["segment_frames"],
            "seed": report["seed"], "native_representation": "HumanML3D 263D / 22 joints",
            "test_time_gradient_updates": 0})
        motion.semantic_metadata["description"] = "FlowMDM-generated motion retargeted to G1; pending review."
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
