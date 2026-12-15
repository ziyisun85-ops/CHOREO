"""Create a traceable, physically conditioned copy of an RL Skill candidate."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.feature_extraction import populate_skill_features  # noqa: E402
from source_adapter.physical_refinement import refine_gmr_reference  # noqa: E402
from source_adapter.qpos.robot_motion_normalizer import (  # noqa: E402
    _load_g1_joint_limits,
    _qvel_from_qpos,
)
from source_adapter.skill import load_skill, save_skill  # noqa: E402
from source_adapter.diffusion.humanml3d_retarget import G1_DOF_INDICES  # noqa: E402


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def refine_candidate(candidate: Path, output_root: Path) -> dict[str, object]:
    motion = load_skill(str(candidate.parent), candidate.name)
    original_qpos_sha256 = _sha256(candidate / "qpos.npy")
    joint_order = list(G1_DOF_INDICES)
    joint_limits = _load_g1_joint_limits("assets/robots/g1/g1.xml")
    semantic_text = " ".join(
        [motion.action_id or motion.name, str(motion.semantic_metadata.get("description") or "")]
    )
    refined_qpos, report = refine_gmr_reference(
        motion.qpos,
        fps=float(motion.fps),
        joint_limits=joint_limits,
        joint_order=joint_order,
        semantic_text=semantic_text,
    )
    motion.qpos = refined_qpos
    motion.qvel = _qvel_from_qpos(refined_qpos, float(motion.fps), None)
    motion.local_body_pos = None
    motion.features = {}
    motion = populate_skill_features(motion)
    motion.source.metadata = dict(motion.source.metadata)
    motion.source.metadata["physical_refinement"] = report
    motion.source.metadata["unrefined_candidate"] = str(candidate.resolve())
    motion.tracker_audit = {
        "gmt_g1": {
            "status": "not_run",
            "source": "physical_refinement_pending_validation_gate",
        }
    }
    motion.quality = {}
    motion.asset_id = None

    output_root.mkdir(parents=True, exist_ok=True)
    entry = save_skill(motion, str(output_root))
    result = {
        "status": "refined",
        "source_candidate": str(candidate.resolve()),
        "source_asset_id": candidate.name,
        "source_qpos_sha256": original_qpos_sha256,
        "refined_candidate": str(entry.resolve()),
        "refined_asset_id": entry.name,
        "refined_qpos_sha256": _sha256(entry / "qpos.npy"),
        "physical_refinement": report,
    }
    manifest = output_root / "refinement_manifest.json"
    manifest.write_text(json.dumps(result, indent=2), encoding="utf-8")
    result["manifest"] = str(manifest.resolve())
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    result = refine_candidate(args.candidate.resolve(), args.output_root.resolve())
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
