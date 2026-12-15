"""Re-import every canonical qpos trajectory already present in a Skill library."""
from __future__ import annotations

from copy import deepcopy

import numpy as np

from source_adapter.feature_extraction import populate_skill_features
from source_adapter.qpos.qpos_clip import qvel_from_gmt_motion
from source_adapter.skill import Skill, SkillSource


class LibraryQposReimportAdapter:
    """Treat an existing Skill trajectory as a fresh canonical qpos source.

    This path is intentionally independent of the original AMASS/LAFAN/MDM/RL
    files, many of which are not distributed with the action library. It
    revalidates the canonical trajectory and recomputes qvel/features rather
    than copying the existing serialized Skill directory.
    """

    def convert(self, source: Skill, *, source_asset_id: str) -> Skill:
        qpos = np.asarray(source.qpos, dtype=np.float32).copy()
        if qpos.ndim != 2 or qpos.shape[1] != 7 + source.dof or qpos.shape[0] < 2:
            raise ValueError(
                f"library qpos source {source_asset_id} must have shape (N, {7 + source.dof}), got {qpos.shape}"
            )
        if not np.all(np.isfinite(qpos)):
            raise ValueError(f"library qpos source {source_asset_id} contains NaN or inf")
        quat_norm = np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True)
        if float(np.min(quat_norm)) < 1e-6:
            raise ValueError(f"library qpos source {source_asset_id} has a zero root quaternion")
        qpos[:, 3:7] /= quat_norm

        canonical_motion = source.to_gmt_motion()
        canonical_motion.root_pos = qpos[:, :3]
        canonical_motion.root_rot = qpos[:, 3:7]
        canonical_motion.dof_pos = qpos[:, 7:]
        qvel = qvel_from_gmt_motion(canonical_motion)

        original_source = {
            "type": source.source.type,
            "adapter": source.source.adapter,
            "original_asset": source.source.original_asset,
        }
        semantics = deepcopy(source.semantic_metadata)
        semantics["library_reimport"] = {
            "source_asset_id": source_asset_id,
            "source_action_id": source.action_id,
            "qvel_recomputed": True,
            "features_recomputed": True,
        }
        converted = Skill(
            name=f"library_reimport_{source_asset_id}",
            fps=float(source.fps),
            dof=source.dof,
            dof_order=source.dof_order,
            qpos=qpos,
            qvel=qvel,
            source=SkillSource(
                type="qpos_clip",
                original_asset=f"skill://{source_asset_id}",
                adapter=type(self).__name__,
                metadata={
                    "conversion_path": "skill_library_qpos_reimport",
                    "source_asset_id": source_asset_id,
                    "source_action_id": source.action_id,
                    "original_source": original_source,
                },
            ),
            role=deepcopy(source.role),
            boundaries=deepcopy(source.boundaries),
            local_body_pos=(
                np.asarray(source.local_body_pos, dtype=np.float32).copy()
                if source.local_body_pos is not None
                else None
            ),
            features={},
            semantic_metadata=semantics,
            tracking=deepcopy(source.tracking),
            recovery=deepcopy(source.recovery),
            tracker_audit={
                "gmt_g1": {
                    "status": "not_run",
                    "source": "library_qpos_reimport",
                }
            },
            action_id=f"library_reimport_{source_asset_id}",
        )
        return populate_skill_features(converted)
