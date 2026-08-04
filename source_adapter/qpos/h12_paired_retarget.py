"""H1_2 qpos admission through the dataset's paired open-source G1 retarget.

The LAFAN1 Retargeting Dataset publishes the same source performance retargeted
to H1_2 and G1.  Reusing that paired G1 result is both more reproducible and
safer than inventing another robot-to-robot IK implementation here.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from source_adapter.qpos.lafan1_csv_clip import (
    load_lafan1_g1_csv,
    make_lafan1_skill_from_rows,
)
from source_adapter.skill import Skill, SkillRole


H12_QPOS_WIDTH = 34


def identify_h12_qpos(path: str | Path) -> dict:
    source = Path(path)
    rows = np.loadtxt(source, delimiter=",", dtype=np.float32)
    if rows.ndim == 1:
        rows = rows.reshape(1, -1)
    valid = bool(
        rows.ndim == 2
        and rows.shape[0] >= 2
        and rows.shape[1] == H12_QPOS_WIDTH
        and np.all(np.isfinite(rows))
        and np.all(np.linalg.norm(rows[:, 3:7], axis=1) > 1e-5)
    )
    return {
        "representation": "robot_qpos",
        "embodiment": "unitree_h1_2_27dof" if valid else "unknown",
        "confidence": 1.0 if valid else 0.0,
        "shape": list(rows.shape),
        "valid": valid,
    }


class H12PairedRetargetAdapter:
    """Retarget registered H1_2 clips via their exact paired G1 dataset clip."""

    def __init__(self, dataset_root: str | Path) -> None:
        self.dataset_root = Path(dataset_root)

    def convert(
        self,
        source_path: str | Path,
        *,
        name: Optional[str] = None,
        role: Optional[SkillRole] = None,
    ) -> Skill:
        source = Path(source_path)
        identification = identify_h12_qpos(source)
        if not identification["valid"]:
            raise ValueError(
                f"{source}: expected finite H1_2 qpos shape (N, {H12_QPOS_WIDTH})"
            )
        paired = self.dataset_root / "g1" / source.name
        if not paired.is_file():
            raise FileNotFoundError(
                f"registered paired G1 retarget is missing for {source.name}: {paired}"
            )
        rows = load_lafan1_g1_csv(paired)
        motion = make_lafan1_skill_from_rows(
            name=name or source.stem,
            raw_rows=rows,
            original_asset=str(source),
            description=f"Open-source paired H1_2 to G1 retarget for {source.stem}",
            role=role,
            segment_source="complete_paired_h1_2_clip",
        )
        motion.source.adapter = "H12PairedRetargetAdapter+Lafan1CsvClipAdapter"
        motion.source.original_asset = str(source)
        motion.source.metadata.update(
            {
                "source_embodiment": "unitree_h1_2_27dof",
                "source_representation": "robot_qpos_34",
                "source_identification": identification,
                "paired_g1_asset": str(paired),
                "retarget_backend": "lvhaidong_lafan1_paired_open_source_retarget",
                "retarget_scope": "registered_dataset_clips_only",
            }
        )
        return motion
