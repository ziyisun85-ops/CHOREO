"""Validate LAFAN1 G1 CSV to CHOREO SkillMotion conversion."""
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from middle_architecture.skill_motion import load_skillmotion, save_skillmotion
from middle_architecture.source_adapters.lafan1_csv_clip import (
    LAFAN1_G1_TO_GMT_23_INDICES,
    Lafan1CsvClipAdapter,
    load_lafan1_g1_csv,
)
from task_plan.skill_registry import SkillSpec


REPO_ROOT = Path(__file__).resolve().parents[2]
SAMPLE = (
    REPO_ROOT
    / "external"
    / "motion_sources"
    / "datasets"
    / "lafan1_retargeting_lvhaidong"
    / "g1"
    / "walk1_subject1.csv"
)


assert SAMPLE.exists(), f"missing LAFAN1 sample CSV: {SAMPLE}"
raw = load_lafan1_g1_csv(SAMPLE)
assert raw.shape[1] == 36, raw.shape
assert len(LAFAN1_G1_TO_GMT_23_INDICES) == 23

adapter = Lafan1CsvClipAdapter(motions_root=str(REPO_ROOT))
spec = SkillSpec(
    name="lafan1_g1_walk1_subject1",
    library_entry="lafan1_g1_walk1_subject1",
    motion_file=str(SAMPLE.relative_to(REPO_ROOT)),
    description="LAFAN1 G1 CSV sample for adapter validation.",
)
motion = adapter.convert(spec)

assert motion.name == "lafan1_g1_walk1_subject1"
assert motion.source.type == "qpos_clip"
assert motion.source.adapter == "Lafan1CsvClipAdapter"
assert motion.source.metadata["source_dataset"] == "lvhaidong/LAFAN1_Retargeting_Dataset"
assert motion.source.metadata["csv_shape"] == [raw.shape[0], raw.shape[1]]
assert motion.fps == 30.0
assert motion.dof == 23
assert motion.qpos.shape == (raw.shape[0], 30)
assert motion.qvel.shape == (raw.shape[0], 29)
assert motion.local_body_pos is None
assert np.allclose(motion.qpos[:, 0:7], raw[:, 0:7])
assert np.allclose(motion.dof_pos, raw[:, 7:][:, LAFAN1_G1_TO_GMT_23_INDICES])

required_features = {
    "qvel",
    "root_linear_velocity_world",
    "root_linear_velocity_heading",
    "root_angular_velocity",
    "heading",
    "left_foot_contact",
    "right_foot_contact",
    "foot_contact_confidence",
    "entry_window",
    "exit_window",
}
missing = required_features - set(motion.features)
assert not missing, missing

with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    saved = save_skillmotion(motion, str(root))
    loaded = load_skillmotion(str(root), "lafan1_g1_walk1_subject1")
    assert loaded.qpos.shape == motion.qpos.shape
    assert loaded.qvel.shape == motion.qvel.shape
    assert np.allclose(loaded.qpos, motion.qpos)
    assert np.allclose(loaded.qvel, motion.qvel)
    shutil.rmtree(saved)

print("LAFAN1 CSV adapter validation passed.")
