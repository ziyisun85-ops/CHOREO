"""Validate qpos clip to Skill conversion fidelity."""
import filecmp
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from execution_runtime.gmt_motion_adapter import GmtMotionAdapter
from source_adapter.skill import load_skill
from source_adapter.qpos.qpos_clip import load_qpos_source_specs, qvel_from_gmt_motion
from task_plan.skill_registry import SkillRegistry


REPO_ROOT = Path(__file__).resolve().parents[2]
SKILLS = REPO_ROOT / "configs" / "sources" / "qpos_clip_import.yaml"
LIBRARY = REPO_ROOT / "assets/actions/skills"


def assert_dir_equal(left: Path, right: Path) -> None:
    comparison = filecmp.dircmp(str(left), str(right))
    if comparison.left_only or comparison.right_only or comparison.diff_files:
        raise AssertionError(
            f"idempotence mismatch: left_only={comparison.left_only} "
            f"right_only={comparison.right_only} diff_files={comparison.diff_files}"
        )
    for name in comparison.common_dirs:
        assert_dir_equal(left / name, right / name)


source_specs = load_qpos_source_specs(str(SKILLS))
registry = SkillRegistry.from_yaml(REPO_ROOT / "configs" / "skills.yaml")
adapter = GmtMotionAdapter(".")

assert LIBRARY.exists(), "assets/actions/skills missing; run conversion script first"
assert source_specs, "qpos clip import config is empty"

for skill_name in sorted(source_specs):
    spec = source_specs[skill_name]
    source_motion = adapter.load(spec.motion_file)
    asset_id = registry.get(skill_name).asset_id
    assert asset_id, skill_name
    converted = load_skill(str(LIBRARY), asset_id)

    assert converted.source.type == "qpos_clip"
    assert converted.source.original_asset == spec.motion_file
    expected_frames = int(
        round((source_motion.num_frames - 1) * 30.0 / source_motion.fps)
    ) + 1
    assert converted.fps == 30.0
    assert converted.qpos.shape == (expected_frames, 7 + source_motion.dof_pos.shape[1])
    assert converted.qvel.shape == (expected_frames, 6 + source_motion.dof_pos.shape[1])
    first_quat = source_motion.root_rot[0] / np.linalg.norm(source_motion.root_rot[0])
    last_quat = source_motion.root_rot[-1] / np.linalg.norm(source_motion.root_rot[-1])
    assert np.allclose(converted.qpos[0], np.concatenate([
        source_motion.root_pos[0], first_quat, source_motion.dof_pos[0]
    ]), atol=1e-6), skill_name
    assert np.allclose(converted.qpos[-1], np.concatenate([
        source_motion.root_pos[-1], last_quat, source_motion.dof_pos[-1]
    ]), atol=1e-5), skill_name
    assert np.all(np.isfinite(converted.qvel)), skill_name
    if abs(float(source_motion.fps) - 30.0) <= 1e-6:
        expected_qvel = qvel_from_gmt_motion(source_motion)
        assert np.array_equal(converted.root_pos, source_motion.root_pos), skill_name
        assert np.array_equal(converted.root_rot, source_motion.root_rot), skill_name
        assert np.array_equal(converted.dof_pos, source_motion.dof_pos), skill_name
        max_abs = float(np.max(np.abs(converted.qvel - expected_qvel)))
        assert max_abs <= 1e-6, (skill_name, max_abs)
    else:
        assert converted.source.metadata["temporal_normalization"]["target_fps"] == 30.0
    print(f"{skill_name}: canonical 30 Hz, endpoint-preserving conversion")

with tempfile.TemporaryDirectory() as tmp:
    tmp_root = Path(tmp)
    out_a = tmp_root / "a"
    out_b = tmp_root / "b"
    cmd = [
        sys.executable,
        str(REPO_ROOT / "scripts" / "convert_qpos_clips_to_skill.py"),
        "--skills",
        str(SKILLS),
        "--output",
        str(out_a),
    ]
    subprocess.check_call(cmd, cwd=str(REPO_ROOT))
    cmd[cmd.index(str(out_a))] = str(out_b)
    subprocess.check_call(cmd, cwd=str(REPO_ROOT))
    assert_dir_equal(out_a, out_b)
    print("idempotent conversion OK")

print("QposClipAdapter validation passed.")
