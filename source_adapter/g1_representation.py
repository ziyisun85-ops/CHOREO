"""Non-destructive G1-29 representations of immutable legacy Skill assets."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import os

import numpy as np

from execution_runtime.g1_joints import JOINT_ORDERS, convert_g1_joints


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert_skill_joints(skill, joint_order: str):
    if skill.dof_order == joint_order:
        return skill
    result = deepcopy(skill)
    result.qpos = np.concatenate([skill.qpos[:, :7], convert_g1_joints(skill.qpos[:, 7:], skill.dof_order, joint_order)], axis=1)
    result.qvel = np.concatenate([skill.qvel[:, :6], convert_g1_joints(skill.qvel[:, 6:], skill.dof_order, joint_order)], axis=1)
    result.dof_order = joint_order
    result.dof = len(JOINT_ORDERS[joint_order])
    if "qvel" in result.features:
        result.features["qvel"] = result.qvel.copy()
    result.source.metadata["joint_representation"] = {
        "source_joint_order": skill.dof_order,
        "joint_order": joint_order,
        "wrist_policy": "zero_position_zero_velocity" if skill.dof == 23 else "projected_out",
        "wrist_motion_recovered": False,
        "physical_validation": "not_run_for_this_representation",
    }
    return result


def write_g1_29_representation(entry_dir: Path) -> dict:
    """Add arrays beside legacy data; publish manifest last for resumable reads."""
    from source_adapter.skill import load_skill
    entry_dir = Path(entry_dir)
    source_paths = [entry_dir / name for name in ("metadata.yaml", "qpos.npy", "qvel.npy", "features.npz")]
    source_hashes = {p.name: sha256(p) for p in source_paths}
    target = entry_dir / "representations" / "g1_29"
    manifest_path = target / "representation.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["source_sha256"] != source_hashes:
            raise ValueError(f"source changed for existing representation: {entry_dir}")
        for name, expected in manifest["sha256"].items():
            if sha256(target / name) != expected:
                raise ValueError(f"representation hash mismatch: {target / name}")
        return manifest
    source = load_skill(str(entry_dir.parent), entry_dir.name, normalize_fps=False)
    converted = convert_skill_joints(source, "g1_29")
    target.mkdir(parents=True, exist_ok=True)
    manifest = {
        "version": 1, "source_asset_id": entry_dir.name,
        "source_joint_order": source.dof_order, "joint_order": "g1_29",
        "joint_names": JOINT_ORDERS["g1_29"],
        "qpos_shape": list(converted.qpos.shape), "qvel_shape": list(converted.qvel.shape),
        "root_quat_order": "xyzw", "fps": float(source.fps),
        "wrist_policy": "zero_position_zero_velocity" if source.dof == 23 else "preserved",
        "wrist_motion_recovered": False,
        "physical_validation": "not_run_for_this_representation",
        "source_sha256": source_hashes,
    }
    for name, array in (("qpos.npy", converted.qpos), ("qvel.npy", converted.qvel)):
        with tempfile.NamedTemporaryFile(dir=target, delete=False) as stream:
            np.save(stream, array, allow_pickle=False)
            temporary = stream.name
        os.replace(temporary, target / name)
    manifest["sha256"] = {name: sha256(target / name) for name in ("qpos.npy", "qvel.npy")}
    manifest["representation_id"] = hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest()
    # A conversion or admission job may have updated metadata while arrays were read.
    if {p.name: sha256(p) for p in source_paths} != source_hashes:
        raise ValueError(f"source changed during representation conversion: {entry_dir}")
    with tempfile.NamedTemporaryFile(mode="w", dir=target, delete=False) as stream:
        json.dump(manifest, stream, indent=2)
        temporary = stream.name
    os.replace(temporary, manifest_path)
    return manifest


def load_joint_representation(skill, entry_dir: Path, joint_order: str):
    converted = convert_skill_joints(skill, joint_order)
    target = entry_dir / "representations" / joint_order
    manifest_path = target / "representation.json"
    if not manifest_path.exists():
        return converted
    manifest = json.loads(manifest_path.read_text())
    if manifest["joint_order"] != joint_order or manifest["source_asset_id"] != entry_dir.name:
        raise ValueError(f"representation identity mismatch: {manifest_path}")
    for name, expected in manifest["source_sha256"].items():
        if sha256(entry_dir / name) != expected:
            raise ValueError(f"representation source hash mismatch: {entry_dir / name}")
    for name, expected in manifest["sha256"].items():
        if sha256(target / name) != expected:
            raise ValueError(f"representation hash mismatch: {target / name}")
    for name in ("qpos", "qvel"):
        array = np.load(target / (name + ".npy"), allow_pickle=False)
        if not np.array_equal(array, getattr(converted, name)):
            raise ValueError(f"representation is not a lossless joint completion: {target}")
        setattr(converted, name, array)
    converted.source.metadata["joint_representation"] = manifest
    return converted
