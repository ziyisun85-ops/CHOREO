"""Freeze CHOREO's already planned references and tracker decisions for execution.

This adapter consumes canonical exports produced AFTER resolution/transitions.
It never stitches raw actions or substitutes reference state for sensor state.
"""
from __future__ import annotations
import json
import shutil
from pathlib import Path
import numpy as np
import yaml
from scipy.spatial.transform import Rotation, Slerp
from deploy.config import resolve_path, sha256
from deploy.contracts import PROTOCOL, CONTROL_HZ, CONTROL_DT, PROJECT_TRACKER_IDS
from deploy.io import write_json
from deploy.reference import PreparedReference
from deploy.joints import expand_gmt
from deploy.types import vector


def canonical_file(path, wrists, end_behavior):
    with np.load(path, allow_pickle=False) as data:
        fps = float(data["fps"])
        root, quat, joints = (
            np.asarray(data[k], np.float32) for k in ("root_pos", "root_rot", "dof_pos")
        )
    n = len(root)
    if (
        not np.isfinite(fps)
        or fps <= 0
        or n < 2
        or root.shape != (n, 3)
        or quat.shape != (n, 4)
        or joints.shape != (n, 23)
    ):
        raise ValueError("invalid canonical xyzw/GMT23 reference")
    if any(not np.isfinite(a).all() for a in (root, quat, joints)):
        raise ValueError("non-finite canonical reference")
    if np.any(abs(np.linalg.norm(quat, axis=1) - 1) > 0.05):
        raise ValueError("invalid canonical quaternion")
    times = np.arange(n) / fps
    # Finite 50 Hz reference never samples beyond original endpoint.
    target = np.arange(int(np.floor(times[-1] * CONTROL_HZ + 1e-7)) + 1) / CONTROL_HZ
    root = np.stack([np.interp(target, times, col) for col in root.T], axis=1)
    joints = np.stack([np.interp(target, times, col) for col in joints.T], axis=1)
    quat = Slerp(times, Rotation.from_quat(quat))(target).as_quat()[:, [3, 0, 1, 2]]
    return PreparedReference(root, quat, expand_gmt(joints, wrists), end_behavior)


def prepare(recipe_path, output_dir):
    recipe_path = Path(recipe_path).resolve()
    recipe = yaml.safe_load(recipe_path.read_text())
    if recipe.get("protocol") != PROTOCOL or recipe.get("schema_version") != 1:
        raise ValueError("recipe must explicitly select schema 1 / real_robot_deploy_v1")
    if recipe.get("reference_stage") != "after_transition_planning":
        raise ValueError("raw action concatenation is not an executable CHOREO transition plan")
    if not recipe.get("plan_provenance") or not recipe.get("segments"):
        raise ValueError("plan provenance and ordered segments required")
    provenance = recipe["plan_provenance"]
    if (
        not isinstance(provenance, dict)
        or not provenance.get("task_plan")
        or not provenance.get("task_plan_sha256")
    ):
        raise ValueError("plan_provenance requires an actual saved plan and SHA256")
    plan_path = resolve_path(provenance["task_plan"], recipe_path.parent).resolve()
    if sha256(plan_path) != provenance["task_plan_sha256"]:
        raise ValueError("saved task plan hash mismatch")
    wrists = vector(recipe["wrist_defaults_29"], 29, "wrist_defaults_29")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(plan_path, output / "task_plan.json")
    segments = []
    for index, row in enumerate(recipe["segments"]):
        for key in (
            "segment_id",
            "asset_id",
            "action_id",
            "tracker_id",
            "format",
            "reference",
            "sha256",
        ):
            if not row.get(key):
                raise ValueError(f"segment {index}: missing {key}")
        path = resolve_path(row["reference"], recipe_path.parent).resolve()
        if sha256(path) != row["sha256"]:
            raise ValueError(f"segment {index}: source reference hash mismatch")
        if row["format"] == "canonical_xyzw_gmt23":
            ref = canonical_file(path, wrists, row.get("end_behavior", "hold"))
        elif row["format"] == "prepared_g1_29":
            ref = PreparedReference.load(path)
        else:
            raise ValueError("unknown reference format; quaternion/joint order must be explicit")
        name = f"{index:04d}.npz"
        ref.save(output / name)
        segments.append(
            {k: row[k] for k in ("segment_id", "asset_id", "action_id", "tracker_id")}
            | {
                "reference": name,
                "sha256": sha256(output / name),
                "source_reference": str(path),
                "source_sha256": row["sha256"],
            }
        )
    manifest = {
        "schema_version": 1,
        "protocol": PROTOCOL,
        "benchmark_result": False,
        "reference_stage": recipe["reference_stage"],
        "plan_provenance": {"file": "task_plan.json", "sha256": sha256(output / "task_plan.json")},
        "recipe_sha256": sha256(recipe_path),
        "segments": segments,
        "routes": recipe.get("routes", []),
    }
    target = output / "bundle.json"
    write_json(target, manifest)
    load_bundle(target)  # structural acceptance only, never hardware qualification
    return target


def load_bundle(path):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    if (
        manifest.get("schema_version") != 1
        or manifest.get("protocol") != PROTOCOL
        or manifest.get("reference_stage") != "after_transition_planning"
        or not manifest.get("plan_provenance")
    ):
        raise ValueError("unsupported or untraceable deployment bundle")
    plan = manifest["plan_provenance"]
    plan_path = (path.parent / plan["file"]).resolve()
    if not plan_path.is_relative_to(path.parent) or sha256(plan_path) != plan["sha256"]:
        raise ValueError("task plan provenance hash mismatch")
    rows = manifest["segments"]
    if not rows or len({r["segment_id"] for r in rows}) != len(rows):
        raise ValueError("nonempty, uniquely identified segments required")
    segments = []
    for row in rows:
        if (
            row["tracker_id"] not in PROJECT_TRACKER_IDS
            or not row["asset_id"]
            or not row["action_id"]
        ):
            raise ValueError("invalid tracker/asset/action identity")
        reference_path = (path.parent / row["reference"]).resolve()
        if not reference_path.is_relative_to(path.parent):
            raise ValueError("bundle reference escapes its directory")
        if sha256(reference_path) != row["sha256"]:
            raise ValueError("bundle reference hash mismatch")
        ref = PreparedReference.load(reference_path)
        if ref.end_behavior != "hold":
            raise ValueError("hardware bundles require finite hold references")
        segments.append((row, ref))
    from deploy.controller import route_key

    routes = {route_key(**r) for r in manifest.get("routes", [])}
    actual = set()
    for (a, _), (b, _) in zip(segments, segments[1:]):
        if a["tracker_id"] != b["tracker_id"]:
            actual.add(route_key(a["tracker_id"], b["tracker_id"], a["asset_id"], b["asset_id"]))
    if routes != actual:
        raise ValueError("bundle routes must exactly describe its directed tracker switches")
    return manifest, segments


def validate_timeline(segments, config):
    from deploy.safety import CommandGuard

    guard = CommandGuard(config["safety"], config["hardware"])
    tolerance = config["live"]["entry_tolerance_rad"]
    previous = None
    for row, ref in segments:
        if guard.envelope:
            if np.any(ref.joint_pos < guard.envelope["joint_lower_rad"]) or np.any(
                ref.joint_pos > guard.envelope["joint_upper_rad"]
            ):
                raise ValueError(f"reference exceeds hardware joint bounds: {row['segment_id']}")
        if (
            max(
                np.max(abs(ref.joint_vel)), np.max(abs(np.diff(ref.joint_pos, axis=0))) * CONTROL_HZ
            )
            > config["safety"]["max_joint_speed_rad_s"]
        ):
            raise ValueError("reference velocity exceeds calibrated joint speed limit")
        if previous is not None:
            if np.max(abs(previous.joint_pos[-1] - ref.joint_pos[0])) > tolerance:
                raise ValueError("unplanned joint seam: include CHOREO transition references")
            if np.linalg.norm(previous.root_pos[-1] - ref.root_pos[0]) > 0.05:
                raise ValueError("reference root translation seam exceeds 5 cm")
            a = Rotation.from_quat(previous.root_quat_wxyz[-1, [1, 2, 3, 0]])
            b = Rotation.from_quat(ref.root_quat_wxyz[0, [1, 2, 3, 0]])
            if (a.inv() * b).magnitude() > 0.15:
                raise ValueError("reference root orientation seam exceeds 0.15 rad")
        previous = ref
    # Execution must arrive at a planned stable terminal pose before damping.
    last = segments[-1][1]
    if len(last.joint_pos) < CONTROL_HZ:
        raise ValueError("terminal reference needs >=1 second of stable standing")
    terminal_rotations = Rotation.from_quat(last.root_quat_wxyz[-CONTROL_HZ:, [1, 2, 3, 0]])
    angular_speed = (
        terminal_rotations[:-1].inv() * terminal_rotations[1:]
    ).magnitude() * CONTROL_HZ
    if (
        np.max(angular_speed) > 0.05
        or np.max(abs(last.joint_vel[-CONTROL_HZ:])) > 0.05
        or np.max(abs(np.gradient(last.root_pos[-CONTROL_HZ:], CONTROL_DT, axis=0))) > 0.02
    ):
        raise ValueError("terminal reference is moving; append a planned stand segment")


def align_heading(segments, measured_quat):
    """One global yaw alignment; preserve relative headings across all segments."""

    def yaw(q):
        w, x, y, z = q
        return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    delta = yaw(measured_quat) - yaw(segments[0][1].root_quat_wxyz[0])
    rotation = Rotation.from_euler("z", delta)
    origin = segments[0][1].root_pos[0].copy()
    for _, ref in segments:
        ref.root_pos = (rotation.apply(ref.root_pos - origin) + origin).astype(np.float32)
        ref.root_quat_wxyz = (
            (rotation * Rotation.from_quat(ref.root_quat_wxyz[:, [1, 2, 3, 0]]))
            .as_quat()[:, [3, 0, 1, 2]]
            .astype(np.float32)
        )
        ref._gmt_sampler = None
    return float(delta)
