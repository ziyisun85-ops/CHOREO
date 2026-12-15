"""Package the frozen 130 sequence traces and run numbered, explicit live trials."""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import traceback
import uuid
from types import SimpleNamespace

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from deploy.bundle import prepare
from deploy.config import ROOT, load_config, sha256
from deploy.contracts import PROTOCOL
from deploy.io import write_json
from deploy.runner import run

BANK = ROOT / "sequences"


def verify_package():
    expected = json.loads((ROOT / "package_sha256.json").read_text())
    bad = [name for name, digest in expected.items()
           if not (ROOT / name).is_file() or sha256(ROOT / name) != digest]
    if bad:
        raise ValueError(f"package files missing or changed: {bad[:10]}")
    return {"status": "passed", "files": len(expected)}


def terminal_tail_moving(path: Path):
    with np.load(path, allow_pickle=False) as data:
        fps = float(data["fps"])
        count = int(round(fps))
        if len(data["dof_pos"]) < count:
            return True
        joints = data["dof_pos"][-count:]
        root = data["root_pos"][-count:]
        quat = data["root_rot"][-count:]
    angular = (Rotation.from_quat(quat[:-1]).inv() * Rotation.from_quat(quat[1:])).magnitude()
    return (np.max(np.abs(np.diff(joints, axis=0))) * fps > 0.05
            or np.max(np.abs(np.diff(root, axis=0))) * fps > 0.02
            or np.max(angular) * fps > 0.05)


def append_stand_exits(bank: Path, stand_asset: Path):
    """Derive an exit from the recorded last frame and a named G1 stand pose."""
    from execution_runtime.reference_ops import (
        quintic_interpolate_reference_frames, reanchor_kinematic_frame,
    )
    from execution_runtime.robot_state import KinematicFrame

    bank, stand_asset = bank.resolve(), stand_asset.resolve()
    metadata = yaml.safe_load((stand_asset / "metadata.yaml").read_text())
    if metadata["identity"]["action_id"] != "stand_idle" or metadata["trajectory"]["dof_order"] != "gmt_g1_23":
        raise ValueError("expected the named, GMT-23 stand_idle G1 SkillMotion asset")
    pose = np.load(stand_asset / "qpos.npy", allow_pickle=False)[-1]
    if pose.shape != (30,) or abs(np.linalg.norm(pose[3:7]) - 1) > 0.05:
        raise ValueError("stand asset terminal pose is invalid")
    stand = KinematicFrame(pose[:3], pose[3:7] / np.linalg.norm(pose[3:7]), pose[7:])
    catalog_path = bank / "catalog.json"
    catalog = json.loads(catalog_path.read_text())
    if len(catalog["entries"]) != 130:
        raise ValueError("expected the exact frozen 130-sequence bank")
    for entry in catalog["entries"]:
        task = bank / entry["task_id"]
        source_recipe = yaml.safe_load((task / "recipe.yaml").read_text())
        if (task / "deploy_recipe.yaml").exists():
            raise FileExistsError(task / "deploy_recipe.yaml")
        last = source_recipe["segments"][-1]
        with np.load(task / last["reference"], allow_pickle=False) as data:
            fps = float(data["fps"])
            pos, quat, joints = (np.asarray(data[k], np.float32) for k in ("root_pos", "root_rot", "dof_pos"))
        if fps <= 0 or len(pos) < 2 or joints.shape != (len(pos), 23):
            raise ValueError(f"bad recorded endpoint: {entry['task_id']}")
        source = KinematicFrame(pos[-1], quat[-1], joints[-1])
        target = reanchor_kinematic_frame(stand, source)
        start_lin_vel = (pos[-1] - pos[-2]) * fps
        start_dof_vel = (joints[-1] - joints[-2]) * fps
        start_ang_vel = (Rotation.from_quat(quat[-1]) * Rotation.from_quat(quat[-2]).inv()).as_rotvec() * fps
        # Three seconds give the recorded endpoint velocity room to decay; live guards
        # still decide whether a particular derived exit is executable.
        frames = quintic_interpolate_reference_frames(
            source, start_lin_vel, start_dof_vel, target,
            np.zeros(3, np.float32), np.zeros(23, np.float32),
            int(round(3 * fps)) + 1, fps,
            start_ang_vel=start_ang_vel, target_ang_vel=np.zeros(3, np.float32),
        )
        hold_n = int(round(2 * fps)) + 1
        hold = {
            "root_pos": np.repeat(target.root_pos[None], hold_n, axis=0).astype(np.float32),
            "root_rot": np.repeat(frames.root_rot[-1][None], hold_n, axis=0).astype(np.float32),
            "dof_pos": np.repeat(target.dof_pos[None], hold_n, axis=0).astype(np.float32),
        }
        for key, source_values, exit_values in (
            ("root_pos", pos, frames.root_pos),
            ("root_rot", quat, frames.root_rot),
            ("dof_pos", joints, frames.dof_pos),
        ):
            if not np.allclose(source_values[-1], exit_values[0], atol=1e-5) or not np.allclose(exit_values[-1], hold[key][0], atol=1e-5):
                raise ValueError(f"terminal seam mismatch: {entry['task_id']} {key}")
        ending = task / "derived"
        ending.mkdir(exist_ok=False)
        for name, values in (
            ("exit_quintic.npz", {"root_pos": frames.root_pos, "root_rot": frames.root_rot, "dof_pos": frames.dof_pos}),
            ("stand_hold.npz", hold),
        ):
            with (ending / name).open("xb") as stream:
                np.savez_compressed(stream, fps=fps, **values)
        derived = json.loads(json.dumps(source_recipe))
        for index, (segment_id, name, kind) in enumerate((
            ("transition_terminal_to_stand_idle_quintic", "exit_quintic.npz", "transition"),
            ("stand_idle_terminal_hold", "stand_hold.npz", "skill"),
        )):
            derived["segments"].append({
                "segment_id": segment_id, "segment_type": kind, "action_id": "stand_idle",
                "asset_id": metadata["identity"]["asset_id"],
                "tracker_id": last["tracker_id"], "format": "canonical_xyzw_gmt23",
                "reference": f"derived/{name}", "sha256": sha256(ending / name),
                "end_behavior": "hold", "derived": True,
            })
        (task / "deploy_recipe.yaml").write_text(yaml.safe_dump(derived, sort_keys=False))
        entry["deployment_segments"] = len(derived["segments"])
        entry["derived_stand_exit"] = {
            "asset_id": metadata["identity"]["asset_id"],
            "source_endpoint_sha256": last["sha256"],
            "stand_asset_qpos_sha256": sha256(stand_asset / "qpos.npy"),
            "method": "mainline_quintic_3s_then_static_stand_hold_2s",
            "exit_max_joint_speed_rad_s": float(np.max(np.abs(np.diff(frames.dof_pos, axis=0))) * fps),
        }
        entry["blockers"] = [b for b in entry["blockers"]
                             if b != "archived terminal tail is moving; calibrated stand exit is absent"]
        entry["blockers"].append("archived segment seams need an approved continuous live reference")
        if last["tracker_id"] != "gmt_g1":
            entry["blockers"].append("stand_idle has no archived SONIC tracker admission")
    catalog["derived_stand_asset"] = metadata["identity"]["asset_id"]
    catalog["derived_stand_asset_qpos_sha256"] = sha256(stand_asset / "qpos.npy")
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n")
    return {"sequences": len(catalog["entries"]), "derived_exit_segments": 260}


def build_continuous_candidates(bank: Path, *, max_joint_speed_rad_s: float = 10.0):
    """Derive reviewable whole-sequence references; never alter archived frames.

    The historical runner saved each segment in its own root frame. Apply the
    mainline yaw/XYZ reanchor, add explicit quintic gaps, and slow only samples
    whose joint speed exceeds the offline candidate limit. These are candidates
    for hardware review, not a claim that contact or balance was reproduced.
    """
    from execution_runtime.reference_ops import (
        quintic_interpolate_reference_frames, reanchor_reference_frames,
    )
    from execution_runtime.robot_state import KinematicFrame, ReferenceFrames

    bank = Path(bank).resolve()
    catalog_path = bank / "catalog.json"
    catalog = json.loads(catalog_path.read_text())
    if len(catalog["entries"]) != 130:
        raise ValueError("expected the frozen 130-sequence bank")
    totals = {"sequences": 0, "reanchored_segments": 0, "quintic_connectors": 0,
              "time_stretched_segments": 0, "max_original_joint_speed_rad_s": 0.0}

    def save(path, ref):
        with path.open("xb") as stream:
            np.savez_compressed(stream, fps=ref.fps, root_pos=ref.root_pos,
                                root_rot=ref.root_rot, dof_pos=ref.dof_pos)

    for entry in catalog["entries"]:
        task = bank / entry["task_id"]
        recipe = yaml.safe_load((task / "deploy_recipe.yaml").read_text())
        if (task / "continuous_recipe.yaml").exists():
            raise FileExistsError(task / "continuous_recipe.yaml")
        derived_dir = task / "continuous"
        derived_dir.mkdir(exist_ok=False)
        output_rows = []
        previous = None
        for index, row in enumerate(recipe["segments"]):
            with np.load(task / row["reference"], allow_pickle=False) as data:
                ref = ReferenceFrames(float(data["fps"]), *(
                    np.asarray(data[key], np.float32) for key in ("root_pos", "root_rot", "dof_pos")
                ))
            if ref.dof_pos.ndim != 2 or ref.dof_pos.shape[1] != 23 or len(ref.dof_pos) < 2:
                raise ValueError(f"invalid saved segment: {entry['task_id']} {index}")
            original_speed = float(np.max(np.abs(np.diff(ref.dof_pos, axis=0))) * ref.fps)
            totals["max_original_joint_speed_rad_s"] = max(
                totals["max_original_joint_speed_rad_s"], original_speed)
            if previous is not None:
                current = SimpleNamespace(root_pos=previous.root_pos[-1],
                                          root_quat=previous.root_rot[-1, [3, 0, 1, 2]])
                ref = reanchor_reference_frames(
                    ref, current, {"root_reference_mode": "absolute_root", "reanchor_yaw_only": True})
                totals["reanchored_segments"] += 1
            # Retain every original sample in canonical/, and make any timing
            # change explicit in continuous_recipe.yaml and catalog.json.
            stretch = max(1, int(np.ceil(original_speed / max_joint_speed_rad_s)))
            if stretch > 1:
                from scipy.spatial.transform import Slerp
                source_t = np.arange(len(ref.dof_pos)) / ref.fps
                target_t = np.arange((len(ref.dof_pos) - 1) * stretch + 1) / ref.fps
                sample_t = target_t / stretch
                ref = ReferenceFrames(ref.fps,
                    np.stack([np.interp(sample_t, source_t, col) for col in ref.root_pos.T], axis=1).astype(np.float32),
                    Slerp(source_t, Rotation.from_quat(ref.root_rot))(sample_t).as_quat().astype(np.float32),
                    np.stack([np.interp(sample_t, source_t, col) for col in ref.dof_pos.T], axis=1).astype(np.float32))
                totals["time_stretched_segments"] += 1
            if previous is not None:
                source = KinematicFrame(previous.root_pos[-1], previous.root_rot[-1], previous.dof_pos[-1])
                target = KinematicFrame(ref.root_pos[0], ref.root_rot[0], ref.dof_pos[0])
                joint_gap = float(np.max(np.abs(source.dof_pos - target.dof_pos)))
                rotation_gap = float((Rotation.from_quat(source.root_quat).inv()
                                      * Rotation.from_quat(target.root_quat)).magnitude())
                if joint_gap > 1e-5 or rotation_gap > 1e-5:
                    duration = max(2.0, 2.0 * joint_gap / max_joint_speed_rad_s)
                    n = int(np.ceil(duration * ref.fps)) + 1
                    bridge = quintic_interpolate_reference_frames(
                        source, np.zeros(3, np.float32), np.zeros(23, np.float32),
                        target, np.zeros(3, np.float32), np.zeros(23, np.float32),
                        n, ref.fps)
                    name = f"gap_{index:04d}.npz"
                    save(derived_dir / name, bridge)
                    output_rows.append({
                        "segment_id": f"derived_continuity_gap_{index:04d}",
                        "segment_type": "transition", "action_id": output_rows[-1]["action_id"],
                        "asset_id": output_rows[-1]["asset_id"],
                        "tracker_id": output_rows[-1]["tracker_id"],
                        "format": "canonical_xyzw_gmt23", "reference": f"continuous/{name}",
                        "sha256": sha256(derived_dir / name), "end_behavior": "hold",
                        "derived": True, "method": "zero_endpoint_velocity_quintic",
                        "source_seam_index": index, "joint_gap_rad": joint_gap,
                        "orientation_gap_rad": rotation_gap,
                    })
                    totals["quintic_connectors"] += 1
            name = f"segment_{index:04d}.npz"
            save(derived_dir / name, ref)
            output_rows.append({**row, "reference": f"continuous/{name}",
                "sha256": sha256(derived_dir / name), "derived": True,
                "source_reference": row["reference"], "source_sha256": row["sha256"],
                "root_method": "mainline_absolute_root_yaw_xyz" if index else "original_origin",
                "time_stretch_factor": stretch})
            previous = ref
        candidate = {**recipe, "segments": output_rows,
                     "routes": [{"source_tracker": a["tracker_id"],
                                 "target_tracker": b["tracker_id"],
                                 "source_asset": a["asset_id"], "target_asset": b["asset_id"]}
                                for a, b in zip(output_rows, output_rows[1:])
                                if a["tracker_id"] != b["tracker_id"]]}
        (task / "continuous_recipe.yaml").write_text(yaml.safe_dump(candidate, sort_keys=False))
        entry["continuous_candidate"] = {
            "recipe": "continuous_recipe.yaml", "recipe_sha256": sha256(task / "continuous_recipe.yaml"),
            "segments": len(output_rows), "derived": True,
            "hardware_qualified": False,
            "method": "mainline_yaw_xyz_reanchor_plus_explicit_quintic_gaps",
        }
        entry["warnings"] = [b for b in entry["blockers"] if b in {
            "historical simulation trial failed", "stand_idle has no archived SONIC tracker admission"}]
        entry["blockers"] = [b for b in entry["blockers"] if b not in {
            "archived segment seams need an approved continuous live reference",
            "historical simulation trial failed",
            "stand_idle has no archived SONIC tracker admission",
        }]
        totals["sequences"] += 1
    catalog["continuous_candidate_summary"] = totals
    catalog_path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2) + "\n")
    return totals


def build_bank(source: Path, task_manifest: Path, destination: Path):
    """Copy only traces named by the frozen 130-task manifest, never the 400 set."""
    source, destination = source.resolve(), destination.resolve()
    ids = json.loads(task_manifest.read_text())["task_ids"]
    if len(ids) != 130 or len(set(ids)) != 130:
        raise ValueError("expected 130 unique frozen task IDs")
    records = [json.loads(line) for line in (source / "raw_trials.jsonl").read_text().splitlines()]
    by_id = {row["task_id"]: row for row in records}
    if len(by_id) != 130 or set(by_id) != set(ids):
        raise ValueError("historical results do not match the frozen 130-task manifest")
    trial_dirs = {}
    for path in (source / "runtime/choreo").glob("trial_*/trial_manifest.json"):
        key = json.loads(path.read_text())["task_id"].removeprefix("choreo_")
        if key in trial_dirs:
            raise ValueError(f"duplicate trial directory: {key}")
        trial_dirs[key] = path.parent
    destination.mkdir(parents=True, exist_ok=False)
    catalog = []
    for task_id in ids:
        row, trial = by_id[task_id], trial_dirs.get(task_id)
        task_dir = destination / task_id
        task_dir.mkdir()
        plan = {
            "task_id": task_id,
            "prompt": row["prompt"],
            "predicted_action_ids": row["predicted_action_ids"],
            "executed_action_ids": row["executed_action_ids"],
            "source_trial_key": row["trial_key"],
        }
        write_json(task_dir / "plan.json", plan)
        write_json(task_dir / "historical_result.json", row)
        segments, blockers = [], []
        if trial is None:
            blockers.append("archived trial directory missing")
        else:
            source_segments = []
            for manifest_path in trial.glob("segment_*/segment_manifest.json"):
                data = json.loads(manifest_path.read_text())
                context = data.get("tracker_context") or {}
                source_segments.append((context.get("segment_index"), manifest_path, data, context))
            source_segments.sort(key=lambda item: -1 if item[0] is None else item[0])
            if [x[0] for x in source_segments] != list(range(len(source_segments))):
                blockers.append("archived segment order is incomplete or ambiguous")
            reports = row.get("tracker_segment_reports") or []
            for index, manifest_path, data, context in source_segments:
                ref = manifest_path.parent / "reference_frames.npz"
                if not ref.is_file():
                    blockers.append(f"missing reference: {data['segment_id']}")
                    continue
                target = task_dir / "canonical" / f"{index:04d}.npz"
                target.parent.mkdir(exist_ok=True)
                shutil.copy2(ref, target)
                tracker = reports[index].get("selected_tracker_id") if index < len(reports) else None
                if tracker not in {"gmt_g1", "sonic_g1"}:
                    blockers.append(f"no live adapter for segment {data['segment_id']}: {tracker}")
                asset = context.get("asset_id") or context.get("target_asset_id") or context.get("source_asset_id")
                if not asset:
                    blockers.append(f"asset identity missing: {data['segment_id']}")
                segments.append({
                    "segment_id": data["segment_id"],
                    "segment_type": data["segment_type"],
                    "action_id": data.get("action_id") or context.get("action_id") or data["segment_id"],
                    "asset_id": asset,
                    "tracker_id": tracker,
                    "format": "canonical_xyzw_gmt23",
                    "reference": f"canonical/{index:04d}.npz",
                    "sha256": sha256(target),
                    "end_behavior": "hold",
                    "source_segment_manifest_sha256": sha256(manifest_path),
                })
            if len(reports) != len(segments):
                blockers.append("Tracker report/segment count mismatch")
        if len([s for s in segments if s["segment_type"] == "skill"]) < row["sequence_length"]:
            blockers.append("historical trace does not contain every requested skill")
        if not row["sequence_success"]:
            blockers.append("historical simulation trial failed")
        if segments and terminal_tail_moving(task_dir / segments[-1]["reference"]):
            blockers.append("archived terminal tail is moving; calibrated stand exit is absent")
        routes = []
        for a, b in zip(segments, segments[1:]):
            if a["tracker_id"] != b["tracker_id"]:
                routes.append({"source_tracker": a["tracker_id"], "target_tracker": b["tracker_id"],
                               "source_asset": a["asset_id"], "target_asset": b["asset_id"]})
        recipe = {
            "schema_version": 1, "protocol": PROTOCOL,
            "reference_stage": "after_transition_planning",
            "plan_provenance": {"task_plan": "plan.json", "task_plan_sha256": sha256(task_dir / "plan.json")},
            "wrist_defaults_29": None,
            "segments": segments, "routes": routes,
        }
        (task_dir / "recipe.yaml").write_text(yaml.safe_dump(recipe, sort_keys=False))
        catalog.append({"number": len(catalog) + 1, "task_id": task_id,
                        "prompt": row["prompt"], "action_ids": row["action_ids"],
                        "historical_success": row["sequence_success"],
                        "historical_failure_category": row["failure_category"],
                        "segments": len(segments), "cross_tracker_switches": len(routes),
                        "terminal_check": "requires validate_timeline against calibrated config",
                        "blockers": blockers})
    write_json(destination / "catalog.json", {
        "schema_version": 1,
        "source": str(source.relative_to(ROOT)) if source.is_relative_to(ROOT) else str(source),
        "task_manifest_sha256": sha256(task_manifest),
        "historical_raw_trials_sha256": sha256(source / "raw_trials.jsonl"),
        "entries": catalog,
    })
    return {"sequences": len(catalog), "references": sum(x["segments"] for x in catalog)}


def select_ids(ids, all_sequences=False, bank=BANK):
    entries = json.loads((bank / "catalog.json").read_text())["entries"]
    by_id = {e["task_id"]: e for e in entries}
    by_number = {str(e["number"]): e for e in entries}
    if not ids and not all_sequences:
        raise ValueError("select --ids or --all")
    selected = entries if all_sequences else []
    if not all_sequences:
        for value in ids:
            entry = by_id.get(value) or by_number.get(value)
            if entry is None:
                raise ValueError(f"unknown frozen sequence: {value}")
            if entry not in selected:
                selected.append(entry)
    return selected


def list_sequences(ids=(), bank=BANK):
    entries = select_ids(ids, bank=bank) if ids else json.loads((bank / "catalog.json").read_text())["entries"]
    return [{k: e[k] for k in ("number", "task_id", "action_ids", "historical_success", "segments", "blockers")}
            | {"warnings": e.get("warnings", []),
               "continuous_candidate_segments": e.get("continuous_candidate", {}).get("segments")}
            for e in entries]


def run_sequences(ids, config_path, output_root, *, all_sequences=False, confirm_each=False,
                  skip_completed=False, protocol=None, approved_bundles=None, bank=BANK):
    if protocol != PROTOCOL:
        raise ValueError("explicit real_robot_deploy_v1 required")
    entries = select_ids(ids, all_sequences, bank)
    config = load_config(config_path)
    wrists = config["hardware"].get("wrist_reference_29")
    output_root = Path(output_root).resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    outcomes = []
    for entry in entries:
        task_id = entry["task_id"]
        home = output_root / task_id
        if skip_completed and any(json.loads(p.read_text()).get("status") == "completed"
                                  for p in home.glob("attempt_*/summary.json")):
            outcomes.append({"task_id": task_id, "status": "skipped_completed"})
            continue
        if confirm_each and input(f"Type {task_id} to start this live sequence: ").strip() != task_id:
            outcomes.append({"task_id": task_id, "status": "skipped_by_operator"})
            continue
        attempt = home / f"attempt_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:8]}"
        attempt.mkdir(parents=True)
        shutil.copy2(config_path, attempt / "hardware_config.yaml")
        summary = {"task_id": task_id, "number": entry["number"],
                   "status": "started", "started_at": datetime.now(timezone.utc).isoformat(),
                   "config_sha256": sha256(config_path), "command": [sys.executable, *sys.argv]}
        write_json(attempt / "started.json", summary)
        try:
            approved = (Path(approved_bundles) / task_id / "bundle.json") if approved_bundles else None
            if approved and approved.is_file():
                from deploy.bundle import load_bundle
                manifest, _ = load_bundle(approved)
                plan = json.loads((approved.parent / manifest["plan_provenance"]["file"]).read_text())
                historical = json.loads((bank / task_id / "plan.json").read_text())
                if plan.get("task_id") != task_id or plan.get("predicted_action_ids") != historical["predicted_action_ids"]:
                    raise ValueError("approved bundle task ID or action order differs from frozen sequence")
                actions = [row["action_id"] for row in manifest["segments"]]
                remaining = iter(actions)
                if (not all(any(action == expected for action in remaining)
                            for expected in historical["predicted_action_ids"])
                        or actions[-1] != "stand_idle"):
                    raise ValueError("approved bundle omits a planned action or final stand_idle")
                bundle = approved
            else:
                if entry["blockers"]:
                    raise ValueError("; ".join(entry["blockers"]))
                if wrists is None or config["hardware"].get("wrist_reference_verified") is not True:
                    raise ValueError("calibrated hardware wrist_reference_29 and verification required")
                recipe_file = bank / task_id / "continuous_recipe.yaml"
                if not recipe_file.exists():
                    raise ValueError("continuous candidate recipe missing")
                recipe = yaml.safe_load(recipe_file.read_text())
                recipe["wrist_defaults_29"] = wrists
                recipe_path = attempt / "recipe.yaml"
                for segment in recipe["segments"]:
                    segment["reference"] = str((bank / task_id / segment["reference"]).resolve())
                recipe["plan_provenance"]["task_plan"] = str((bank / task_id / "plan.json").resolve())
                recipe_path.write_text(yaml.safe_dump(recipe, sort_keys=False))
                bundle = prepare(recipe_path, attempt / "prepared")
            summary["bundle_sha256"] = sha256(bundle)
            run(config_path, bundle, attempt / "live", protocol)
            summary["status"] = "completed"
            summary["exit_reason"] = "completed"
        except BaseException as exc:
            summary["status"] = "failed"
            summary["exit_reason"] = f"{type(exc).__name__}: {exc}"
            (attempt / "error.log").write_text(traceback.format_exc())
            if isinstance(exc, KeyboardInterrupt):
                raise
        finally:
            summary["ended_at"] = datetime.now(timezone.utc).isoformat()
            write_json(attempt / "summary.json", summary)
        outcomes.append({"task_id": task_id, "status": summary["status"],
                         "exit_reason": summary.get("exit_reason"), "log_dir": str(attempt)})
        if summary["status"] != "completed":
            break
    return outcomes
