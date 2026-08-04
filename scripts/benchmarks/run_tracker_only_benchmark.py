#!/usr/bin/env python3
"""Serial tracker-only benchmark on 500 frozen CHOREO trajectories."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from execution_runtime.canonical import CanonicalReference, CanonicalRobotState
from execution_runtime.tracker.adapter import load_tracker_spec
from execution_runtime.tracker.external import ExternalTrackerAdapter
from execution_runtime.tracker.registry import tracker_attempt_admitted


SEED = 20260728
COUNT = 500
TRACKERS = ("gmt_g1", "opentrack_g1", "twist2_g1", "holomotion_g1", "sonic_g1", "hact_g1")
PRIORITY = {
    "gmt_g1": 100, "twist2_g1": 40, "holomotion_g1": 30,
    "sonic_g1": 25, "opentrack_g1": 21, "hact_g1": 20,
}
DISPLAY = {
    "gmt_g1": "GMT",
    "opentrack_g1": "OpenTrack",
    "twist2_g1": "TWIST2",
    "holomotion_g1": "HoloMotion",
    "sonic_g1": "SONIC",
    "hact_g1": "H-ACT",
    "choreo_selector": "CHOREO (admission selector)",
}
MANIFEST = ROOT / "experiments/main_table/data/tracker_only_500_manifest.json"
OUTPUT = ROOT / "experiments/main_table/outputs/tracker_only"
RESULTS = ROOT / "experiments/main_table/results"
STATUS = RESULTS / "tracker_only_status.json"


def run_paths(count: int) -> tuple[Path, Path, str]:
    if count == COUNT:
        return OUTPUT, STATUS, "tracker_only_results"
    return (
        OUTPUT.with_name(f"tracker_only_n{count}"),
        RESULTS / f"tracker_only_n{count}_status.json",
        f"tracker_only_n{count}_results",
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def build_manifest() -> dict:
    candidates = sorted(
        [path.name for path in (ROOT / "assets/actions/skills").glob("sm_*") if path.is_dir()],
        key=lambda asset_id: hashlib.sha256(f"{SEED}|{asset_id}".encode()).hexdigest(),
    )
    clips = []
    for asset_id in candidates:
        folder = ROOT / "assets/actions/skills" / asset_id
        qpos_path, qvel_path = folder / "qpos.npy", folder / "qvel.npy"
        metadata_path, validation_path = folder / "metadata.yaml", folder / "validation_report.json"
        if not all(path.is_file() for path in (qpos_path, qvel_path, metadata_path, validation_path)):
            continue
        validation = json.loads(validation_path.read_text(encoding="utf-8"))
        if not validation.get("approved"):
            continue
        metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
        fps = float(metadata["identity"]["fps"])
        qpos, qvel = np.load(qpos_path, mmap_mode="r"), np.load(qvel_path, mmap_mode="r")
        if (
            qpos.ndim != 2 or qpos.shape[1] != 30
            or qvel.ndim != 2 or qvel.shape[1] != 29
            or len(qpos) < 2 or len(qvel) != len(qpos) or fps <= 0
        ):
            continue
        clips.append({
            "asset_id": asset_id,
            "action_id": metadata["identity"]["action_id"],
            "fps": fps,
            "source_frames": int(len(qpos)),
            "effective_frames": int(min(len(qpos), round(3.0*fps) + 1)),
            "qpos_path": qpos_path.relative_to(ROOT).as_posix(),
            "qvel_path": qvel_path.relative_to(ROOT).as_posix(),
            "sha256": {
                "qpos": sha256(qpos_path),
                "qvel": sha256(qvel_path),
                "metadata": sha256(metadata_path),
                "validation": sha256(validation_path),
            },
        })
        if len(clips) == COUNT:
            break
    if len(clips) != COUNT:
        raise RuntimeError(f"need {COUNT} approved trajectories, found {len(clips)}")
    manifest = {
        "schema_version": 1,
        "benchmark": "tracker_only_shared_choreo_trajectories",
        "seed": SEED,
        "serial_only": True,
        "unique_trajectories": COUNT,
        "max_clip_seconds": 3.0,
        "trackers": list(TRACKERS),
        "metrics": {
            "tracking_sr": "completed all reference frames, finite, no fall",
            "fall": "root height <0.20 m or body tilt >120 degrees",
            "joint_mae_rad": "mean absolute error on the shared 23 G1 joints",
            "root_error_m": "mean Euclidean root-position error",
            "realtime_factor": "reference duration divided by tracker wall time",
        },
        "choreo_mechanism": (
            "per-asset admission selector: success, fall, joint MAE, foot slip, profile priority"
        ),
        "clips": clips,
    }
    atomic_json(MANIFEST, manifest)
    return manifest


def reference(clip: dict) -> CanonicalReference:
    qpos = np.load(ROOT / clip["qpos_path"])[:clip["effective_frames"]].astype(np.float32)
    qpos[:, :2] -= qpos[0, :2]
    qpos[:, 3:7] /= np.clip(np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True), 1e-8, None)
    return CanonicalReference(
        fps=float(clip["fps"]),
        root_pos=qpos[:, :3],
        root_rot=qpos[:, 3:7],
        dof_pos=qpos[:, 7:30],
    )


def initial_state(value: CanonicalReference) -> CanonicalRobotState:
    return CanonicalRobotState(
        root_pos=value.root_pos[0].copy(),
        root_quat=value.root_rot[0, [3, 0, 1, 2]].copy(),
        dof_pos=value.dof_pos[0].copy(),
        root_lin_vel=np.zeros(3, np.float32),
        root_ang_vel=np.zeros(3, np.float32),
        dof_vel=np.zeros(23, np.float32),
    )


def records(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def physical_success(result, fell: bool) -> bool:
    report = (result.diagnostics or {}).get("tracker_report", {})
    return tracker_attempt_admitted({
        "completed": bool(report.get("completed", result.success)),
        "fell": bool(report.get("fell", fell)),
        "early_terminated": bool(report.get("early_terminated", not result.success and not fell)),
    }, require_quality=False)


def lock():
    # ponytail: one global lock is deliberate; the experiment must be serial.
    path = OUTPUT / ".serial.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            os.kill(int(path.read_text()), 0)
        except (OSError, ValueError):
            path.unlink(missing_ok=True)
            return lock()
        raise RuntimeError(f"tracker benchmark already running (PID {path.read_text().strip()})")
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return path


def external_tracker(tracker_id: str):
    return ExternalTrackerAdapter(
        load_tracker_spec(str(ROOT / "configs/trackers" / f"{tracker_id}.yaml")), ROOT
    )


def gmt_tracker():
    from execution_runtime.tracker.gmt_runner import GMTTrackingRunner

    runner = GMTTrackingRunner(
        gmt_root=Path(r"G:\Code\Python\Paper-Reproduction\GMT\humanoid-general-motion-tracking"),
        robot="g1",
        device="auto",
        model_path=ROOT / "assets/robots/g1/g1.xml",
        policy_path=ROOT / "assets/trackers/gmt_g1/pretrained.pt",
        tracker_spec_path=ROOT / "configs/trackers/gmt_g1.yaml",
        render=False,
    )
    runner.initialize()
    return runner


def run(tracker_id: str, limit: int | None, count: int) -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    if not 1 <= count <= len(manifest["clips"]):
        raise ValueError(f"count must be between 1 and {len(manifest['clips'])}")
    output, status, _ = run_paths(count)
    path = output / tracker_id / "raw_trials.jsonl"
    done = {row["trial_key"] for row in records(path)}
    pending = [
        clip for clip in manifest["clips"][:count]
        if f"{tracker_id}|{clip['asset_id']}|{SEED}" not in done
    ][:limit]
    guard = lock()
    tracker = None
    try:
        tracker = gmt_tracker() if tracker_id == "gmt_g1" else external_tracker(tracker_id)
        initialization = (
            {"contract_verified": True, "tracker_id": tracker_id}
            if tracker_id == "gmt_g1" else tracker.initialize()
        )
        for index, clip in enumerate(pending, 1):
            ref = reference(clip)
            duration = (len(ref.root_pos) - 1) / float(ref.fps)
            record = {
                "schema_version": 1,
                "tracker_id": tracker_id,
                "asset_id": clip["asset_id"],
                "action_id": clip["action_id"],
                "trial_key": f"{tracker_id}|{clip['asset_id']}|{SEED}",
                "seed": SEED,
                "reference_frames": len(ref.root_pos),
                "reference_fps": ref.fps,
                "simulated_time_s": duration,
            }
            started = time.perf_counter()
            try:
                if tracker_id == "gmt_g1":
                    frames = ref.to_reference_frames()
                    tracker.reset_to_reference_frame(frames)
                    result = tracker.track(frames)
                    fell = result.failed_reason == "fell"
                else:
                    tracker.reset(initial_state(ref))
                    result = tracker.track(ref)
                    fell = bool(result.diagnostics["tracker_report"].get("fell"))
                wall = time.perf_counter() - started
                record.update({
                    "status": "complete",
                    "tracking_success": physical_success(result, fell),
                    "fall": fell,
                    "failure_reason": result.failed_reason,
                    "executed_control_steps": result.num_frames,
                    "joint_mae_rad": float(result.metrics.maje),
                    "root_error_m": float(result.metrics.root_pos_error),
                    "foot_slip_mps": float(result.metrics.foot_sliding_mean_mps),
                    "wall_time_s": wall,
                    "realtime_factor": duration / max(wall, 1e-9),
                })
            except Exception as exc:
                record.update({
                    "status": "failed",
                    "tracking_success": False,
                    "fall": False,
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                    "wall_time_s": time.perf_counter() - started,
                })
            append(path, record)
            completed = len(done) + index
            atomic_json(status, {
                "status": "running",
                "tracker_id": tracker_id,
                "completed": completed,
                "expected": count,
                "remaining": count - completed,
                "serial_only": True,
                "initialization": initialization,
                "last_record": record,
            })
            print(json.dumps({
                "tracker": tracker_id, "completed": completed, "expected": count,
                "success": record["tracking_success"], "asset_id": clip["asset_id"],
            }), flush=True)
        atomic_json(status, {
            "status": "complete",
            "tracker_id": tracker_id,
            "completed": len(records(path)),
            "expected": count,
            "remaining": count - len(records(path)),
            "serial_only": True,
        })
    finally:
        close = getattr(tracker, "close", None)
        if callable(close):
            close()
        guard.unlink(missing_ok=True)


def selector(rows_by_tracker: dict[str, dict[str, dict]], asset_id: str) -> dict:
    candidates = [rows_by_tracker[name][asset_id] for name in TRACKERS]
    return min(candidates, key=lambda row: (
        not row["tracking_success"],
        row["fall"],
        float(row.get("joint_mae_rad", float("inf"))),
        float(row.get("foot_slip_mps", float("inf"))),
        -PRIORITY[row["tracker_id"]],
    ))


def summarize(rows: list[dict], tracker_id: str) -> dict:
    complete = [row for row in rows if row["status"] == "complete"]
    return {
        "tracker_id": tracker_id,
        "method": DISPLAY[tracker_id],
        "n": len(rows),
        "tracking_sr_pct": 100*sum(row["tracking_success"] for row in rows)/len(rows),
        "fall_rate_pct": 100*sum(row["fall"] for row in rows)/len(rows),
        "joint_mae_rad": statistics.fmean(row["joint_mae_rad"] for row in complete),
        "root_error_m": statistics.fmean(row["root_error_m"] for row in complete),
        "realtime_factor": statistics.fmean(row["realtime_factor"] for row in complete),
        "runtime_failures": sum(row["status"] != "complete" for row in rows),
    }


def aggregate(count: int) -> None:
    output, status, result_stem = run_paths(count)
    rows_by_tracker = {
        tracker_id: {
            row["asset_id"]: row
            for row in records(output / tracker_id / "raw_trials.jsonl")
        }
        for tracker_id in TRACKERS
    }
    for tracker_id, values in rows_by_tracker.items():
        if len(values) != count:
            raise RuntimeError(f"{tracker_id}: expected {count} records, found {len(values)}")
    summaries = [
        summarize(list(rows_by_tracker[tracker_id].values()), tracker_id)
        for tracker_id in TRACKERS
    ]
    selected = [dict(selector(rows_by_tracker, asset_id), tracker_id="choreo_selector")
                for asset_id in rows_by_tracker["gmt_g1"]]
    summaries.append(summarize(selected, "choreo_selector"))
    selected_counts = {
        tracker_id: sum(row["tracker_id"] == tracker_id for row in [
            selector(rows_by_tracker, asset_id) for asset_id in rows_by_tracker["gmt_g1"]
        ])
        for tracker_id in TRACKERS
    }
    payload = {
        "schema_version": 1,
        "benchmark": "tracker_only_shared_choreo_trajectories",
        "sample_count": count,
        "manifest": MANIFEST.relative_to(ROOT).as_posix(),
        "manifest_sha256": sha256(MANIFEST),
        "serial_only": True,
        "summaries": summaries,
        "choreo_selected_tracker_counts": selected_counts,
        "raw_sha256": {
            tracker_id: sha256(output / tracker_id / "raw_trials.jsonl")
            for tracker_id in TRACKERS
        },
    }
    atomic_json(RESULTS / f"{result_stem}.json", payload)
    columns = [
        "method", "n", "tracking_sr_pct", "fall_rate_pct",
        "joint_mae_rad", "root_error_m", "realtime_factor",
    ]
    with (RESULTS / f"{result_stem}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summaries)
    lines = [
        "| Method | N | Tracking SR ↑ | Fall Rate ↓ | Joint MAE ↓ | Root Error ↓ | RTF ↑ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summaries:
        lines.append(
            f"| {row['method']} | {row['n']} | {row['tracking_sr_pct']:.1f}% | "
            f"{row['fall_rate_pct']:.1f}% | {row['joint_mae_rad']:.3f} rad | "
            f"{row['root_error_m']:.3f} m | {row['realtime_factor']:.2f}× |"
        )
    (RESULTS / f"{result_stem}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    atomic_json(status, {
        "status": "complete",
        "tracker_id": "all",
        "completed": count*len(TRACKERS),
        "expected": count*len(TRACKERS),
        "remaining": 0,
        "serial_only": True,
        "result": f"experiments/main_table/results/{result_stem}.md",
    })
    print("\n".join(lines))


def self_check() -> None:
    assert physical_success(type("R", (), {
        "success": True, "diagnostics": {"tracker_report": {
            "completed": True, "fell": False, "early_terminated": False,
        }}
    })(), False)
    assert not physical_success(type("R", (), {
        "success": True, "diagnostics": {"tracker_report": {
            "completed": False, "fell": True, "early_terminated": True,
        }}
    })(), True)
    rows = {
        name: {"tracker_id": name, "tracking_success": name != "gmt_g1", "fall": False,
               "joint_mae_rad": PRIORITY[name]/1000, "foot_slip_mps": 0.01}
        for name in TRACKERS
    }
    assert min(rows.values(), key=lambda row: (
        not row["tracking_success"], row["fall"], row["joint_mae_rad"],
        row["foot_slip_mps"], -PRIORITY[row["tracker_id"]],
    ))["tracker_id"] == "hact_g1"
    print("tracker-only benchmark self-check passed")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-manifest", action="store_true")
    parser.add_argument("--tracker", choices=TRACKERS)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--count", type=int, default=COUNT)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if sum(bool(value) for value in (
        args.build_manifest, args.tracker, args.all, args.aggregate, args.self_check
    )) != 1:
        parser.error("choose exactly one action")
    if args.build_manifest:
        manifest = build_manifest()
        print(json.dumps({
            "manifest": str(MANIFEST),
            "unique_trajectories": manifest["unique_trajectories"],
            "serial_only": manifest["serial_only"],
        }, ensure_ascii=False))
    elif args.tracker:
        run(args.tracker, args.limit, args.count)
    elif args.all:
        for tracker_id in TRACKERS:
            run(tracker_id, None, args.count)
        aggregate(args.count)
    elif args.aggregate:
        aggregate(args.count)
    else:
        self_check()


if __name__ == "__main__":
    main()
