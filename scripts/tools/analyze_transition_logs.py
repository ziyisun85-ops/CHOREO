#!/usr/bin/env python
"""A5-A8: transition-branch, boundary-state, boundary-cost and timing analyses.

Log-only.  Reads the frozen outline run:
  episodes/adaptive   Full CHOREO, 2,000 sequence trials
  episodes/transition 5 transition methods x 2,000 trials
  per-episode telemetry/sequence_trace.npz (dt=0.02, fall_detected)
  per-episode runtime/trial_*/segment_*/result.json + reference_frames.npz
No simulation is started.
"""
import argparse
from collections import Counter, defaultdict
import glob
import json
import math
import platform
import re
import subprocess
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / "outputs/outline_prepared_20261102_v4"
DEFAULT_OUT = ROOT / "outputs/log_analysis_20261110_v1"
SEEDS = [11, 23, 37, 53, 71]
LENGTHS = [2, 3, 5, 8]
WEIGHTS = {"joint_pose": 1.0, "joint_velocity": 0.35, "root_position": 0.25,
           "root_height": 0.8, "root_orientation": 0.5, "root_linear_velocity": 0.35,
           "root_angular_velocity": 0.25, "foot_contact": 1.25}
THRESHOLDS = {"joint_pose": 0.18, "joint_velocity": 0.25, "root_position": 0.50,
              "root_height": 0.18, "root_orientation": 0.25, "root_linear_velocity": 0.40,
              "root_angular_velocity": 0.50, "foot_contact": 0.0}
BRANCH = {
    "best_boundary_pair_within_thresholds": "direct_hermite",
    "adaptive_live_low_risk_hermite": "lowrisk_hermite",
    "adaptive_live_reject_hermite_fallback": "reject_hermite",
    "adaptive_safe_stand_fallback": "stand_fallback",
}
METHODS = ["direct", "fixed_hermite", "fixed_stand_bridge", "motion_matching", "choreo"]


def load(path):
    return json.loads(Path(path).read_text())


def write(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def p50_p90(values):
    values = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not values:
        return {"n": 0, "median": None, "p90": None, "p95": None, "mean": None}
    array = np.asarray(values)
    return {"n": len(values), "median": float(np.median(array)),
            "p90": float(np.quantile(array, 0.90)),
            "p95": float(np.quantile(array, 0.95)), "mean": float(array.mean())}


def quat_up_angle_wxyz(a, b):
    def up(q):
        x, y, z, w = np.asarray(q, dtype=np.float64)
        return np.array([2.0 * (x * z + w * y), 2.0 * (y * z - w * x),
                         1.0 - 2.0 * (x * x + y * y)])
    qa = np.asarray(a, dtype=np.float64)
    qb = np.asarray(b, dtype=np.float64)
    qa /= max(float(np.linalg.norm(qa)), 1e-12)
    qb /= max(float(np.linalg.norm(qb)), 1e-12)
    return float(np.arccos(np.clip(float(np.dot(up(qa), up(qb))), -1.0, 1.0)))


def quat_up_angle_xyzw_to_wxyz(a, b):
    """a is xyzw, b is wxyz (the runtime measured-state convention)."""
    x, y, z, w = a
    return quat_up_angle_wxyz([w, x, y, z], b)


def fall_time(episode_dir):
    path = Path(episode_dir) / "telemetry/sequence_trace.npz"
    if not path.exists():
        return None
    trace = np.load(path)
    flags = trace["fall_detected"]
    if not bool(flags.any()):
        return None
    return float(int(np.argmax(flags)) * float(trace["dt"]))


class TransitionData:
    def __init__(self, data_dir):
        self.dir = Path(data_dir)
        self.tasks = {t["task_id"]: t for t in load(self.dir / "tasks.json")}
        self.assets = {k: v["asset_id"] for k, v in load(self.dir / "assets.json").items()}
        self.manifest = load(self.dir / "manifest.json")
        self.assignments = load(self.dir / "assignments.json")
        self._skills = {}

    def skill(self, asset):
        if asset not in self._skills:
            folder = ROOT / "assets/actions/skills" / asset
            metadata = yaml.safe_load((folder / "metadata.yaml").read_text())
            qpos = np.load(folder / "qpos.npy")
            qvel = np.load(folder / "qvel.npy")
            features = np.load(folder / "features.npz")
            self._skills[asset] = {"metadata": metadata, "qpos": qpos, "qvel": qvel,
                                   "features": features}
        return self._skills[asset]

    def task_boundaries(self, task_id):
        task = self.tasks[task_id]
        if any(action not in self.assets for action in task["actions"]):
            return None
        return [self.assets[action] for action in task["actions"]]


def segments(episode_dir):
    out = []
    for path in glob.glob(str(Path(episode_dir) / "runtime/trial_*/segment_*/result.json")):
        result = load(path)
        out.append((result, Path(path).parent))
    return out


def segment_rank(result):
    sid = result.get("segment_id", "")
    if "_seam_" in sid:
        return 0
    if "_bridge_" in sid or result.get("transition_type") == "bridge_body":
        return 1
    if sid.endswith("_post"):
        return 2
    return 0


def adaptive_rows(data):
    """One row per attempted boundary of Full CHOREO, with A5/A6 quantities."""
    rows = []
    timing = {"segments": 0, "timing_null": 0}
    for path in glob.glob(str(data.dir / "episodes/adaptive/*/episode.json")):
        episode = load(path)
        attempts = episode.get("attempts") or []
        if not attempts:
            continue
        ep = Path(path).parent
        ft = fall_time(ep)
        segs = segments(ep)
        by_id = {r["segment_id"]: (r, d) for r, d in segs}
        for r, _ in segs:
            timing["segments"] += 1
            if r.get("timing") is None:
                timing["timing_null"] += 1
        by_boundary = defaultdict(list)
        for r, d in segs:
            match = re.match(r"transition_(\d+)_", r.get("segment_id", ""))
            if match:
                by_boundary[int(match.group(1))].append((r, d))
        for attempt in attempts:
            k = int(attempt["index"])
            boundary = next((b for b in episode.get("boundaries") or []
                             if int(b.get("boundary_id", -1)) == k), None)
            if boundary is None or boundary.get("boundary_time") is None:
                continue
            branch = BRANCH.get(attempt["reason"], "other")
            transitions = sorted(by_boundary.get(k, []), key=lambda item: segment_rank(item[0]))
            first = transitions[0][0] if transitions else None
            bridge_bodies = [r for r, _ in transitions if r.get("transition_type") == "bridge_body"]
            bridge_frames = sum(int(r.get("num_frames") or 0) for r in bridge_bodies)
            fall_after = (ft is not None and boundary["boundary_time"] < ft <= boundary["boundary_time"] + 2.0)

            row = {"sequence_id": episode["sequence_id"], "seed": episode["seed"],
                   "length": episode["sequence_length"], "boundary_id": k,
                   "branch": branch, "reason": attempt["reason"],
                   "boundary_time": float(boundary["boundary_time"]),
                   "fall_time": ft, "fall_within_2s": bool(fall_after),
                   "bridge_length": len(bridge_bodies), "bridge_frames": bridge_frames,
                   "bridge_assets": [r.get("asset_id") for r in bridge_bodies],
                   "transition_success": bool(boundary.get("transition_success"))}

            # A6: measured state at the first transition segment vs previous skill reference.
            skill_id = f"skill_{k:03d}_"
            previous = next(((r, d) for sid, (r, d) in by_id.items() if sid.startswith(skill_id)), None)
            if first and previous:
                reference = np.load(previous[1] / "reference_frames.npz")
                state = first.get("transition_start_state") or {}
                if len(reference["root_pos"]) and state:
                    skill = data.skill(previous[0]["asset_id"])
                    feature_index = min(int(previous[0]["end_frame"]) - 1,
                                        len(skill["features"]["root_linear_velocity_world"]) - 1)
                    row["a6"] = {
                        "joint_mae_rad": float(np.mean(np.abs(
                            np.asarray(reference["dof_pos"][-1]) - np.asarray(state["start_dof_pos"])))),
                        "root_height_diff_m": float(abs(
                            float(reference["root_pos"][-1][2]) - float(state["start_root_pos"][2]))),
                        "up_angle_rad": quat_up_angle_xyzw_to_wxyz(
                            reference["root_rot"][-1], state["start_root_quat_wxyz"]),
                        "root_lin_vel_diff_mps": float(np.linalg.norm(
                            np.asarray(skill["features"]["root_linear_velocity_world"][feature_index])
                            - np.asarray(state["start_root_lin_vel"]))),
                        "root_ang_vel_diff_radps": float(np.linalg.norm(
                            np.asarray(skill["features"]["root_angular_velocity"][feature_index])
                            - np.asarray(state["start_root_ang_vel"]))),
                        "feature_index_capped": bool(int(previous[0]["end_frame"]) - 1 >=
                                                     len(skill["features"]["root_linear_velocity_world"])),
                    }
            rows.append(row)
    return rows, timing


def a5(data, rows):
    by_length = {str(length): Counter() for length in LENGTHS}
    for row in rows:
        by_length[str(row["length"])][row["branch"]] += 1
    overall = Counter(row["branch"] for row in rows)
    bridge_rows = [r for r in rows if r["bridge_length"] > 0]
    branch_table = {}
    for branch in ["direct_hermite", "lowrisk_hermite", "reject_hermite", "stand_fallback"]:
        subset = [r for r in rows if r["branch"] == branch]
        falls = sum(r["fall_within_2s"] for r in subset)
        branch_table[branch] = {
            "attempts": len(subset), "falls_within_2s": falls,
            "fall_rate_percent": 100.0 * falls / len(subset) if subset else None,
            "by_length": {str(length): {
                "attempts": sum(1 for r in subset if r["length"] == length),
                "falls_within_2s": sum(1 for r in subset if r["length"] == length and r["fall_within_2s"]),
                "fall_rate_percent": (100.0 * sum(1 for r in subset if r["length"] == length and r["fall_within_2s"])
                                      / sum(1 for r in subset if r["length"] == length))
                if sum(1 for r in subset if r["length"] == length) else None}
                for length in LENGTHS},
        }
    # Boundaries that were planned but never attempted, plus assignment-level excludes.
    episodes = [load(p) for p in glob.glob(str(data.dir / "episodes/adaptive/*/episode.json"))]
    planned = sum(len(e.get("boundaries") or []) for e in episodes)
    attempted = len(rows)
    status = Counter((e["status"], bool(e.get("reject")), e.get("failure_category")) for e in episodes
                     if e["status"] != "completed" or not (e.get("attempts") or []))
    return {
        "scope": "Full CHOREO attempts only; 8-tracker pool, group-0 assignments",
        "samples": {"episodes": len(episodes), "planned_boundary_instances": planned,
                    "attempted_boundary_instances": attempted,
                    "unreached_boundary_instances": planned - attempted,
                    "episodes_with_attempts": len({(r["sequence_id"], r["seed"]) for r in rows})},
        "branch_counts": dict(overall),
        "branch_counts_by_length": {k: dict(v) for k, v in by_length.items()},
        "branch_table": branch_table,
        "bridge_usage": {
            "executed_bridge_boundaries": len(bridge_rows),
            "chain_length_distribution": dict(Counter(r["bridge_length"] for r in bridge_rows)),
            "bridge_asset_ids": dict(Counter(a for r in bridge_rows for a in r["bridge_assets"])),
            "bridge_frames_total": int(sum(r["bridge_frames"] for r in bridge_rows)),
            "bridge_seconds_total": round(sum(r["bridge_frames"] for r in bridge_rows) * 0.02, 6),
            "stand_fallback_executed": sum(1 for r in rows
                                           if r["branch"] == "stand_fallback" and r["bridge_length"] > 0),
            "stand_fallback_not_executed": sum(1 for r in rows
                                               if r["branch"] == "stand_fallback" and r["bridge_length"] == 0),
        },
        "non_attempted_accounting": {str(k): v for k, v in status.items()},
        "notes": [
            "branch is the recorded transition_plan reason of the first transition segment.",
            "bridge_length counts executed bridge_body segments; no multi-bridge chain exists.",
            "fall_within_2s uses the first fall_detected frame in (boundary_time, boundary_time+2.0].",
        ],
    }


def a6(rows):
    metrics = ["joint_mae_rad", "root_height_diff_m", "up_angle_rad",
               "root_lin_vel_diff_mps", "root_ang_vel_diff_radps"]
    present = [r for r in rows if r.get("a6")]
    overall = {metric: p50_p90([r["a6"][metric] for r in present]) for metric in metrics}
    by_branch = {}
    for branch in sorted({r["branch"] for r in present}):
        subset = [r for r in present if r["branch"] == branch]
        by_branch[branch] = {metric: p50_p90([r["a6"][metric] for r in subset]) for metric in metrics}
    by_length = {}
    for length in LENGTHS:
        subset = [r for r in present if r["length"] == length]
        by_length[str(length)] = {metric: p50_p90([r["a6"][metric] for r in subset]) for metric in metrics}
    return {
        "scope": "measured transition_start_state vs previous skill reference_frames[-1]",
        "samples": {"attempts": len(rows), "with_deviation_record": len(present),
                    "feature_index_capped": sum(1 for r in present if r["a6"]["feature_index_capped"])},
        "units": {"joint_mae_rad": "rad (mean over 29 DOF)",
                  "root_height_diff_m": "m", "up_angle_rad": "rad",
                  "root_lin_vel_diff_mps": "m/s", "root_ang_vel_diff_radps": "rad/s"},
        "overall": overall,
        "by_branch": by_branch,
        "by_length": by_length,
        "up_angle_median_deg": float(np.degrees(overall["up_angle_rad"]["median"]))
        if overall["up_angle_rad"]["median"] is not None else None,
        "up_angle_p90_deg": float(np.degrees(overall["up_angle_rad"]["p90"]))
        if overall["up_angle_rad"]["p90"] is not None else None,
    }


def contact(skill, frame):
    features = skill["features"]
    confidence = features["foot_contact_confidence"] if "foot_contact_confidence" in features.files else None
    known = np.asarray(confidence)[frame] > 0 if confidence is not None else np.ones(2, dtype=bool)
    left = features["left_foot_contact"] if "left_foot_contact" in features.files else None
    right = features["right_foot_contact"] if "right_foot_contact" in features.files else None
    return (bool(np.asarray(left)[frame]) if left is not None and known[0] else None,
            bool(np.asarray(right)[frame]) if right is not None and known[1] else None)


def components(data, source, target):
    qpos_s, qvel_s = source["qpos"], source["qvel"]
    qpos_t, qvel_t = target["qpos"], target["qvel"]
    bounds_s, bounds_t = source["metadata"]["boundaries"], target["metadata"]["boundaries"]
    source_frame = int((bounds_s.get("default_end_frame") or bounds_s["exit_window_end"])) - 1
    target_frame = int(bounds_t.get("default_start_frame")
                       if bounds_t.get("default_start_frame") is not None
                       else bounds_t["entry_window_start"])
    exit_origin = int(bounds_s.get("exit_window_start") or 0)
    entry_origin = int(bounds_t.get("entry_window_start") or 0)
    source_frame = max(0, min(source_frame, len(qpos_s) - 1))
    target_frame = max(0, min(target_frame, len(qpos_t) - 1))
    src_pos = np.asarray(qpos_s[source_frame], dtype=np.float64)
    tgt_pos = np.asarray(qpos_t[target_frame], dtype=np.float64)
    src_vel = np.asarray(qvel_s[source_frame], dtype=np.float64)
    tgt_vel = np.asarray(qvel_t[target_frame], dtype=np.float64)

    def feature(skill, key, fallback):
        values = skill["features"][key] if key in skill["features"].files else None
        return np.asarray(values[source_frame if skill is source else target_frame], dtype=np.float64) \
            if values is not None else np.asarray(fallback, dtype=np.float64)

    values = {
        "joint_pose": float(np.mean(np.abs(src_pos[7:] - tgt_pos[7:]))),
        "joint_velocity": float(np.mean(np.abs(src_vel[6:] - tgt_vel[6:]))),
        "root_position": float(np.linalg.norm((src_pos[:2] - qpos_s[exit_origin, :2])
                                               - (tgt_pos[:2] - qpos_t[entry_origin, :2]))),
        "root_height": float(abs(src_pos[2] - tgt_pos[2])),
        "root_orientation": quat_up_angle_wxyz(src_pos[3:7], tgt_pos[3:7]),
        "root_linear_velocity": float(np.linalg.norm(
            feature(source, "root_linear_velocity_world", src_vel[:3])
            - feature(target, "root_linear_velocity_world", tgt_vel[:3]))),
        "root_angular_velocity": float(np.linalg.norm(
            feature(source, "root_angular_velocity", src_vel[3:6])
            - feature(target, "root_angular_velocity", tgt_vel[3:6]))),
        "foot_contact": float(any(a != b for a, b in zip(contact(source, source_frame),
                                                          contact(target, target_frame))
                                  if a is not None and b is not None)),
    }
    return {
        "source_frame": source_frame, "target_frame": target_frame,
        "components": values,
        "total_cost": float(sum(WEIGHTS[k] * v for k, v in values.items())),
        "failed_thresholds": [k for k, v in values.items() if v > THRESHOLDS[k]],
    }


def a7(data, rows_a5):
    costs = {}
    missing_tasks = []
    for task_id, task in data.tasks.items():
        assets = data.task_boundaries(task_id)
        if assets is None:
            missing_tasks.append(task_id)
            continue
        for k in range(1, len(assets)):
            costs[(task_id, k)] = components(data, data.skill(assets[k - 1]), data.skill(assets[k]))
    cost_values = np.array([costs[key]["total_cost"] for key in costs for _ in SEEDS])
    edges = np.quantile(cost_values, [0.25, 0.50, 0.75])

    def bin_of(cost):
        return int(np.digitize(cost, edges, right=False))

    planned_per_bin = Counter()
    for key in costs:
        planned_per_bin[bin_of(costs[key]["total_cost"])] += len(SEEDS)

    attempts_by_method = {method: Counter() for method in METHODS}
    falls_by_method = {method: Counter() for method in METHODS}
    episodes_by_method = Counter()
    for path in glob.glob(str(data.dir / "episodes/transition/*/episode.json")):
        episode = load(path)
        method = episode.get("method")
        if method not in attempts_by_method:
            continue
        episodes_by_method[method] += 1
        ep = Path(path).parent
        if not (ep / "telemetry/sequence_trace.npz").exists():
            continue
        ft = fall_time(ep)
        for boundary in episode.get("boundaries") or []:
            if boundary.get("boundary_time") is None:
                continue
            key = (episode["sequence_id"], int(boundary["boundary_id"]))
            if key not in costs:
                continue
            index = bin_of(costs[key]["total_cost"])
            attempts_by_method[method][index] += 1
            if ft is not None and boundary["boundary_time"] < ft <= boundary["boundary_time"] + 2.0:
                falls_by_method[method][index] += 1
    method_rows = {}
    for method in METHODS:
        attempts = attempts_by_method[method]
        falls = falls_by_method[method]
        method_rows[method] = {
            "episodes": episodes_by_method[method],
            "attempts": int(sum(attempts.values())),
            "bins": {str(b + 1): {
                "attempts": int(attempts[b]), "falls_within_2s": int(falls[b]),
                "fall_rate_percent": 100.0 * falls[b] / attempts[b] if attempts[b] else None,
                "planned_instances": int(planned_per_bin[b]),
                "fall_rate_over_planned_percent": 100.0 * falls[b] / planned_per_bin[b]
                if planned_per_bin[b] else None,
            } for b in range(4)},
        }
    quartile_rows = []
    for b in range(4):
        unique = sum(1 for key in costs if bin_of(costs[key]["total_cost"]) == b)
        quartile_rows.append({"quartile": b + 1,
                              "unique_boundaries": unique,
                              "planned_instances": int(planned_per_bin[b]),
                              "cost_min": float(np.min([costs[k]["total_cost"] for k in costs
                                                        if bin_of(costs[k]["total_cost"]) == b]))
                              if unique else None,
                              "cost_max": float(np.max([costs[k]["total_cost"] for k in costs
                                                        if bin_of(costs[k]["total_cost"]) == b]))
                              if unique else None})
    return {
        "scope": "F15/F16 weighted cost between adjacent skill nominal endpoints",
        "samples": {"tasks": len(data.tasks), "tasks_without_asset": len(missing_tasks),
                    "unique_boundaries": len(costs), "boundary_instances": len(cost_values),
                    "seeds": SEEDS},
        "weights": WEIGHTS, "thresholds": THRESHOLDS,
        "quartile_edges": [float(x) for x in edges],
        "quartiles": quartile_rows,
        "cost_stats": p50_p90([costs[k]["total_cost"] for k in costs]),
        "methods": method_rows,
        "tasks_without_asset_ids": missing_tasks,
        "notes": [
            "Nominal source frame = default_end_frame-1 (or exit_window_end-1); nominal target frame = default_start_frame (0).",
            "F15 components replicate execution_runtime/transition/planner.py exactly.",
            "Quartile edges are computed over costable boundary instances; the 12 tasks without "
            "frozen assets are excluded and reported.",
            "Primary rate uses attempted boundaries; the planned-denominator rate treats unreached "
            "boundaries as no fall.",
        ],
    }


def a8(data, rows):
    values = []
    by_branch = defaultdict(list)
    missing = 0
    for path in glob.glob(str(data.dir / "episodes/adaptive/*/episode.json")):
        episode = load(path)
        for attempt in episode.get("attempts") or []:
            value = (attempt.get("diagnostics") or {}).get("retrieval_wall_s")
            if value is None:
                missing += 1
                continue
            values.append(float(value))
            by_branch[BRANCH.get(attempt["reason"], "other")].append(float(value))
    cpu = {}
    for line in Path("/proc/cpuinfo").read_text().splitlines():
        if line.startswith("model name"):
            cpu["model"] = line.split(":", 1)[1].strip()
            break
    cpu["logical_cpus"] = len(re.findall(r"^processor", Path("/proc/cpuinfo").read_text(), re.M))
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=10)
        gpus = [line.strip() for line in gpu.stdout.splitlines() if line.strip()]
    except Exception:
        gpus = []
    timings = Counter()
    for path in glob.glob(str(data.dir / "episodes/adaptive/*/runtime/trial_*/segment_*/result.json")):
        result = load(path)
        timings["segments"] += 1
        if result.get("timing") is None:
            timings["timing_null"] += 1
    return {
        "scope": "recorded wall time only; no simulation started",
        "retrieval_wall_s": {
            "n": len(values), "stats": p50_p90(values),
            "by_branch": {k: p50_p90(v) for k, v in by_branch.items()},
            "missing_attempts": missing,
            "what": "bridge-retrieval wall time recorded per attempt; the 403 direct matches do not run retrieval",
        },
        "boundary_search_wall_s": {"status": "not recorded", "reason": "direct_match diagnostics contain no timing field"},
        "bridge_search_wall_s": {"status": "partially recorded",
                                 "reason": "retrieval_wall_s is the bridge retrieval stage; validation/scoring time is not separated"},
        "reference_construction_wall_s": {"status": "not recorded"},
        "allocation_wall_s": {"status": "not recorded",
                              "reason": "assignments.json and tracker_plan.json contain no timing; parallel_assignment logs are empty"},
        "segment_timing_fields": dict(timings),
        "hardware": {"cpu": cpu, "gpus": gpus,
                     "frozen_harness_device": "cpu (outputs/outline_prepared_20261102_v4/harness.yaml)"},
        "notes": ["Mean and p95 of retrieval_wall_s are the only recorded planning timings.",
                  "All other requested components are N/A, not zero."],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--only", nargs="*", choices=["A5", "A6", "A7", "A8"], default=["A5", "A6", "A7", "A8"])
    args = parser.parse_args()
    data = TransitionData(args.data_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, timing = adaptive_rows(data)
    payloads = {}
    if "A5" in args.only:
        payloads["A5"] = a5(data, rows)
    if "A6" in args.only:
        payloads["A6"] = a6(rows)
    if "A7" in args.only:
        payloads["A7"] = a7(data, rows)
    if "A8" in args.only:
        payload = a8(data, rows)
        payload["segment_timing_fields"] = timing
        payloads["A8"] = payload
    for name, payload in payloads.items():
        payload["provenance"] = {
            "script": str(Path(__file__).relative_to(ROOT)),
            "data_dir": str(args.data_dir),
            "adaptive_logs": str(args.data_dir / "episodes/adaptive"),
            "transition_logs": str(args.data_dir / "episodes/transition"),
            "telemetry": str(args.data_dir / "episodes/*/*/telemetry/sequence_trace.npz"),
        }
        write(args.out_dir / f"{name}.json", payload)
        print(f"wrote {args.out_dir / (name + '.json')}")


if __name__ == "__main__":
    main()
