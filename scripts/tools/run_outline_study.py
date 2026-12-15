"""Frozen experiments 1/2/3 from the November outline; no Appendix.

Provenance note: this driver produced the v4 (GMT-inclusive) run
``outline_prepared_20261102_v4``. Its ``assign()`` froze group assignments with
the then-mainline ``sequence_risk_aware`` router (switching disabled), which the
manifest records verbatim. The paper's CHOREO row is the later 8-tracker v3 run
``outline_transition_nogmt_20261105_v3``, whose per-instruction assignment is
Eq. (2) (pooled success -> mean MPJPE -> velocity -> id). That rule is now the
runtime default (``tracker_routing.mode: evidence_lexicographic``) and is
re-derived and checked against the frozen v3 group 0 by
``scripts/tools/reproduce_eq2_assignment.py``. v4 fixed-tracker validation
episodes remain an input to the v3 evidence.

Algorithms live in the normal Runtime. This file owns snapshots, jobs and logs.
Every job gets an isolated process; prior episode records are never overwritten.
"""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from datetime import datetime
import fcntl
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import time
import traceback
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import numpy as np
import yaml

from execution_runtime.validation.assignment_metrics import stable_seed
from scripts.tools.preflight_experimental_outline import digest, load_sequences, METHODS


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def prepare(out, audit, decisions):
    from task_plan.skill_registry import SkillRegistry
    from source_adapter.skill import SkillLibraryAdapter
    from execution_runtime.canonical import CanonicalReference
    from execution_runtime.tracker.registry import reference_fingerprint
    from execution_runtime.orchestrator import HarnessOrchestrator
    if out.exists() and any(out.iterdir()):
        raise ValueError("Preparation requires a new directory")
    out.mkdir(parents=True)
    approved, checked = load(decisions), load(audit / "preflight.json")
    if not approved.get("gmt_native_23dof_isolated_simulation"):
        raise ValueError("This run requires the user's explicit native GMT decision")
    tasks, hashes = load_sequences(ROOT)
    scope = {a["asset_id"]: a for a in load(audit / "asset_hash_audit.json")}
    resolution = load(audit / "action_asset_resolution.json")
    valid = {a: r for a, r in resolution.items() if r.get("status") == "available" and r.get("in_frozen_asset_scope")
             and r.get("frozen_snapshot_verified") and r.get("runtime_matches_frozen_snapshot")}
    registry_data = yaml.safe_load((ROOT / "configs/skills.yaml").read_text())
    for raw in registry_data["skills"].values():
        for source in raw.get("sources", []):
            asset = scope.get(source.get("asset_id"))
            if asset and asset["verified"]:
                source["skills_root"] = str(Path(asset["directory"]).parent)
    (out / "skills.yaml").write_text(yaml.safe_dump(registry_data, sort_keys=False))
    config = yaml.safe_load((ROOT / "configs/harness.yaml").read_text())
    config["gmt"]["device"] = "cpu"
    config["trackers"].pop("required_joint_dimension", None)  # User-authorized isolated experiment, native GMT stays 23/23.
    default_tracker = "gmt_g1" if "gmt_g1" in checked["trackers"] else checked["trackers"][0]
    config["trackers"].update(default_tracker_id=default_tracker, enabled_tracker_ids=checked["trackers"],
                               profiles_dir=str(out / "profiles"), compatibility_matrix=str(out / "original_matrix.json"))
    config["tracker_routing"].update(evidence_overlays=[], max_switches_per_sequence=0,
        validated_handoff_routes=[], freeze_validation_db=True, autonomous=True, mode="sequence_risk_aware")
    config["runtime"].update(save_reference_frames=True, stop_on_failure=True)
    config["execution_monitor"]["recovery"]["executable"] = False
    config["fall_detection"].update(enabled=True, min_root_height=.20, max_body_tilt=120., consecutive_frames=5)
    config["asset_selection"] = {"strategy": "priority"}
    (out / "profiles").mkdir()
    for tracker in checked["trackers"]:
        profile = yaml.safe_load((ROOT / f"configs/trackers/{tracker}.yaml").read_text())
        if tracker == "from_w1_g1":
            profile["status"] = "supported"  # Local evaluation eligibility only; production profile is untouched.
        (out / "profiles" / f"{tracker}.yaml").write_text(yaml.safe_dump(profile, sort_keys=False))
    shutil.copyfile(ROOT / "assets/trackers/compatibility_matrix.json", out / "original_matrix.json")
    transition = yaml.safe_load((ROOT / "configs/transitions.yaml").read_text())
    transition["default"] = {"mode": "interpolation", "num_frames": 24, "interpolation_mode": "hermite",
                             "reason": "explicit_generic_runtime_default"}
    (out / "transitions.yaml").write_text(yaml.safe_dump(transition, sort_keys=False))
    registry = SkillRegistry.from_yaml(out / "skills.yaml")
    adapter = SkillLibraryAdapter(config["skill"]["library_root"], registry, joint_order="g1_29")
    assets = {}
    for action, record in valid.items():
        motion = adapter.load_skill(action)
        if motion.asset_id != record["asset_id"]:
            raise ValueError(f"Asset mapping changed: {action}")
        reference = CanonicalReference(fps=motion.fps, root_pos=motion.root_pos, root_rot=motion.root_rot,
                                        dof_pos=motion.dof_pos, dof_order=motion.dof_order)
        assets[action] = {"asset_id": motion.asset_id, "fingerprint": reference_fingerprint(reference),
                          "frames": motion.num_frames, "fps": motion.fps, "roles": record["roles"],
                          "directory": scope[motion.asset_id]["directory"]}
    bridge_candidates = [a for a, r in valid.items() if "bridge" in r["roles"]]
    config["transition_planner"]["transition_library"] = bridge_candidates
    harness = HarnessOrchestrator(None, registry, None, None, config)
    try:
        bridge_candidates = [a for a in bridge_candidates if harness.transition_planner._validated_motion(a) is not None]
        windows = {a: {side: list(harness.transition_planner._window(adapter.load_skill(a), side))
                       for side in ("entry", "exit")} for a in bridge_candidates}
    finally:
        harness.close()
    config["transition_planner"]["transition_library"] = bridge_candidates
    (out / "harness.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    for task in tasks:
        task["missing_actions"] = [a for a in task["actions"] if a not in assets]
    write(out / "tasks.json", tasks)
    write(out / "assets.json", assets)
    write(out / "decisions.json", approved)
    unique_assets = {a["asset_id"] for a in assets.values()}
    for directory in ("execution_runtime", "source_adapter", "task_plan"):
        for path in (ROOT / directory).rglob("*.py"):
            hashes[str(path)] = digest(path)
    for path in [Path(__file__), ROOT / "scripts/tools/preflight_experimental_outline.py",
                 ROOT / "scripts/tools/report_outline_study.py", ROOT / "scripts/tools/run_frozen_outline.py",
                 ROOT / "scripts/tools/run_frozen_assignment.py"]:
        hashes[str(path)] = digest(path)
    for path in out.rglob("*"):
        if path.is_file():
            hashes[str(path)] = digest(path)
    for tracker in checked["trackers"]:
        profile = yaml.safe_load((out / "profiles" / f"{tracker}.yaml").read_text())
        for field in ("checkpoint", "secondary_checkpoint", "robot_model"):
            if profile.get(field):
                hashes[str((ROOT / profile[field]).resolve())] = digest(ROOT / profile[field])
    for asset in assets.values():
        for row in scope[asset["asset_id"]]["files"]:
            if digest(row["file"]) != row["expected"]:
                raise ValueError(f"Frozen asset drift: {row['file']}")
            hashes[row["file"]] = row["expected"]
    for source, expected in list(hashes.items()):
        path = ROOT / source
        if path.suffix == ".py" and path.is_relative_to(ROOT):
            dest = out / "source_snapshot" / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, dest)
            if digest(dest) != expected:
                raise ValueError(f"Source changed during snapshot: {source}")
    manifest = {"protocol": "outline_20261102_v1", "scope": "experiments 1/2/3 in simulation; no Appendix",
        "run_id": out.name, "created_at": now(), "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "trackers": checked["trackers"], "test_seeds": approved["test_seeds"], "validation_seed": approved["validation_seed"],
        "validation_groups": 10, "validation_budget": 3, "validation_assets": len(unique_assets),
        "planned_validation_rollouts": len(unique_assets)*9*10*3,
        "planned_experiment1_rollouts": 20000, "planned_experiment3_rollouts": 10000,
        "planned_transition_boundaries_per_method": 7000, "threshold_m": .3, "threshold_independently_calibrated": False,
        "episode_timeout_s": 600, "boundary_half_window_s": .2, "bridge_candidates": bridge_candidates,
        "bridge_windows": windows, "assignment_scope": "one fixed Tracker per complete sequence; group 0 for execution",
        "assignment_rule": "current mainline sequence_risk_aware; independent offline per-asset validation only",  # v4 historical; paper v3 uses Eq. (2)
        "tracker_admission_rule": "execution_success_without_slip_or_joint_limit_gates",
        "initial_velocity_impulse_mps": .03, "native_control_clocks": "native aligned reference/execution; TWIST2 100Hz, others 50Hz",
        "native_gmt": "official 23-DOF model/controller; no claimed wrist control; user-approved isolation",
        "from_w1": "official H-ACT component; run-local evaluation eligibility, no production promotion",
        "bootstrap_seed": 20261022, "bootstrap_iterations": 2000, "randomization_iterations": 10000,
        "statistics": "paired sequence-clustered bootstrap stratified by length; sign randomization; Holm across four contrasts",
        "metric_aggregation": "episode means, boundary means within episode; observed prefixes only; reference dq by per-segment finite differences",
        "planned_frames_scope": "sum of native expected steps in segments actually started; unreached adaptive segment lengths unavailable",
        "minimum_start_disk_gib": math.ceil(load(audit.parent / "resource_budget.json")["estimated_gib"]*1.2+10),
        "hashes": hashes}
    write(out / "manifest.json", manifest)
    (out / "worktree.patch").write_text(subprocess.check_output(["git", "diff", "--binary"], text=True))
    (out / "worktree_status.txt").write_text(subprocess.check_output(["git", "status", "--short"], text=True))
    print(json.dumps({k: v for k, v in manifest.items() if k != "hashes"}, indent=2))


def jobs(out, phase):
    m, tasks, assets = load(out / "manifest.json"), load(out / "tasks.json"), load(out / "assets.json")
    if phase == "validation":
        by_asset = {}
        for action, asset in sorted(assets.items()):
            by_asset.setdefault(asset["asset_id"], action)
        for group, asset, tracker, repeat in itertools.product(range(10), sorted(by_asset), m["trackers"], range(3)):
            yield {"phase": phase, "sequence_id": asset, "actions": [by_asset[asset]], "asset_id": asset,
                   "method": f"fixed:{tracker}", "tracker": tracker, "group": group, "repeat": repeat,
                   "seed": stable_seed(m["validation_seed"], group, repeat) % 2**31, "transition_method": "choreo"}
        return
    if phase in {"smoke", "smoke_validation", "smoke_transition"}:
        if phase == "smoke_transition":
            tracker = "gmt_g1" if "gmt_g1" in m["trackers"] else m["trackers"][0]
            for method in METHODS:
                yield {**tasks[0], "phase": phase, "sequence_id": tasks[0]["task_id"], "method": method,
                       "tracker": tracker, "seed": m["test_seeds"][0], "transition_method": method}
            return
        for tracker in m["trackers"]:
            task = tasks[0]
            if phase == "smoke_validation":
                first = sorted(assets)[0]
                task = {"task_id": assets[first]["asset_id"], "actions": [first], "missing_actions": []}
            yield {**task, "phase": phase, "sequence_id": task["task_id"], "method": f"fixed:{tracker}",
                   "tracker": tracker, "seed": m["test_seeds"][0] if phase == "smoke" else stable_seed(m["validation_seed"], 0, 0) % 2**31,
                   "transition_method": "choreo"}
        return
    assignments = load(out / "assignments.json")["groups"][0] if phase in {"adaptive", "transition"} else {}
    methods = [f"fixed:{t}" for t in m["trackers"]] if phase == "fixed" else ["choreo"] if phase == "adaptive" else METHODS
    for task, seed, method in itertools.product(tasks, m["test_seeds"], methods):
        tracker = method.split(":", 1)[1] if phase == "fixed" else assignments[task["task_id"]]["tracker"]
        yield {**task, "phase": phase, "sequence_id": task["task_id"], "method": method, "tracker": tracker,
               "seed": seed, "transition_method": method if phase == "transition" else "choreo"}


def key(job):
    return f"{job['phase']}|{job['method']}|{job['sequence_id']}|{job['seed']}"


def episode(out, job, directory):
    from execution_runtime.orchestrator import HarnessOrchestrator
    from execution_runtime.tracker.registry import configure_tracker_selection
    from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
    from execution_runtime.transition.registry import TransitionRegistry
    from execution_runtime.transition.baselines import BaselineTransitionPlanner
    from execution_runtime.validation.sequence_execution import SequenceCapture
    from task_plan.skill_plan import SkillPlan, SkillPlanItem
    from task_plan.skill_registry import SkillRegistry
    m, assets = load(out / "manifest.json"), load(out / "assets.json")
    row = {**job, "trial_key": key(job), "experiment_id": {"fixed":"experiment1", "adaptive":"experiment1", "transition":"experiment3"}.get(job["phase"], job["phase"]),
           "run_id": m["run_id"], "status": "completed", "success": False, "completed": False, "fall": False,
           "timeout": False, "reject": False, "failure_category": None, "start_time": now(), "commit_sha": m["commit"],
           "assigned_tracker": job["tracker"], "metrics": {}, "scope": "debug / not benchmark" if job["phase"].startswith("smoke") else m["scope"],
           "boundaries": [{"boundary_id": i, "planned": True, "reached": False, "attempted": False,
                            "transition_success": False, "reject": False, "transition_failure_reason": "not_reached"}
                           for i in range(1, len(job["actions"]))]}
    started, harness, capture = time.monotonic(), None, None
    try:
        if any(a not in assets for a in job["actions"]):
            row.update(status="blocked", failure_category="resource", failure_reason="action_has_no_asset_in_frozen_3102_scope")
            return row
        if job["tracker"] is None:
            row.update(status="blocked", failure_category="assignment_reject", reject=True,
                       failure_reason="no_common_tracker_with_independent_validation_evidence")
            return row
        random.seed(job["seed"])
        np.random.seed(job["seed"])
        import torch
        torch.manual_seed(job["seed"])
        torch.set_num_threads(1)
        config = configure_tracker_selection(yaml.safe_load((out / "harness.yaml").read_text()), job["tracker"])
        config["runtime"]["output_root"] = str(directory / "runtime")
        if job["transition_method"] != "choreo":
            config["matching"]["mode"] = "pose_search" if job["transition_method"] == "motion_matching" else "static"
        write(directory / "effective_config.json", config)
        row["config_hash"] = digest(directory / "effective_config.json")
        runner = GMTTrackingRunner(gmt_root=ROOT, robot="g1", device="cpu",
            model_path=ROOT/config["gmt"]["model_path"], policy_path=ROOT/config["gmt"]["policy_path"],
            fall_config=config["fall_detection"], render=False) if job["tracker"] == "gmt_g1" else None
        harness = HarnessOrchestrator(runner, SkillRegistry.from_yaml(out / "skills.yaml"),
            TransitionRegistry.from_yaml(out / "transitions.yaml"), None, config)
        if job["transition_method"] != "choreo":
            harness.transition_planner = BaselineTransitionPlanner(job["transition_method"], harness.skill_adapter,
                m["bridge_candidates"], windows=m["bridge_windows"])
        capture = SequenceCapture(harness, directory / "telemetry", ROOT, job["seed"], m["initial_velocity_impulse_mps"])
        results = harness.execute(SkillPlan(key(job), [SkillPlanItem(skill=a) for a in job["actions"]]))
        for result in results:
            if result.segment_type == "skill" and result.asset_id != assets[result.skill_name]["asset_id"]:
                raise RuntimeError("Runtime executed an asset outside the frozen mapping")
    except Exception as exc:
        row.update(status="error", failure_category="resource" if isinstance(exc, FileNotFoundError) else "runtime",
                   failure_reason=f"{type(exc).__name__}: {exc}")
        (directory / "exception.txt").write_text(traceback.format_exc())
    finally:
        if capture is not None:
            try:
                evaluated = capture.evaluate(job["actions"], threshold_m=m["threshold_m"], half_window_s=m["boundary_half_window_s"])
                if row["status"] == "error":
                    evaluated["success"] = False
                row.update(evaluated)
                row["reject"] = row["reject"] or any(b["reject"] for b in row["boundaries"])
                if not row["success"] and row["failure_category"] is None:
                    row["failure_category"] = "physical" if row["fall"] else "transition_or_tracking"
                if any(t != job["tracker"] for t in row["executed_trackers"]):
                    raise RuntimeError("Tracker changed within a complete sequence")
                attempts = [a for s in row["segments"] for a in (s.get("diagnostics", {}).get("tracker_report", {}).get("attempts") or [])]
                errors = [a.get("failure_class") for a in attempts if a.get("failure_class") in {"resource", "runtime"}]
                if errors:
                    row.update(success=False, status="error", failure_category=errors[0])
                for field in ("foot_slip_mean_mps", "joint_limit_violation_frame_ratio", "tracking_error_mean"):
                    values = [a[field] for a in attempts if a.get(field) is not None]
                    row[field] = float(np.mean(values)) if values else None
                row["selection_metrics"] = {"mpjpe_m": row["metrics"].get("sequence_mpjpe_m"),
                                             "velocity_error_mps": row["metrics"].get("sequence_velocity_error_m_s")}
            except Exception as exc:
                row.update(success=False, status="error", failure_category="runtime", metric_error=f"{type(exc).__name__}: {exc}")
                (directory / "metric_exception.txt").write_text(traceback.format_exc())
        if harness is not None:
            harness.close()
        row.update(end_time=now(), duration=time.monotonic()-started,
                   observed_frames=row["metrics"].get("observed_frames", 0),
                   planned_frames=row["metrics"].get("planned_frames"), config_hash=row.get("config_hash", digest(out / "harness.yaml")))
        write(directory / "episode.json", row)
    return row


def verify(out):
    for path, expected in load(out / "manifest.json")["hashes"].items():
        if digest(ROOT / path) != expected:
            raise ValueError(f"Frozen input changed: {path}; preserve results and prepare a new version")


def record_progress(out, phase):
    """Update the requested ledgers without replacing any historical run entry."""
    summary = load(out / "results/results.json")
    m = load(out / "manifest.json")
    phases = set(summary["phase_counts"])
    planned = ((m["planned_validation_rollouts"] if "validation" in phases else 0)
               + (m["planned_experiment1_rollouts"] if phases & {"fixed", "adaptive"} else 0)
               + (m["planned_experiment3_rollouts"] if "transition" in phases else 0))
    record = {"updated_at": now(), "phase": phase, "run_id": out.name,
              "formal_record_count": summary["formal_record_count"], "formal_planned": planned,
              "phase_counts": summary["phase_counts"], "results": str(out / "results/results_summary.md"),
              "resources": "CPU one worker, one inference thread; frozen models; no Appendix",
              "next_phase": "continue immutable planned matrix; resource/runtime failures remain recorded"}
    folder = ROOT / "experiments/main_table"
    with (folder / ".progress_update.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = folder / "progress.json"
        payload = load(path)
        entry = "outline_runtime_"+out.name
        previous = payload.get(entry, {})
        payload[entry] = record
        write(path, payload)
        if previous.get("phase") != phase:
            with (folder / "progress.md").open("a") as stream:
                stream.write(f"\n\n## {now()} — {out.name}: {phase}\n\n"
                             f"正式记录 {record['formal_record_count']}/{record['formal_planned']}；阶段计数 {record['phase_counts']}。"
                             f"结果由逐episode记录生成：`{record['results']}`。CPU单worker、线程1，模型冻结；不含Appendix。\n")


def run(out, phase, shards, shard, limit):
    verify(out)
    if not phase.startswith("smoke"):
        readiness = load(out / "readiness.json") if (out / "readiness.json").exists() else {}
        if readiness.get("verified") is not True or readiness.get("manifest_sha256") != digest(out / "manifest.json"):
            raise ValueError("Formal/validation execution requires reviewed software and native smoke evidence bound to this manifest")
        already_written = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())/2**30
        remaining_budget = max(10, load(out / "manifest.json")["minimum_start_disk_gib"]-already_written)
        if limit is None and shutil.disk_usage(out).free/2**30 < remaining_budget:
            raise RuntimeError("Insufficient space for the measured full run; provide the larger output volume before bulk execution")
    worker = out / "workers" / f"{phase}_{shard:03d}"
    worker.mkdir(parents=True, exist_ok=True)
    with (worker / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        count = 0
        for index, job in enumerate(jobs(out, phase)):
            if index % shards != shard:
                continue
            directory = out / "episodes" / phase / hashlib.sha256(key(job).encode()).hexdigest()[:24]
            if (directory / "episode.json").exists():
                if load(directory / "episode.json")["status"] == "error":
                    raise RuntimeError(f"Unresolved recorded infrastructure failure: {directory}")
                continue
            if shutil.disk_usage(out).free < 10 * 2**30:
                raise RuntimeError("Disk below 10 GiB; preserve all evidence and stop this worker")
            directory.mkdir(parents=True, exist_ok=True)
            write(directory / "job.json", job)
            argv = [sys.executable, str(ROOT / "scripts/tools/run_frozen_outline.py"), "episode", "--output-dir", str(out), "--job-dir", str(directory)]
            write(directory / "command.json", {"argv": argv, "started_at": now()})
            wall_started = time.monotonic()
            env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                       CUDA_VISIBLE_DEVICES="", HUMASKILL_RECORD="0", HUMASKILL_RENDER="0", CHOREO_TRACKER_INFERENCE_THREADS="1")
            with (directory / "stdout.log").open("w") as stdout, (directory / "stderr.log").open("w") as stderr:
                process = subprocess.Popen(argv, cwd=ROOT, env=env, stdout=stdout, stderr=stderr, start_new_session=True)
                try:
                    rc = process.wait(timeout=600)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGTERM)
                    try:
                        rc = process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        rc = process.wait()
                    write(directory / "timeout.json", {"trial_key": key(job), "timeout": True, "time": now()})
            if not (directory / "episode.json").exists():
                # A crashed process has no invented physical observations.
                write(directory / "episode.json", {**job, "trial_key": key(job), "success": False, "status": "error",
                    "failure_category": "timeout" if (directory / "timeout.json").exists() else "runtime",
                    "returncode": rc, "observed_frames": None, "metrics": {}, "scope": "incomplete worker prefix; inspect telemetry"})
            row = load(directory / "episode.json")
            write(directory / "process_result.json", {"returncode": rc, "wall_duration_s": time.monotonic()-wall_started, "finished_at": now()})
            with (worker / "raw_episodes.jsonl").open("a") as raw:
                raw.write(json.dumps(row, allow_nan=False)+"\n")
                raw.flush()
                os.fsync(raw.fileno())
            count += 1
            write(worker / "status.json", {"phase": phase, "shards": shards, "shard": shard, "completed_this_invocation": count,
                                           "last_trial_key": key(job), "last_status": row["status"], "updated_at": now()})
            print(json.dumps({"trial_key": key(job), "status": row["status"], "success": row["success"], "duration": row.get("duration")}), flush=True)
            if row["status"] == "error":
                raise RuntimeError(f"Infrastructure/metric error recorded; fix under a new version: {directory}")
            if count % 100 == 0:
                subprocess.run([sys.executable, str(ROOT / "scripts/tools/report_outline_study.py"), "--output-dir", str(out)], check=True)
                record_progress(out, phase)
            if limit and count >= limit:
                break
        subprocess.run([sys.executable, str(ROOT / "scripts/tools/report_outline_study.py"), "--output-dir", str(out)], check=True)
        if not phase.startswith("smoke"):
            record_progress(out, phase)


def assign(out):
    from execution_runtime.tracker.registry import _action_category, TrackerRegistry
    from execution_runtime.tracker.assignment import summarize_skill_validation
    from execution_runtime.orchestrator import HarnessOrchestrator
    from task_plan.skill_registry import SkillRegistry
    from task_plan.skill_plan import SkillPlan, SkillPlanItem
    if (out / "assignments.json").exists():
        raise ValueError("Assignments are already frozen")
    verify(out)
    m, assets, tasks = load(out / "manifest.json"), load(out / "assets.json"), load(out / "tasks.json")
    rows = {r["trial_key"]: r for p in (out / "episodes/validation").glob("*/episode.json") for r in [load(p)]}
    planned = list(jobs(out, "validation"))
    if any(key(j) not in rows or rows[key(j)]["status"] != "completed" for j in planned):
        raise ValueError("Independent validation incomplete or has infrastructure failures; cannot freeze assignment")
    registry = TrackerRegistry.from_directory(out / "profiles")
    groups = []
    for group in range(10):
        matrix = {"schema_version": 1, "skills": {}}
        for action, asset in assets.items():
            if asset["asset_id"] in matrix["skills"]:
                continue
            records = {}
            for tracker in m["trackers"]:
                subset = [rows[key(j)] for j in planned if j["group"] == group and j["asset_id"] == asset["asset_id"] and j["tracker"] == tracker]
                records[tracker] = {**summarize_skill_validation(subset), "checkpoint_sha256": registry.get(tracker).checkpoint_sha256}
                for field in ("tracking_error_mean", "foot_slip_mean_mps", "joint_limit_violation_frame_ratio"):
                    values = [r[field] for r in subset if r.get(field) is not None]
                    records[tracker][field] = float(np.mean(values)) if values else None
            matrix["skills"][asset["asset_id"]] = {"action_id": action, "category": _action_category(action),
                "skill_fingerprint": asset["fingerprint"], "trackers": records}
        path = out / "matrices" / f"group_{group}.json"
        write(path, matrix)
        config = yaml.safe_load((out / "harness.yaml").read_text())
        config["trackers"]["compatibility_matrix"] = str(path)
        harness = HarnessOrchestrator(None, SkillRegistry.from_yaml(out / "skills.yaml"), None, None, config)
        choices = {}
        try:
            for task in tasks:
                try:
                    if task["missing_actions"]:
                        raise ValueError("out_of_scope_action")
                    directory = out / "assignment_plans" / str(group) / task["task_id"]
                    directory.mkdir(parents=True, exist_ok=True)
                    harness._prepare_tracker_sequence_plan(SkillPlan(task["task_id"], [SkillPlanItem(skill=a) for a in task["actions"]]), directory)
                    path = harness.tracker_sequence_plan["planned_tracker_path"]
                    if len(path) != len(task["actions"]) or len(set(path)) != 1:
                        raise ValueError("Assignment failed the single Tracker per sequence contract")
                    choices[task["task_id"]] = {"tracker": path[0], "status": "assigned"}
                except (ValueError, RuntimeError) as exc:
                    choices[task["task_id"]] = {"tracker": None, "status": "reject", "reason": str(exc)}
        finally:
            harness.close()
        groups.append(choices)
    write(out / "assignments.json", {"groups": groups, "test_outcomes_used": 0, "created_at": now(),
        "validation_rollouts": len(rows), "validation_episode_seconds": sum(r["duration"] for r in rows.values())})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["prepare", "run", "episode", "assign", "pipeline"])
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--decisions", type=Path)
    parser.add_argument("--job-dir", type=Path)
    parser.add_argument("--phase", choices=["smoke", "smoke_validation", "smoke_transition", "validation", "fixed", "adaptive", "transition"], default="smoke")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if not 0 <= args.shard < args.shards:
        parser.error("Invalid shard")
    if args.mode == "prepare":
        prepare(out, args.audit_dir.resolve(), args.decisions.resolve())
    elif args.mode == "episode":
        episode(out, load(args.job_dir / "job.json"), args.job_dir)
    elif args.mode == "assign":
        assign(out)
    elif args.mode == "pipeline":
        # Independent validation precedes assignment; fixed test outcomes never feed selection.
        run(out, "validation", 1, 0, None)
        if not (out / "assignments.json").exists():
            assign(out)
        for phase in ("fixed", "adaptive", "transition"):
            run(out, phase, 1, 0, None)
            subprocess.run([sys.executable, str(ROOT / "scripts/tools/report_outline_study.py"), "--output-dir", str(out)], check=True)
    else:
        run(out, args.phase, args.shards, args.shard, args.limit)


if __name__ == "__main__":
    main()
