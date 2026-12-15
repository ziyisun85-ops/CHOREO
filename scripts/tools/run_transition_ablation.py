"""Part B transition ablations (B1/B2/B3) on the frozen 20261102 resources.

The frozen run itself is never modified.  Each variant gets a copy of the
frozen registry/manifest inputs plus a variant-specific harness.yaml.  Every
trial runs in its own process against the *current* runtime code.

Commands:
  prepare    build variant directories under a new run root
  run        execute one variant shard (subprocess workers)
  episode    execute one job (internal)
  estimate   estimate full-run wall time from recorded smoke trials
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import statistics
import subprocess
import sys
import time
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

FROZEN = ROOT / "outputs/outline_prepared_20261102_v4"
DEFAULT_ROOT = ROOT / "outputs/transition_ablation_20261110_v1"
LENGTHS = (2, 3, 5, 8)
SEEDS = (11, 23, 37, 53, 71)
B2_INTENSITIES = (0.3, 0.6, 0.9)
B2_METHODS = ("choreo", "B1a", "fixed_stand_bridge", "fixed_hermite")


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def now():
    return datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def deep_update(base, override):
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = copy.deepcopy(value)
    return base


def variant_table():
    variants = {}
    for name, switch in (
        ("B1a", {"nominal_state_transition": True}),
        ("B1b", {"bridge_search_enabled": False}),
        ("B1c", {"adaptive_decision_enabled": False}),
        ("B1d", {"stand_fallback_enabled": False}),
    ):
        variants[name] = {
            "group": "B1",
            "transition_method": "choreo",
            "tracker": "assignment",
            "lengths": LENGTHS,
            "planned_per_variant": 2000,
            "overrides": {"transition_planner": switch},
        }
    for intensity in B2_INTENSITIES:
        for method in B2_METHODS:
            name = f"B2_{method}_{str(intensity).replace('.', 'p')}"
            overrides = {
                "experiment_perturbation_schedule": {
                    "enabled": True,
                    "magnitude": float(intensity),
                    "seed": 20261110,
                }
            }
            transition_method = method
            if method == "B1a":
                transition_method = "choreo"
                overrides["transition_planner"] = {
                    "nominal_state_transition": True
                }
            elif method == "choreo":
                transition_method = "choreo"
            variants[name] = {
                "group": "B2",
                "transition_method": transition_method,
                "tracker": "gmt_g1",
                "lengths": (5,),
                "planned_per_variant": 500,
                "intensity_mps": float(intensity),
                "overrides": overrides,
            }
    for method in ("direct", "fixed_stand_bridge"):
        variants[f"B3_{method}"] = {
            "group": "B3",
            "transition_method": method,
            "tracker": "holomotion_g1",
            "lengths": LENGTHS,
            "planned_per_variant": 2000,
            "overrides": {},
        }
    return variants


VARIANTS = variant_table()


def variant_dir(run_root: Path, variant: str) -> Path:
    return run_root / "variants" / variant


def prepare(run_root: Path) -> None:
    if run_root.exists() and any(run_root.iterdir()):
        raise ValueError("Preparation requires a new run root")
    run_root.mkdir(parents=True)
    base_config = load_yaml(FROZEN / "harness.yaml")
    manifest_base = load(FROZEN / "manifest.json")
    assignments = load(FROZEN / "assignments.json")["groups"][0]
    for name, spec in VARIANTS.items():
        vdir = variant_dir(run_root, name)
        vdir.mkdir(parents=True)
        for filename in ("skills.yaml", "transitions.yaml", "tasks.json", "assets.json"):
            (vdir / filename).write_bytes((FROZEN / filename).read_bytes())
        config = copy.deepcopy(base_config)
        deep_update(config, spec["overrides"])
        (vdir / "harness.yaml").write_text(
            __import__("yaml").safe_dump(config, sort_keys=False)
        )
        manifest = copy.deepcopy(manifest_base)
        manifest["run_id"] = f"{run_root.name}:{name}"
        manifest["scope"] = (
            "Part B transition ablations in simulation; frozen 20261102 resources"
        )
        write(vdir / "manifest.json", manifest)
        write(
            vdir / "variant.json",
            {
                **{k: v for k, v in spec.items() if k != "overrides"},
                "overrides": spec["overrides"],
                "planned_trials": spec["planned_per_variant"],
            },
        )
        if spec["tracker"] == "assignment":
            missing = sum(
                1
                for task in load(vdir / "tasks.json")
                if task["sequence_length"] in spec["lengths"]
                and assignments.get(task["task_id"], {}).get("tracker") is None
            )
            write(vdir / "assignment_note.json", {"unassignable_tasks": missing})
    write(
        run_root / "plan.json",
        {
            "created_at": now(),
            "frozen_run": str(FROZEN),
            "variants": {
                name: {
                    "group": spec["group"],
                    "planned_trials": spec["planned_per_variant"],
                    "tracker": spec["tracker"],
                    "lengths": list(spec["lengths"]),
                }
                for name, spec in VARIANTS.items()
            },
            "total_planned_trials": sum(
                spec["planned_per_variant"] for spec in VARIANTS.values()
            ),
        },
    )
    print(json.dumps({"run_root": str(run_root), "variants": len(VARIANTS)}))


def load_yaml(path):
    import yaml

    return yaml.safe_load(Path(path).read_text())


def task_pool(run_root: Path, variant: str, smoke: bool):
    spec = VARIANTS[variant]
    tasks = [
        task
        for task in load(FROZEN / "tasks.json")
        if task["sequence_length"] in spec["lengths"]
    ]
    tasks.sort(key=lambda task: (task["sequence_length"], task["task_id"]))
    if spec["tracker"] == "assignment":
        assignments = load(FROZEN / "assignments.json")["groups"][0]
        tasks = [
            task
            for task in tasks
            if assignments.get(task["task_id"], {}).get("tracker") is not None
        ]
    if smoke:
        # 20 smoke trials per variant: spread across the variant's lengths, or
        # take 20 tasks when the variant is single-length (B2, L=5).
        per_length = max(1, 20 // len(spec["lengths"]))
        picked = []
        for length in spec["lengths"]:
            picked.extend(
                [t for t in tasks if t["sequence_length"] == length][:per_length]
            )
        tasks = picked
    return tasks


def job_list(run_root: Path, variant: str, smoke: bool):
    spec = VARIANTS[variant]
    assignments = load(FROZEN / "assignments.json")["groups"][0]
    tasks = task_pool(run_root, variant, smoke)
    seeds = (SEEDS[0],) if smoke else SEEDS
    jobs = []
    for task in tasks:
        for seed in seeds:
            tracker = (
                assignments[task["task_id"]]["tracker"]
                if spec["tracker"] == "assignment"
                else spec["tracker"]
            )
            jobs.append(
                {
                    **task,
                    "phase": "smoke_transition" if smoke else "transition",
                    "variant": variant,
                    "sequence_id": task["task_id"],
                    "method": variant,
                    "tracker": tracker,
                    "seed": seed,
                    "transition_method": spec["transition_method"],
                }
            )
    return jobs


def job_key(job):
    return f"{job['phase']}|{job['variant']}|{job['sequence_id']}|{job['seed']}"


def _compact_row(row: dict) -> None:
    """Strip per-frame diagnostics that bulk Part B analyses do not consume."""
    for segment in row.get("segments") or []:
        diagnostics = segment.get("diagnostics") or {}
        segment["diagnostics"] = {
            key: diagnostics[key]
            for key in ("perturbation_schedule", "perturbation_event")
            if key in diagnostics
        }
    for attempt in row.get("attempts") or []:
        diagnostics = attempt.get("diagnostics") or {}
        attempt["diagnostics"] = {
            key: diagnostics[key]
            for key in (
                "selected_transitions",
                "route_selection_basis",
                "ablation_component_switches",
                "nominal_state_transition",
                "boundary_state_source",
                "reanchor_state_source",
                "transition_candidate_ids",
                "bridge_validation_rejected_candidate_ids",
            )
            if key in diagnostics
        }
    for boundary in row.get("boundaries") or []:
        boundary.pop("edges", None)


def episode(out: Path, job: dict, directory: Path, keep_traces: bool = True, compact: bool = False) -> dict:
    """One trial; identical to run_outline_study.episode except the SkillPlan
    task ID excludes the variant so paired B2 methods share one perturbation
    schedule."""
    from execution_runtime.orchestrator import HarnessOrchestrator
    from execution_runtime.tracker.registry import configure_tracker_selection
    from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
    from execution_runtime.transition.registry import TransitionRegistry
    from execution_runtime.transition.baselines import BaselineTransitionPlanner
    from execution_runtime.validation.sequence_execution import SequenceCapture
    from task_plan.skill_plan import SkillPlan, SkillPlanItem
    from task_plan.skill_registry import SkillRegistry

    m, assets = load(out / "manifest.json"), load(out / "assets.json")
    row = {
        **job,
        "trial_key": job_key(job),
        "experiment_id": "part_b",
        "run_id": m["run_id"],
        "status": "completed",
        "success": False,
        "completed": False,
        "fall": False,
        "timeout": False,
        "reject": False,
        "failure_category": None,
        "start_time": now(),
        "commit_sha": m["commit"],
        "assigned_tracker": job["tracker"],
        "metrics": {},
        "scope": (
            "debug / not benchmark"
            if job["phase"].startswith("smoke")
            else m["scope"]
        ),
        "boundaries": [
            {
                "boundary_id": i,
                "planned": True,
                "reached": False,
                "attempted": False,
                "transition_success": False,
                "reject": False,
                "transition_failure_reason": "not_reached",
            }
            for i in range(1, len(job["actions"]))
        ],
    }
    started, harness, capture = time.monotonic(), None, None
    try:
        if any(a not in assets for a in job["actions"]):
            row.update(
                status="blocked",
                failure_category="resource",
                failure_reason="action_has_no_asset_in_frozen_3102_scope",
            )
            return row
        if job["tracker"] is None:
            row.update(
                status="blocked",
                failure_category="assignment_reject",
                reject=True,
                failure_reason="no_common_tracker_with_independent_validation_evidence",
            )
            return row
        random.seed(job["seed"])
        import numpy as np

        np.random.seed(job["seed"])
        import torch

        torch.manual_seed(job["seed"])
        torch.set_num_threads(1)
        config = configure_tracker_selection(
            load_yaml(out / "harness.yaml"), job["tracker"]
        )
        config["runtime"]["output_root"] = str(directory / "runtime")
        if job["transition_method"] != "choreo":
            config["matching"]["mode"] = "static"
        write(directory / "effective_config.json", config)
        row["config_hash"] = digest(directory / "effective_config.json")
        runner = (
            GMTTrackingRunner(
                gmt_root=ROOT,
                robot="g1",
                # Opt-in per job; absent in every pre-20261112 job, so CPU stays the default.
                device=str(job.get("device") or "cpu"),
                model_path=ROOT / config["gmt"]["model_path"],
                policy_path=ROOT / config["gmt"]["policy_path"],
                fall_config=config["fall_detection"],
                render=False,
            )
            if job["tracker"] == "gmt_g1"
            else None
        )
        harness = HarnessOrchestrator(
            runner,
            SkillRegistry.from_yaml(out / "skills.yaml"),
            TransitionRegistry.from_yaml(out / "transitions.yaml"),
            None,
            config,
        )
        if job["transition_method"] != "choreo":
            harness.transition_planner = BaselineTransitionPlanner(
                job["transition_method"],
                harness.skill_adapter,
                m["bridge_candidates"],
                windows=m["bridge_windows"],
            )
        capture = SequenceCapture(
            harness,
            directory / "telemetry",
            ROOT,
            job["seed"],
            m["initial_velocity_impulse_mps"],
        )
        results = harness.execute(
            SkillPlan(
                f"{job['sequence_id']}|{job['seed']}",
                [SkillPlanItem(skill=a) for a in job["actions"]],
            )
        )
        for result in results:
            if (
                result.segment_type == "skill"
                and result.asset_id != assets[result.skill_name]["asset_id"]
            ):
                raise RuntimeError("Runtime executed an asset outside the frozen mapping")
    except Exception as exc:
        row.update(
            status="error",
            failure_category=(
                "resource" if isinstance(exc, FileNotFoundError) else "runtime"
            ),
            failure_reason=f"{type(exc).__name__}: {exc}",
        )
        (directory / "exception.txt").write_text(traceback.format_exc())
    finally:
        if capture is not None:
            try:
                import numpy as np

                evaluated = capture.evaluate(
                    job["actions"],
                    threshold_m=m["threshold_m"],
                    half_window_s=m["boundary_half_window_s"],
                )
                if row["status"] == "error":
                    evaluated["success"] = False
                row.update(evaluated)
                row["reject"] = row["reject"] or any(
                    b["reject"] for b in row["boundaries"]
                )
                if not row["success"] and row["failure_category"] is None:
                    row["failure_category"] = (
                        "physical" if row["fall"] else "transition_or_tracking"
                    )
                if any(t != job["tracker"] for t in row["executed_trackers"]):
                    raise RuntimeError("Tracker changed within a complete sequence")
                attempts = [
                    a
                    for s in row["segments"]
                    for a in (
                        (s.get("diagnostics", {}).get("tracker_report") or {}).get(
                            "attempts"
                        )
                        or []
                    )
                ]
                errors = [
                    a.get("failure_class")
                    for a in attempts
                    if a.get("failure_class") in {"resource", "runtime"}
                ]
                if errors:
                    row.update(
                        success=False, status="error", failure_category=errors[0]
                    )
                for field in (
                    "foot_slip_mean_mps",
                    "joint_limit_violation_frame_ratio",
                    "tracking_error_mean",
                ):
                    values = [a[field] for a in attempts if a.get(field) is not None]
                    row[field] = float(np.mean(values)) if values else None
                row["selection_metrics"] = {
                    "mpjpe_m": row["metrics"].get("sequence_mpjpe_m"),
                    "velocity_error_mps": row["metrics"].get(
                        "sequence_velocity_error_m_s"
                    ),
                }
            except Exception as exc:
                row.update(
                    success=False,
                    status="error",
                    failure_category="runtime",
                    metric_error=f"{type(exc).__name__}: {exc}",
                )
                (directory / "metric_exception.txt").write_text(
                    traceback.format_exc()
                )
        if harness is not None:
            harness.close()
        if not keep_traces and row.get("status") != "error":
            # The aggregate row already carries metrics, boundaries, and
            # per-segment diagnostics; drop the per-frame dumps for bulk runs.
            shutil.rmtree(directory / "telemetry", ignore_errors=True)
            shutil.rmtree(directory / "runtime", ignore_errors=True)
        if compact:
            _compact_row(row)
        row.update(
            end_time=now(),
            duration=time.monotonic() - started,
            observed_frames=row["metrics"].get("observed_frames", 0),
            planned_frames=row["metrics"].get("planned_frames"),
            config_hash=row.get("config_hash", digest(out / "harness.yaml")),
        )
        write(directory / "episode.json", row)
    return row


def episode_command(run_root: Path, job_dir: Path, keep_traces: bool = True, compact: bool = False) -> None:
    job = load(job_dir / "job.json")
    row = episode(variant_dir(run_root, job["variant"]), job, job_dir, keep_traces, compact)
    print(
        json.dumps(
            {
                "trial_key": row["trial_key"],
                "status": row["status"],
                "success": row["success"],
                "duration": row.get("duration"),
            }
        ),
        flush=True,
    )


def run(run_root: Path, variant: str, shards: int, shard: int, smoke: bool, limit, no_traces: bool = False, compact: bool = False):
    jobs = job_list(run_root, variant, smoke)
    phase = "smoke_transition" if smoke else "transition"
    worker = run_root / "workers" / f"{variant}_{phase}_{shard:03d}"
    worker.mkdir(parents=True, exist_ok=True)
    count = 0
    for index, job in enumerate(jobs):
        if index % shards != shard:
            continue
        directory = (
            run_root
            / "episodes"
            / variant
            / hashlib.sha256(job_key(job).encode()).hexdigest()[:24]
        )
        if (directory / "episode.json").exists():
            continue
        directory.mkdir(parents=True, exist_ok=True)
        write(directory / "job.json", job)
        argv = [
            sys.executable,
            str(ROOT / "scripts/tools/run_transition_ablation.py"),
            "episode",
            "--run-root",
            str(run_root),
            "--job-dir",
            str(directory),
        ]
        if no_traces:
            argv.append("--no-traces")
        if compact:
            argv.append("--compact")
        write(directory / "command.json", {"argv": argv, "started_at": now()})
        env = dict(
            os.environ,
            OMP_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            NUMEXPR_NUM_THREADS="1",
            CUDA_VISIBLE_DEVICES="",
            HUMASKILL_RECORD="0",
            HUMASKILL_RENDER="0",
            CHOREO_TRACKER_INFERENCE_THREADS="1",
        )
        wall_started = time.monotonic()
        with (directory / "stdout.log").open("w") as stdout, (
            directory / "stderr.log"
        ).open("w") as stderr:
            process = subprocess.Popen(
                argv,
                cwd=ROOT,
                env=env,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
            )
            try:
                rc = process.wait(timeout=900)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    rc = process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    rc = process.wait()
                write(
                    directory / "timeout.json",
                    {"trial_key": job_key(job), "timeout": True, "time": now()},
                )
        if not (directory / "episode.json").exists():
            write(
                directory / "episode.json",
                {
                    **job,
                    "trial_key": job_key(job),
                    "success": False,
                    "status": "error",
                    "failure_category": (
                        "timeout"
                        if (directory / "timeout.json").exists()
                        else "runtime"
                    ),
                    "returncode": rc,
                    "observed_frames": None,
                    "metrics": {},
                    "scope": "incomplete worker prefix; inspect telemetry",
                },
            )
        row = load(directory / "episode.json")
        write(
            directory / "process_result.json",
            {
                "returncode": rc,
                "wall_duration_s": time.monotonic() - wall_started,
                "finished_at": now(),
            },
        )
        with (worker / "raw_episodes.jsonl").open("a") as raw:
            raw.write(json.dumps(row, allow_nan=False) + "\n")
            raw.flush()
            os.fsync(raw.fileno())
        count += 1
        write(
            worker / "status.json",
            {
                "variant": variant,
                "phase": phase,
                "shards": shards,
                "shard": shard,
                "completed_this_invocation": count,
                "last_trial_key": job_key(job),
                "last_status": row["status"],
                "updated_at": now(),
            },
        )
        print(json.dumps({"trial_key": job_key(job), "status": row["status"], "success": row["success"], "duration": row.get("duration")}), flush=True)
        if limit and count >= limit:
            break


def estimate(run_root: Path, shards: int) -> dict:
    import statistics

    out = {}
    total_serial = 0.0
    total_wall_serial = 0.0
    for name, spec in VARIANTS.items():
        pairs = []
        for path in (run_root / "episodes" / name).glob("*/episode.json"):
            if not (path.parent / "process_result.json").exists():
                continue
            row = load(path)
            if row.get("phase") == "smoke_transition":
                pairs.append((path, row))
        rows = [row for _, row in pairs]
        durations = [
            row["duration"]
            for row in rows
            if row.get("duration") and row.get("status") not in {"blocked"}
        ]
        walls = [
            load(path.parent / "process_result.json")["wall_duration_s"]
            for path, row in pairs
            if row.get("status") not in {"blocked"}
            and (path.parent / "process_result.json").exists()
        ]
        planned = len(job_list(run_root, name, False))
        mean = statistics.mean(durations) if durations else None
        serial = mean * planned if mean is not None else None
        mean_wall = statistics.mean(walls) if walls else None
        wall_serial = mean_wall * planned if mean_wall is not None else None
        total_serial += serial or 0.0
        total_wall_serial += wall_serial or 0.0
        out[name] = {
            "smoke_trials": len(rows),
            "timed_trials": len(durations),
            "mean_duration_s": mean,
            "median_duration_s": statistics.median(durations) if durations else None,
            "mean_wall_s": mean_wall,
            "planned_trials": planned,
            "estimated_serial_hours": serial / 3600.0 if serial else None,
            "estimated_parallel_hours": (
                serial / shards / 3600.0 if serial else None
            ),
            "estimated_wall_serial_hours": (
                wall_serial / 3600.0 if wall_serial else None
            ),
            "estimated_wall_parallel_hours": (
                wall_serial / shards / 3600.0 if wall_serial else None
            ),
        }
    return {
        "shards": shards,
        "per_variant": out,
        "total_estimated_serial_hours": total_serial / 3600.0,
        "total_estimated_parallel_hours": total_serial / shards / 3600.0,
        "total_estimated_wall_serial_hours": total_wall_serial / 3600.0,
        "total_estimated_wall_parallel_hours": total_wall_serial / shards / 3600.0,
    }


def summarize(run_root: Path) -> dict:
    """Per-variant outcome summary from written episode rows."""
    out = {}
    for name in sorted(VARIANTS):
        rows = [
            row
            for row in (
                load(path)
                for path in (run_root / "episodes" / name).glob("*/episode.json")
            )
            if row.get("phase") == "transition"
        ]
        if not rows:
            continue
        status = {}
        for row in rows:
            key = str(row.get("status"))
            status[key] = status.get(key, 0) + 1
        completed = [row for row in rows if row.get("status") == "completed"]
        success = [row for row in rows if row.get("success") is True]
        falls = [row for row in rows if row.get("fall") is True]
        durations = [
            row["duration"]
            for row in rows
            if row.get("duration") and row.get("status") not in {"blocked"}
        ]
        by_length = {}
        for row in rows:
            key = str(row.get("sequence_length"))
            bucket = by_length.setdefault(
                key, {"trials": 0, "successes": 0, "falls": 0}
            )
            bucket["trials"] += 1
            bucket["successes"] += int(row.get("success") is True)
            bucket["falls"] += int(row.get("fall") is True)
        for bucket in by_length.values():
            bucket["success_rate_percent"] = round(
                100.0 * bucket["successes"] / bucket["trials"], 2
            )
        events = sum(
            1
            for row in rows
            for segment in (row.get("segments") or [])
            if ((segment.get("diagnostics") or {}).get("perturbation_event"))
        )
        episodes_with_events = sum(
            1
            for row in rows
            if any(
                ((segment.get("diagnostics") or {}).get("perturbation_event"))
                for segment in (row.get("segments") or [])
            )
        )
        trackers = {}
        for row in rows:
            key = str(row.get("assigned_tracker") or row.get("tracker"))
            trackers[key] = trackers.get(key, 0) + 1
        out[name] = {
            "trials": len(rows),
            "status": status,
            "successes": len(success),
            "success_rate_percent": round(100.0 * len(success) / len(rows), 2),
            "success_rate_completed_percent": (
                round(100.0 * len(success) / len(completed), 2) if completed else None
            ),
            "falls": len(falls),
            "mean_duration_s": statistics.mean(durations) if durations else None,
            "by_length": by_length,
            "perturbation_events": events,
            "episodes_with_perturbation": episodes_with_events,
            "trackers": trackers,
        }
    return {"run_root": str(run_root), "variants": out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare_parser = sub.add_parser("prepare")
    prepare_parser.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    run_parser.add_argument("--variant", required=True, choices=sorted(VARIANTS))
    run_parser.add_argument("--shards", type=int, default=20)
    run_parser.add_argument("--shard", type=int, default=0)
    run_parser.add_argument("--smoke", action="store_true")
    run_parser.add_argument("--limit", type=int, default=None)
    run_parser.add_argument("--no-traces", action="store_true")
    run_parser.add_argument("--compact", action="store_true")
    episode_parser = sub.add_parser("episode")
    episode_parser.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    episode_parser.add_argument("--job-dir", type=Path, required=True)
    episode_parser.add_argument("--no-traces", action="store_true")
    episode_parser.add_argument("--compact", action="store_true")
    estimate_parser = sub.add_parser("estimate")
    estimate_parser.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    estimate_parser.add_argument("--shards", type=int, default=20)
    estimate_parser.add_argument("--out", type=Path, default=None)
    summarize_parser = sub.add_parser("summarize")
    summarize_parser.add_argument("--run-root", type=Path, default=DEFAULT_ROOT)
    summarize_parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    if args.command == "prepare":
        prepare(run_root)
    elif args.command == "run":
        run(
            run_root,
            args.variant,
            args.shards,
            args.shard,
            args.smoke,
            args.limit,
            args.no_traces,
            args.compact,
        )
    elif args.command == "episode":
        episode_command(run_root, args.job_dir.resolve(), not args.no_traces, args.compact)
    elif args.command == "estimate":
        result = estimate(run_root, args.shards)
        destination = args.out or (run_root / "smoke_estimate.json")
        write(destination, result)
        print(json.dumps(result, indent=2))
    elif args.command == "summarize":
        result = summarize(run_root)
        destination = args.out or (run_root / "summary.json")
        write(destination, result)
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
