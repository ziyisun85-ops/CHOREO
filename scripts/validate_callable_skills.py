"""Validate the active callable CHOREO skill set through real GMT/MuJoCo tracking.

Purpose
-------
Every skill exposed to the planner/runtime must be directly callable and
validated. This script:

1. Enumerates the active callable skill set (Task 1):
   - core/runtime/demo skills in `configs/skills*.yaml`
   - curated semantic planner skills in `configs/semantic_planner_skills.yaml`
   and writes `outputs/skill_validation/active_skill_candidates.{csv,json}`.

2. Validates every candidate (Task 2). For each skill it checks:
   - metadata/schema/feature loadability (`load_skillmotion`)
   - qpos/qvel/feature finiteness (no NaN/inf)
   - generated runtime-sequence compatibility (slice + reanchor like the
     orchestrator)
   - real GMT/MuJoCo tracking (no crash, no fall, segment completes)
   - tracking diagnostics (first-second stability, success margin)
   Each skill runs in an isolated subprocess with a wall-clock timeout so one
   bad skill cannot block the whole process.

Run modes
---------
- driver (default): build candidates, validate all, write result tables.
- `--single`: validate exactly one skill and write `--result-json`. This is the
  isolated worker invoked by the driver; it can also be run by hand.

This script does not modify configs and does not delete or move any asset; it
only writes under `outputs/skill_validation/`. Config cleanup and archiving are
performed in later, explicit steps.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUTPUT_DIR = REPO_ROOT / "outputs" / "skill_validation"
LOG_DIR = OUTPUT_DIR / "runtime_logs"

CORE_LIBRARY_ROOT = "skillmotion_library"
SEMANTIC_LIBRARY_ROOT = "skillmotion_library_semantic"

# Skill tables that expose skills to runtime/demo execution.
CORE_SKILL_CONFIGS = [
    "configs/skills.yaml",
    "configs/skills_rl_demo.yaml",
    "configs/skills_diffusion_demo.yaml",
    "configs/skills_diffusion_mdm_real.yaml",
]
SEMANTIC_SKILL_CONFIG = "configs/semantic_planner_skills.yaml"

# Per-skill subprocess timeout (seconds). Long full clips (e.g. walk_forward,
# 1173 frames ~ 39 s of sim) need headroom; semantic snippets are short.
DEFAULT_TIMEOUT = 600


# --------------------------------------------------------------------------
# Task 1: candidate enumeration
# --------------------------------------------------------------------------
def _load_yaml(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def build_candidates():
    """Return the ordered, de-duplicated active callable skill candidate list.

    Each candidate is a dict with stable keys used by the validator and tables.
    De-duplication key is (library_root, library_entry) so the same underlying
    asset is validated once even if multiple configs reference it.
    """
    candidates = {}

    def _add(skill_id, library_root, library_entry, group, origin, extra=None):
        key = (library_root, library_entry)
        if key in candidates:
            candidates[key]["origins"].append(origin)
            return
        row = {
            "skill_id": skill_id,
            "group": group,
            "library_root": library_root,
            "library_entry": library_entry,
            "origins": [origin],
        }
        if extra:
            row.update(extra)
        candidates[key] = row

    # Core/runtime/demo skill tables.
    for cfg in CORE_SKILL_CONFIGS:
        cfg_path = REPO_ROOT / cfg
        if not cfg_path.exists():
            continue
        data = _load_yaml(cfg_path)
        for name, raw in (data.get("skills") or {}).items():
            entry = str((raw or {}).get("library_entry") or name)
            _add(
                skill_id=name,
                library_root=CORE_LIBRARY_ROOT,
                library_entry=entry,
                group="core",
                origin=cfg,
                extra={"tier": "runtime-core"},
            )

    # Curated semantic planner skills (optional planner-facing config).
    sem_path = REPO_ROOT / SEMANTIC_SKILL_CONFIG
    if sem_path.exists():
        sem = _load_yaml(sem_path)
        sem_root = str(sem.get("library_root", SEMANTIC_LIBRARY_ROOT))
        for alias, raw in (sem.get("skills") or {}).items():
            raw = raw or {}
            entry = str(raw.get("library_entry") or alias)
            root = str(raw.get("library_root", sem_root))
            _add(
                skill_id=alias,
                library_root=root,
                library_entry=entry,
                group="semantic",
                origin=SEMANTIC_SKILL_CONFIG,
                extra={
                    "tier": str(raw.get("tier", "")),
                    "semantic_label": str(raw.get("semantic_label", "")),
                },
            )

    ordered = list(candidates.values())
    for row in ordered:
        row["origins"] = ";".join(dict.fromkeys(row["origins"]))
    return ordered


def write_candidates(candidates):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUTPUT_DIR / "active_skill_candidates.json"
    csv_path = OUTPUT_DIR / "active_skill_candidates.csv"
    json_path.write_text(json.dumps(candidates, indent=2), encoding="utf-8")
    fields = [
        "skill_id",
        "group",
        "tier",
        "semantic_label",
        "library_root",
        "library_entry",
        "origins",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in candidates:
            writer.writerow(row)
    return json_path, csv_path


# --------------------------------------------------------------------------
# Task 2: single-skill validation (worker)
# --------------------------------------------------------------------------
def _finite_report(arrays):
    issues = []
    for label, arr in arrays.items():
        a = np.asarray(arr)
        if not np.issubdtype(a.dtype, np.floating):
            continue
        if not np.all(np.isfinite(a)):
            n_nan = int(np.isnan(a).sum())
            n_inf = int(np.isinf(a).sum())
            issues.append(f"{label}: nan={n_nan} inf={n_inf}")
    return issues


def validate_single(skill_id, library_root, library_entry, gmt_config_path):
    """Validate one skill end-to-end. Returns a result dict (never raises)."""
    result = {
        "skill_id": skill_id,
        "library_root": library_root,
        "library_entry": library_entry,
        "schema_ok": False,
        "finite_ok": False,
        "loadable_ok": False,
        "tracking_attempted": False,
        "tracking_ok": False,
        "fell": False,
        "success": False,
        "failure_reason": None,
        "num_frames": None,
        "diagnostics": None,
        "planner_safe": False,
    }
    from middle_architecture.skill_motion import load_skillmotion
    from middle_architecture.reference_ops import (
        reanchor_reference_frames,
        slice_motion_to_reference_frames,
    )

    # 1) schema/metadata/feature load + finiteness.
    try:
        motion = load_skillmotion(library_root, library_entry)
        result["schema_ok"] = True
    except Exception as exc:  # noqa: BLE001
        result["failure_reason"] = f"load_skillmotion_failed: {exc}"
        return result

    arrays = {"qpos": motion.qpos, "qvel": motion.qvel}
    for k, v in (motion.features or {}).items():
        arrays[f"feature:{k}"] = v
    finite_issues = _finite_report(arrays)
    if finite_issues:
        result["failure_reason"] = "non_finite_values: " + "; ".join(finite_issues)
        return result
    result["finite_ok"] = True

    # 2) build a runtime reference like the orchestrator (slice + reanchor).
    try:
        gmt_motion = motion.to_gmt_motion()
        start = int(motion.boundaries.default_start_frame)
        end = (
            int(motion.boundaries.default_end_frame)
            if motion.boundaries.default_end_frame is not None
            else int(motion.num_frames)
        )
        if end - start < 2:
            end = min(int(motion.num_frames), start + 2)
        result["loadable_ok"] = True
    except Exception as exc:  # noqa: BLE001
        result["failure_reason"] = f"to_gmt_motion_failed: {exc}"
        return result

    # 3) real GMT/MuJoCo tracking.
    from low_level_execution.gmt_tracking_runner import GMTTrackingRunner
    from scripts.run_single_gmt_motion import build_initial_stabilization_frames

    config = _load_yaml(Path(gmt_config_path))
    gmt = config.get("gmt") or {}
    reference_contract = config.get("reference_contract") or {}
    try:
        runner = GMTTrackingRunner(
            gmt_root=gmt["root"],
            robot=gmt.get("robot", "g1"),
            device=gmt.get("device", "auto"),
            model_path=gmt.get("model_path"),
            policy_path=gmt.get("policy_path"),
            fall_config=config.get("fall_detection"),
            render=False,
        )
        runner.initialize()
    except Exception as exc:  # noqa: BLE001
        result["failure_reason"] = f"runner_init_failed: {exc}"
        return result

    result["tracking_attempted"] = True
    try:
        # Reset to the configured stand-ready stabilization (loaded from the
        # core library so it resolves even for semantic candidates).
        stabilization_config = config.get("initial_stabilization", {}) or {}
        if stabilization_config.get("enabled", False):
            frames, runtime = build_initial_stabilization_frames(
                state=runner.get_robot_state(),
                stabilization_config=stabilization_config,
                library_root=CORE_LIBRARY_ROOT,
            )
            if frames is not None:
                if runtime["reset_to_stand_ready"]:
                    runner.reset_to_reference_frame(frames)
                stab = runner.track(
                    frames,
                    action_ramp_steps=runtime["action_ramp_steps"],
                    segment_label="stabilization_stand_ready",
                )
                if not stab.success:
                    result["failure_reason"] = "stabilization_failed_before_skill"
                    return result

        state = runner.get_robot_state()
        skill_frames = slice_motion_to_reference_frames(gmt_motion, start, end)
        if reference_contract.get("reanchor_skill_clip") is True:
            skill_frames = reanchor_reference_frames(
                skill_frames,
                state,
                {
                    "root_reference_mode": reference_contract.get(
                        "root_reference_mode", "absolute_root"
                    ),
                    "reanchor_yaw_only": reference_contract.get(
                        "reanchor_yaw_only", True
                    ),
                },
            )
        track = runner.track(skill_frames, segment_label=f"skill_{skill_id}")
        result["num_frames"] = int(track.num_frames)
        result["success"] = bool(track.success)
        result["tracking_ok"] = bool(track.success)
        result["fell"] = track.failed_reason == "fell"
        if not track.success:
            result["failure_reason"] = track.failed_reason or "tracking_failed"
        diag = {}
        if track.diagnostics:
            diag["first_second_stability"] = track.diagnostics.get(
                "first_second_stability"
            )
        if track.metrics is not None:
            m = track.metrics
            diag["success_margin"] = getattr(m, "success_margin", None)
            diag["maje"] = getattr(m, "maje", None)
            diag["root_height_error"] = getattr(m, "root_height_error", None)
            diag["max_abs_roll"] = getattr(m, "max_abs_roll", None)
            diag["max_abs_pitch"] = getattr(m, "max_abs_pitch", None)
        result["diagnostics"] = diag
    except Exception as exc:  # noqa: BLE001
        result["failure_reason"] = f"tracking_crashed: {type(exc).__name__}: {exc}"
        return result

    # planner_safe: completed real tracking without falling/crashing.
    result["planner_safe"] = bool(result["success"] and not result["fell"])
    return result


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------
def _run_worker(candidate, gmt_config, timeout):
    skill_id = candidate["skill_id"]
    result_json = LOG_DIR / f"{candidate['group']}__{skill_id}.json"
    log_txt = LOG_DIR / f"{candidate['group']}__{skill_id}.log"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--single",
        "--skill-id",
        skill_id,
        "--library-root",
        candidate["library_root"],
        "--library-entry",
        candidate["library_entry"],
        "--gmt-config",
        gmt_config,
        "--result-json",
        str(result_json),
    ]
    started = time.time()
    timed_out = False
    crashed = False
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        log_txt.write_text(
            (proc.stdout or "") + "\n----STDERR----\n" + (proc.stderr or ""),
            encoding="utf-8",
        )
        if proc.returncode != 0 and not result_json.exists():
            crashed = True
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        log_txt.write_text(
            (exc.stdout or "") + "\n----STDERR----\n" + (exc.stderr or ""),
            encoding="utf-8",
        )
    elapsed = round(time.time() - started, 2)

    if result_json.exists():
        result = json.loads(result_json.read_text(encoding="utf-8"))
    else:
        result = {
            "skill_id": skill_id,
            "library_root": candidate["library_root"],
            "library_entry": candidate["library_entry"],
            "success": False,
            "planner_safe": False,
            "fell": False,
            "failure_reason": "timeout" if timed_out else "worker_crashed_no_result",
        }
    if timed_out:
        result["success"] = False
        result["planner_safe"] = False
        result["failure_reason"] = f"timeout_after_{timeout}s"
    result["elapsed_sec"] = elapsed
    result["log_path"] = str(log_txt)
    result["group"] = candidate["group"]
    result["tier"] = candidate.get("tier", "")
    result["semantic_label"] = candidate.get("semantic_label", "")
    result["origins"] = candidate.get("origins", "")
    return result


def _write_result_tables(results):
    validated = [r for r in results if r.get("planner_safe")]
    failed = [r for r in results if not r.get("planner_safe")]

    val_fields = [
        "skill_id",
        "group",
        "tier",
        "semantic_label",
        "library_root",
        "library_entry",
        "success",
        "planner_safe",
        "num_frames",
        "elapsed_sec",
        "log_path",
        "origins",
    ]
    fail_fields = val_fields[:-1] + ["failure_reason", "fell", "origins"]

    with (OUTPUT_DIR / "validated_callable_skills.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=val_fields, extrasaction="ignore")
        w.writeheader()
        for r in validated:
            w.writerow(r)
    (OUTPUT_DIR / "validated_callable_skills.json").write_text(
        json.dumps(validated, indent=2), encoding="utf-8"
    )

    with (OUTPUT_DIR / "failed_skills.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=fail_fields, extrasaction="ignore")
        w.writeheader()
        for r in failed:
            w.writerow(r)

    (OUTPUT_DIR / "all_skill_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    summary = {
        "total_candidates": len(results),
        "passed": len(validated),
        "failed": len(failed),
        "by_group": {},
        "failed_skill_ids": [r["skill_id"] for r in failed],
        "failure_reasons": {
            r["skill_id"]: r.get("failure_reason") for r in failed
        },
    }
    for group in sorted({r["group"] for r in results}):
        g = [r for r in results if r["group"] == group]
        summary["by_group"][group] = {
            "total": len(g),
            "passed": len([r for r in g if r.get("planner_safe")]),
            "failed": len([r for r in g if not r.get("planner_safe")]),
        }
    (OUTPUT_DIR / "skill_validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def run_driver(args):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    candidates = build_candidates()
    json_path, csv_path = write_candidates(candidates)
    print(f"[candidates] {len(candidates)} active callable skills")
    print(f"[candidates] {json_path}")
    print(f"[candidates] {csv_path}")

    if args.only:
        wanted = set(args.only.split(","))
        candidates = [c for c in candidates if c["skill_id"] in wanted]
        print(f"[filter] validating {len(candidates)} skills: {sorted(wanted)}")

    if args.candidates_only:
        return

    results = []
    for i, candidate in enumerate(candidates, start=1):
        print(
            f"[{i}/{len(candidates)}] {candidate['group']}:{candidate['skill_id']} "
            f"({candidate['library_root']}/{candidate['library_entry']}) ...",
            flush=True,
        )
        result = _run_worker(candidate, args.gmt_config, args.timeout)
        status = "PASS" if result.get("planner_safe") else "FAIL"
        print(
            f"    -> {status} success={result.get('success')} "
            f"fell={result.get('fell')} reason={result.get('failure_reason')} "
            f"({result.get('elapsed_sec')}s)",
            flush=True,
        )
        results.append(result)

    summary = _write_result_tables(results)
    print("\n=== SUMMARY ===")
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single", action="store_true", help="worker mode")
    parser.add_argument("--skill-id")
    parser.add_argument("--library-root")
    parser.add_argument("--library-entry")
    parser.add_argument("--result-json")
    parser.add_argument("--gmt-config", default="configs/harness.yaml")
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument(
        "--candidates-only",
        action="store_true",
        help="only write the candidate list, do not validate",
    )
    parser.add_argument(
        "--only",
        default=None,
        help="comma-separated skill_ids to validate (subset, for debugging)",
    )
    args = parser.parse_args()

    if args.single:
        result = validate_single(
            skill_id=args.skill_id,
            library_root=args.library_root,
            library_entry=args.library_entry,
            gmt_config_path=args.gmt_config,
        )
        if args.result_json:
            Path(args.result_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.result_json).write_text(
                json.dumps(result, indent=2), encoding="utf-8"
            )
        print(json.dumps(result, indent=2))
        return

    run_driver(args)


if __name__ == "__main__":
    main()
