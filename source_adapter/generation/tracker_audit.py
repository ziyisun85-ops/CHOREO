"""Real GMT/MuJoCo single-skill tracker audit for generated candidates.

A candidate Skill is "usable" only after it passes real GMT tracking
(success AND not fell AND finite). This helper runs the candidate as a one-skill
harness sequence (reusing the bundle writer + run_harness_sequence) and reports
the verdict. Heavy + MuJoCo-dependent: called only on the execute path, never in
the offline structural suite.
"""
from __future__ import annotations

import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Dict, Optional

import yaml


def _read_json_if_exists(path: Path):
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def gmt_tracker_audit(
    library_root: str,
    library_entry: str,
    *,
    repo_root: Path,
    skill: Optional[str] = None,
    source_type: str = "diffusion_generated",
    fps: float = 30.0,
    python_executable: Optional[str] = None,
    timeout: float = 900.0,
    capture_step_trace: bool = False,
) -> Dict[str, Any]:
    from execution_runtime.plan_compiler import (
        PlannedSkillSpec,
        PlannedSkillStep,
        StructuredTaskPlan,
        write_task_plan_bundle,
    )

    repo = Path(repo_root)
    tracker_spec = yaml.safe_load(
        (repo / "configs" / "trackers" / "gmt_g1.yaml").read_text(encoding="utf-8")
    ) or {}
    if skill is None:
        from source_adapter.skill import load_skill

        candidate = load_skill(library_root, library_entry)
        skill = str(candidate.action_id or candidate.name or library_entry)
    python_executable = python_executable or sys.executable
    source_library = Path(library_root)
    from task_plan.skill_registry import SkillRegistry

    registry = SkillRegistry.from_yaml(repo / "configs" / "skills.yaml")
    stand_asset_id = registry.get("stable_stand_bridge").asset_id
    if not stand_asset_id:
        raise ValueError("stable_stand_bridge has no formal asset")
    tmp = Path(tempfile.mkdtemp(prefix="tracker_audit_"))
    try:
        combined_library = tmp / "assets/actions/skills"
        shutil.copytree(source_library / library_entry, combined_library / library_entry)
        shutil.copytree(
            repo / "assets/actions/skills" / stand_asset_id,
            combined_library / stand_asset_id,
        )
        spec = PlannedSkillSpec(
            skill=skill,
            library_entry=library_entry,
            source_type=source_type,
            role="generated",
            fps=float(fps),
            description="tracker audit",
            library_root=str(combined_library),
            generated=True,
        )
        bridge = PlannedSkillSpec(
            skill="stable_stand_bridge",
            library_entry=stand_asset_id,
            source_type="skill",
            role="stabilization",
            fps=30.0,
            description="stand bridge for tracker audit",
            library_root=str(combined_library),
        )
        plan = StructuredTaskPlan(
            task_id=f"audit_{skill}",
            original_task=f"audit {skill}",
            normalized_task=f"audit {skill}",
            sequence=[PlannedSkillStep(skill, f"audit {skill}")],
            skill_specs={skill: spec, "stable_stand_bridge": bridge},
            sources_required=[source_type],
        )
        base_config = repo / "configs" / "harness.yaml"
        audit_config = tmp / "harness_audit.yaml"
        raw_config = yaml.safe_load(base_config.read_text(encoding="utf-8")) or {}
        raw_config.setdefault("skill", {})
        raw_config["skill"]["library_root"] = str(combined_library)
        raw_config.setdefault("gmt_tracker_audit", {})
        raw_config["gmt_tracker_audit"]["capture_step_trace"] = bool(capture_step_trace)
        recovery = (
            raw_config.setdefault("execution_monitor", {})
            .setdefault("recovery", {})
        )
        recovery["executable"] = False
        recovery["preferred_skills"] = ["stable_stand_bridge"]
        audit_config.write_text(
            yaml.safe_dump(raw_config, sort_keys=False),
            encoding="utf-8",
        )
        bundle = write_task_plan_bundle(
            plan,
            output_dir=tmp,
            repo_root=repo,
            python_executable=python_executable,
            base_config=audit_config,
        )
        proc = subprocess.run(
            bundle.command, cwd=str(repo), timeout=timeout,
            capture_output=True, text=True,
        )
        summary_path = tmp / "runtime" / plan.task_id / "run_summary.json"
        if not summary_path.exists():
            return {
                "passed": False,
                "initialized": False,
                "status": "no_summary",
                "reason": "harness produced no run_summary.json",
                "returncode": proc.returncode,
                "stdout": (proc.stdout or "")[-4000:],
                "stderr": (proc.stderr or "")[-2000:],
            }
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        runtime_dir = tmp / "runtime" / plan.task_id
        execution_log = _read_json_if_exists(runtime_dir / "execution_log.json") or []
        summary_metrics = _read_json_if_exists(runtime_dir / "summary_metrics.json")
        recovery_events = _read_json_if_exists(runtime_dir / "recovery_events.json")
        failed_segment_results = []
        for item in execution_log:
            if not item.get("success"):
                log_path = item.get("log_path")
                if log_path and Path(log_path).exists():
                    failed_segment_results.append(
                        json.loads(Path(log_path).read_text(encoding="utf-8"))
                    )
        per_segment = list((summary_metrics or {}).get("per_segment") or [])
        candidate_metrics = next(
            (item for item in reversed(per_segment) if str(item.get("segment_id", "")).startswith("skill_")),
            per_segment[-1] if per_segment else {},
        )
        slip = candidate_metrics.get("foot_sliding_mean_mps")
        slip_limit = float(
            (raw_config.get("execution_monitor") or {}).get(
                "max_foot_slip_speed_mps", 0.20
            )
        )
        playback_passed = bool(summary.get("success")) and proc.returncode == 0
        slip_passed = slip is not None and float(slip) <= slip_limit
        admitted = bool(playback_passed and slip_passed)
        return {
            "passed": playback_passed,
            "admitted": admitted,
            "initialized": True,
            "tracker_id": str(tracker_spec.get("name") or "gmt_g1"),
            "checkpoint": str(tracker_spec.get("checkpoint") or ""),
            "observation_dim": tracker_spec.get("observation_dimension"),
            "reference_dim": tracker_spec.get("reference_joint_dimension"),
            "tracking_error_mean": candidate_metrics.get("maje"),
            "foot_sliding_mps": slip,
            "foot_sliding_distance_m": candidate_metrics.get("foot_sliding"),
            "foot_sliding_limit_mps": slip_limit,
            "playback_passed": playback_passed,
            "fell": any(
                any(word in str(item.get("failed_reason") or "").lower() for word in ("fall", "fell"))
                for item in execution_log
            ),
            "early_terminated": bool(summary.get("failed_segments")),
            "status": "tracked" if playback_passed else "failed",
            "run_summary": summary,
            "summary_metrics": summary_metrics,
            "execution_log": execution_log,
            "recovery_events": recovery_events,
            "failed_segment_results": failed_segment_results,
            "failed_segments": summary.get("failed_segments", []),
            "returncode": proc.returncode,
            "reason": None if playback_passed else (
                f"harness_failed_segments:{summary.get('failed_segments')}"
            ),
            "admission_reason": (
                None
                if admitted
                else (
                    f"foot_sliding_threshold:{slip}>{slip_limit}"
                    if playback_passed and not slip_passed
                    else f"harness_failed_segments:{summary.get('failed_segments')}"
                )
            ),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
