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
    skill = skill or library_entry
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
        passed = bool(summary.get("success")) and proc.returncode == 0
        return {
            "passed": passed,
            "status": "tracked" if passed else "failed",
            "run_summary": summary,
            "summary_metrics": summary_metrics,
            "execution_log": execution_log,
            "recovery_events": recovery_events,
            "failed_segment_results": failed_segment_results,
            "failed_segments": summary.get("failed_segments", []),
            "returncode": proc.returncode,
            "reason": None if passed else (
                f"harness_failed_segments:{summary.get('failed_segments')}"
            ),
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
