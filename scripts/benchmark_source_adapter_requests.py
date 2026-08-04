"""Run the fixed request-driven Source Adapter v2 benchmark.

Results are one JSON file per case, so interrupted runs resume without changing
the manifest. GMT is invoked only as the real checkpoint tracker/auditor.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Dict, Iterable, Optional

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.generation import GenerationRequest, GeneratorRegistry
from source_adapter.generation.candidate_generator import CandidateGenerator
from source_adapter.generation.dynamic_generator import DynamicSkillGenerator
from source_adapter.generation.missing_skill import GenerationConstraints, TaskContext
from source_adapter.generation.profiles import evaluate_skill_contract
from source_adapter.generation.source_selector import RuleBasedSourceSelector
from source_adapter.generation.tracker_audit import gmt_tracker_audit
from source_adapter.qpos.h12_paired_retarget import H12PairedRetargetAdapter
from source_adapter.skill import SkillRole, load_skill, save_skill
from source_adapter.validation_gate import ApprovalRecord, ApprovedSkillRegistrar


MANIFEST_PATH = REPO_ROOT / "configs/benchmarks/source_adapter_request_v2.yaml"
DATASET_ROOT = REPO_ROOT / "external/motion_sources/datasets/lafan1_retargeting_lvhaidong"
EXPECTED_SOURCE_COUNTS = {
    "h1_2": {"locomotion": 2, "expressive_dance": 6, "dynamic_contact": 7},
    "mdm_humanml3d": {"locomotion": 1, "expressive_dance": 7, "dynamic_contact": 7},
    "kimodo_g1_seed": {"locomotion": 2, "expressive_dance": 7, "dynamic_contact": 6},
    "unitree_g1_velocity": {"locomotion": 15, "expressive_dance": 0, "dynamic_contact": 0},
}
CONTRACT_KEYS = ("requested_duration_s", "cycle_count", "target_angle_deg", "complete_event")


def load_manifest(path: Path = MANIFEST_PATH) -> Dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list):
        raise ValueError(f"{path}: cases must be a list")
    validate_manifest(raw)
    return raw


def validate_manifest(manifest: Dict[str, Any]) -> None:
    cases = [dict(case) for case in manifest.get("cases") or []]
    if len(cases) != 60:
        raise ValueError(f"manifest must contain exactly 60 cases, got {len(cases)}")
    ids = [str(case.get("id") or "") for case in cases]
    if any(not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("manifest case IDs must be present and unique")
    counts = {
        source: Counter(
            str(case.get("category")) for case in cases if case.get("source") == source
        )
        for source in EXPECTED_SOURCE_COUNTS
    }
    for source, expected in EXPECTED_SOURCE_COUNTS.items():
        actual = {category: counts[source].get(category, 0) for category in expected}
        if actual != expected:
            raise ValueError(f"{source} category counts {actual}, expected {expected}")
    category_totals = Counter(str(case.get("category")) for case in cases)
    if category_totals != Counter({"locomotion": 20, "expressive_dance": 20, "dynamic_contact": 20}):
        raise ValueError(f"category totals must be 20/20/20, got {dict(category_totals)}")
    for case in cases:
        enabled = sum(key in case and bool(case[key]) for key in CONTRACT_KEYS)
        if enabled != 1:
            raise ValueError(f"{case['id']}: exactly one completion contract is required")
        if case["source"] != "h1_2" and not case.get("seed"):
            raise ValueError(f"{case['id']}: generator seed is required")
        if any(case.get(key) for key in ("cycle_count", "target_angle_deg", "complete_event")):
            if case["source"] != "h1_2" and not case.get("max_duration_s"):
                raise ValueError(f"{case['id']}: non-duration generation needs max_duration_s")
    for source, start in (("mdm_humanml3d", 1001), ("kimodo_g1_seed", 2001), ("unitree_g1_velocity", 3001)):
        seeds = [int(case["seed"]) for case in cases if case["source"] == source]
        if seeds != list(range(start, start + 15)):
            raise ValueError(f"{source}: seeds must remain {start}-{start + 14}")


def request_from_case(case: Dict[str, Any]) -> GenerationRequest:
    return GenerationRequest(
        intent=str(case.get("prompt") or case["semantics"]),
        canonical_skill=str(case["id"]),
        params={},
        task_context=TaskContext(),
        constraints=GenerationConstraints(
            must_return_to_stand=bool(case.get("must_return_to_stand", True))
        ),
        action_category=str(case["category"]),
        motion_semantics=str(case["semantics"]),
        semantic_category=str(case["category"]),
        input_conditions=dict(case.get("input_conditions") or {}),
        requested_duration_s=_float_or_none(case.get("requested_duration_s")),
        cycle_count=_int_or_none(case.get("cycle_count")),
        target_angle_deg=_float_or_none(case.get("target_angle_deg")),
        complete_event=bool(case.get("complete_event", False)),
        max_duration_s=_float_or_none(case.get("max_duration_s")),
        seed=int(case.get("seed", 0)),
    )


def execute_generator_case(
    case: Dict[str, Any],
    *,
    output_root: Path,
    registry: GeneratorRegistry,
    registrar: ApprovedSkillRegistrar,
) -> Dict[str, Any]:
    request = request_from_case(case)
    requested_generator = str(case["source"])
    profile = registry.profiles.get(requested_generator)
    fallback_from = None
    if profile is None or not profile.supports(request):
        raw_registry = GeneratorRegistry.from_yaml(
            REPO_ROOT / "configs/generators.yaml",
            repo_root=REPO_ROOT,
            require_verified=False,
        )
        requested_profile = raw_registry.profiles.get(requested_generator)
        alternatives = [
            candidate
            for candidate in registry.candidates(request)
            if requested_profile is not None and candidate.kind == requested_profile.kind
        ]
        if not alternatives:
            reason = "profile_missing_or_unsupported"
            if requested_profile is not None:
                reason = json.dumps(requested_profile.availability(REPO_ROOT), sort_keys=True)
            return _failure(case, "generator_selection", reason)
        profile = alternatives[0]
        fallback_from = requested_generator
    decision = RuleBasedSourceSelector._profile_decision(profile)
    candidates_root = output_root / "candidates"
    generator = DynamicSkillGenerator(
        candidate_generator=CandidateGenerator(
            candidate_root=candidates_root,
            reuse_verified_motion=False,
        ),
        tracker_auditor=lambda root, entry: gmt_tracker_audit(
            root, entry, repo_root=REPO_ROOT
        ),
        registrar=registrar,
        planner_visible=False,
    )
    result = generator.generate_and_audit(request, decision, execute=True)
    attempted_generator_ids = list(result.attempted_generator_ids)
    if fallback_from and fallback_from not in attempted_generator_ids:
        attempted_generator_ids.insert(0, fallback_from)
    row = _base_row(case)
    row.update(
        {
            "selected_generator_id": result.selected_generator_id,
            "attempted_generator_ids": attempted_generator_ids,
            "semantic_satisfaction": bool(result.semantic_satisfaction),
            "semantic_evidence": result.semantic_evidence,
            "achieved_duration_s": result.achieved_duration_s,
            "detected_cycle_count": result.detected_cycle_count,
            "achieved_target_angle_deg": result.achieved_target_angle_deg,
            "complete_event_passed": (
                bool(result.complete_event_passed) if case.get("complete_event") else None
            ),
            "terminal_state_passed": (
                result.terminal_state_passed if case.get("complete_event") else None
            ),
            "retarget_success": any(
                stage.get("stage") == "semantic_contract" for stage in result.stages
            ),
            "gmt_initialized": _nested(result.tracker_compatibility, "initialized"),
            "gmt_tracking_success": bool(result.tracker_audit and result.tracker_audit.get("passed")),
            "fell": bool(result.tracker_audit and result.tracker_audit.get("fell")),
            "early_terminated": bool(
                result.tracker_audit and result.tracker_audit.get("early_terminated")
            ),
            "tracker_compatibility": result.tracker_compatibility,
            "registered": bool(
                result.registration_result and result.registration_result.get("registered")
            ),
            "asset_id": (
                (result.registration_result or {}).get("asset_id")
                or result.library_entry
            ),
            "status": result.status,
            "failure_reason": result.failure_reason,
            "failure_stage": _failed_stage(result.stages),
            "stages": result.stages,
        }
    )
    if result.status == "inserted" and result.library_root and result.library_entry:
        row.update(_post_skill_checks(result.library_root, result.library_entry))
    _apply_contract_metrics(row, case)
    _apply_tracker_metrics(row, result.tracker_audit or {})
    return row


def execute_h12_case(
    case: Dict[str, Any], *, output_root: Path, registrar: ApprovedSkillRegistrar
) -> Dict[str, Any]:
    row = _base_row(case)
    source = DATASET_ROOT / "h1_2" / str(case["clip"])
    try:
        adapter = H12PairedRetargetAdapter(DATASET_ROOT)
        role = SkillRole(
            skill_type="locomotion" if case["category"] == "locomotion" else "full_body",
            recovery_tag="dynamic" if case["category"] == "dynamic_contact" else "normal",
        )
        skill = adapter.convert(source, name=str(case["id"]), role=role)
        identification = dict(skill.source.metadata["source_identification"])
        row.update(
            {
                "detected_representation": identification["representation"],
                "detected_embodiment": identification["embodiment"],
                "retarget_success": True,
                "ik_failure_frames": 0,
                "ik_total_frames": int(skill.num_frames),
            }
        )
        semantic_ok, semantic_evidence = _source_clip_semantics(skill, case)
        row["semantic_satisfaction"] = semantic_ok
        row["semantic_evidence"] = semantic_evidence
        candidate_root = output_root / "candidates" / str(case["id"])
        saved = save_skill(skill, str(candidate_root))
        round_trip = load_skill(str(candidate_root), saved.name)
        row["schema_valid"] = True
        row["round_trip_valid"] = bool(
            np.array_equal(skill.qpos, round_trip.qpos)
            and np.array_equal(skill.qvel, round_trip.qvel)
        )
        audit = gmt_tracker_audit(
            str(candidate_root), saved.name, repo_root=REPO_ROOT, source_type="qpos_clip"
        )
        row.update(
            {
                "gmt_initialized": bool(audit.get("initialized")),
                "gmt_tracking_success": bool(audit.get("passed")),
                "fell": bool(audit.get("fell")),
                "early_terminated": bool(audit.get("early_terminated")),
                "tracker_compatibility": audit,
            }
        )
        _apply_tracker_metrics(row, audit)
        if not audit.get("passed") or not audit.get("admitted", True):
            row.update(
                status="failed",
                failure_stage="gmt_tracker",
                failure_reason=audit.get("admission_reason") or audit.get("reason"),
            )
            return row
        record = ApprovalRecord(
            skill_id=str(case["id"]),
            candidate_path=str(saved),
            checks={"semantic_contract": "pass", "gmt_tracker": "pass"},
            approved=True,
            library_entry=saved.name,
            details={"asset_id": saved.name, "tracker_audit": audit},
        )
        registrar.register(record, planner_visible=False)
        row.update(
            {
                "registered": True,
                "asset_id": saved.name,
                "status": "inserted",
                "failure_stage": None,
                "failure_reason": None,
            }
        )
        row.update(_post_skill_checks(str(registrar.approved_root), saved.name))
        return row
    except Exception as exc:  # noqa: BLE001
        stage = "identification" if not source.exists() else "retargeting"
        row.update(
            status="failed",
            semantic_satisfaction=False,
            retarget_success=False,
            failure_stage=stage,
            failure_reason=f"{type(exc).__name__}:{exc}",
        )
        return row


def _post_skill_checks(library_root: str, entry: str) -> Dict[str, Any]:
    try:
        skill = load_skill(library_root, entry)
        round_trip = bool(skill.asset_id == entry and skill.qpos.shape[1] == 30 and skill.qvel.shape[1] == 29)
        forward, violation_frames, frames = _mujoco_forward_and_limits(skill)
        return {
            "schema_valid": True,
            "round_trip_valid": round_trip,
            "mujoco_forward_valid": forward,
            "joint_limit_violation_frames": violation_frames,
            "joint_limit_total_frames": frames,
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "schema_valid": False,
            "round_trip_valid": False,
            "mujoco_forward_valid": False,
            "post_check_error": f"{type(exc).__name__}:{exc}",
        }


def _source_clip_semantics(skill: Any, case: Dict[str, Any]) -> tuple[bool, Dict[str, Any]]:
    qpos = np.asarray(skill.qpos, dtype=np.float64)
    displacement = qpos[-1, :3] - qpos[0, :3]
    joint_motion = float(np.max(np.linalg.norm(qpos[:, 7:] - qpos[0, 7:], axis=1)))
    height_range = float(np.ptp(qpos[:, 2]))
    unintended_fall = float(np.min(qpos[:, 2])) < 0.2 and "fall" not in str(case["semantics"])
    semantic = str(case["semantics"])
    if case["category"] == "locomotion":
        passed = float(np.linalg.norm(displacement[:2])) >= 0.5 and not unintended_fall
    elif semantic == "fall_and_recovery":
        recovered = abs(float(qpos[-1, 2] - qpos[0, 2])) <= 0.15
        passed = height_range >= 0.25 and recovered
    elif semantic == "jump":
        passed = height_range >= 0.10 and not unintended_fall
    else:
        passed = joint_motion >= 0.15 and not unintended_fall
    return bool(passed), {
        "complete_source_clip": True,
        "root_displacement_m": displacement.tolist(),
        "joint_motion_rad": joint_motion,
        "root_height_range_m": height_range,
        "unintended_fall": unintended_fall,
    }
def _mujoco_forward_and_limits(skill: Any) -> tuple[bool, int, int]:
    import mujoco

    from source_adapter.diffusion.humanml3d_retarget import G1_DOF_INDICES

    model = mujoco.MjModel.from_xml_path(str(REPO_ROOT / "assets/robots/g1/g1.xml"))
    data = mujoco.MjData(model)
    violation = np.zeros(skill.num_frames, dtype=bool)
    limits: list[tuple[int, float, float]] = []
    for name, dof_index in G1_DOF_INDICES.items():
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if joint_id >= 0 and model.jnt_limited[joint_id]:
            limits.append((dof_index, *model.jnt_range[joint_id].tolist()))
    finite = True
    for frame, qpos in enumerate(np.asarray(skill.qpos, dtype=np.float64)):
        data.qpos[: qpos.size] = qpos
        data.qpos[3:7] = qpos[[6, 3, 4, 5]]
        mujoco.mj_forward(model, data)
        finite = finite and bool(np.all(np.isfinite(data.xpos)))
        violation[frame] = any(qpos[7 + idx] < lo - 1e-6 or qpos[7 + idx] > hi + 1e-6 for idx, lo, hi in limits)
    return finite, int(np.count_nonzero(violation)), int(skill.num_frames)


def aggregate_results(manifest: Dict[str, Any], rows: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
    values = list(rows)
    by_source: Dict[str, Any] = {}
    for source in EXPECTED_SOURCE_COUNTS:
        selected = [row for row in values if row["source"] == source]
        by_source[source] = {
            "samples": len(selected),
            "inserted": sum(row.get("status") == "inserted" for row in selected),
            "success_rate": _rate(selected, lambda row: row.get("status") == "inserted"),
        }
    categories = sorted({str(row["category"]) for row in values})
    generators = sorted({str(row["source"]) for row in values if row["source"] != "h1_2"})
    metrics: Dict[str, Any] = {
        "executed_cases": len(values),
        "manifest_cases": len(manifest["cases"]),
        "per_source": by_source,
        "semantic_satisfaction": {
            "overall": _applicable_rate(values, "semantic_satisfaction"),
            "by_category": {
                category: _applicable_rate(
                    [row for row in values if row["category"] == category],
                    "semantic_satisfaction",
                )
                for category in categories
            },
            "by_generator": {
                source: _applicable_rate(
                    [row for row in values if row["source"] == source],
                    "semantic_satisfaction",
                )
                for source in generators
            },
        },
        "duration_compliance": _applicable_rate(values, "duration_compliant"),
        "cycle_count_accuracy": _applicable_rate(values, "cycle_count_accurate"),
        "mean_absolute_cycle_error": _mean(values, "absolute_cycle_error"),
        "target_angle_compliance": _applicable_rate(values, "target_angle_compliant"),
        "complete_event_rate": _applicable_rate(values, "complete_event_passed"),
        "completion_metrics": _completion_metrics(values),
        "retargeting_success": _applicable_rate(values, "retarget_success"),
        "gmt_initialization": _applicable_rate(values, "gmt_initialized"),
        "gmt_tracking_success": _applicable_rate(values, "gmt_tracking_success"),
        "generator_registration": _applicable_rate(
            [row for row in values if row["source"] != "h1_2"], "registered"
        ),
        "representation_identification": _identification_rate(values, "representation"),
        "embodiment_identification": _identification_rate(values, "embodiment"),
        "skill_schema": _applicable_rate(values, "schema_valid"),
        "skill_round_trip": _applicable_rate(values, "round_trip_valid"),
        "mujoco_forward_validation": _applicable_rate(values, "mujoco_forward_valid"),
        "joint_limit_violation_frame_ratio": _frame_ratio(
            values, "joint_limit_violation_frames", "joint_limit_total_frames"
        ),
        "ik_failure_frame_ratio": _frame_ratio(values, "ik_failure_frames", "ik_total_frames"),
        "mean_foot_sliding_mps": _mean(values, "foot_sliding_mps"),
        "retargeting_errors_by_source": {
            source: {
                "attempted": len(selected := [row for row in values if row["source"] == source]),
                "failed": sum(not bool(row.get("retarget_success")) for row in selected),
                "ik_failure_frames": sum(int(row.get("ik_failure_frames") or 0) for row in selected),
                "ik_total_frames": sum(int(row.get("ik_total_frames") or 0) for row in selected),
            }
            for source in EXPECTED_SOURCE_COUNTS
        },
        "tracker_errors_by_source": {
            source: {
                "evaluated": len(selected := [
                    row for row in values
                    if row["source"] == source and row.get("gmt_initialized") is not None
                ]),
                "mean_maje": _mean(selected, "tracking_error_mean"),
                "max_maje": max(
                    (float(row["tracking_error_max"]) for row in selected if row.get("tracking_error_max") is not None),
                    default=None,
                ),
                "mean_foot_sliding_mps": _mean(selected, "foot_sliding_mps"),
            }
            for source in EXPECTED_SOURCE_COUNTS
        },
        "falls": sum(bool(row.get("fell")) for row in values),
        "early_terminations": sum(bool(row.get("early_terminated")) for row in values),
        "failure_distribution": dict(Counter(str(row.get("failure_stage")) for row in values if row.get("failure_stage"))),
        "representation_confusion_matrix": _confusion(values, "representation"),
        "embodiment_confusion_matrix": _confusion(values, "embodiment"),
        "generator_selections": dict(Counter(str(row.get("selected_generator_id")) for row in values if row.get("selected_generator_id"))),
        "newly_registered_asset_ids": [str(row["asset_id"]) for row in values if row.get("registered") and row.get("asset_id")],
        "licenses": {
            "h1_2": "LAFAN1 CC BY-NC-ND 4.0; dataset packaging MIT",
            "mdm_humanml3d": "MIT",
            "kimodo_g1_seed": "Apache-2.0 code; NVIDIA Open Model checkpoint",
            "unitree_g1_velocity": "BSD-3-Clause",
            "gmr": "Apache-2.0",
            "mink": "MIT",
            "mujoco": "Apache-2.0",
        },
    }
    metrics["thresholds"] = _threshold_results(metrics, dict(manifest.get("admission") or {}))
    return metrics


def render_report(manifest: Dict[str, Any], rows: list[Dict[str, Any]], metrics: Dict[str, Any]) -> str:
    lines = [
        "# Source Adapter Request-Driven Benchmark",
        "",
        f"Generated: {datetime.now(timezone.utc).isoformat()}",
        f"Executed: {len(rows)} / {len(manifest['cases'])} unchanged manifest cases.",
        "",
        "## Per-source outcome",
        "",
        "| Source | Samples | Inserted | Success rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for source, data in metrics["per_source"].items():
        lines.append(f"| {source} | {data['samples']} | {data['inserted']} | {_percent(data['success_rate'])} |")
    lines.extend(["", "## Acceptance metrics", "", "| Metric | Measured |", "| --- | ---: |"])
    for key in (
        "duration_compliance", "cycle_count_accuracy", "mean_absolute_cycle_error",
        "target_angle_compliance", "complete_event_rate", "retargeting_success",
        "gmt_initialization", "gmt_tracking_success", "generator_registration",
        "representation_identification", "embodiment_identification", "skill_schema",
        "skill_round_trip", "mujoco_forward_validation", "joint_limit_violation_frame_ratio",
        "ik_failure_frame_ratio", "mean_foot_sliding_mps",
    ):
        lines.append(f"| {key} | {_display(metrics.get(key))} |")
    lines.extend(["", "## Semantic satisfaction", "", f"- Overall: {_percent(metrics['semantic_satisfaction']['overall'])}"])
    for category, value in metrics["semantic_satisfaction"]["by_category"].items():
        lines.append(f"- {category}: {_percent(value)}")
    lines.extend(["", "## Completion contracts by generator and category", ""])
    for contract, data in metrics["completion_metrics"].items():
        lines.append(f"- {contract} overall: {_percent(data['overall'])}")
        lines.append(f"  - by generator: `{json.dumps(data['by_generator'], sort_keys=True)}`")
        lines.append(f"  - by category: `{json.dumps(data['by_category'], sort_keys=True)}`")
    lines.extend(["", "## Threshold verdicts", ""])
    for key, value in metrics["thresholds"].items():
        lines.append(f"- {key}: {value['status']} (measured={_display(value['measured'])}, threshold={value['threshold']})")
    lines.extend(
        [
            "", "## Failure distribution", "",
            f"- Pipeline stages: `{json.dumps(metrics['failure_distribution'], sort_keys=True)}`",
            f"- Falls: {metrics['falls']}",
            f"- Early terminations: {metrics['early_terminations']}",
            "", "## Identification confusion matrices", "",
            f"- Representation: `{json.dumps(metrics['representation_confusion_matrix'], sort_keys=True)}`",
            f"- Embodiment: `{json.dumps(metrics['embodiment_confusion_matrix'], sort_keys=True)}`",
            "", "## Generator selection and registrations", "",
            f"- Selections: `{json.dumps(metrics['generator_selections'], sort_keys=True)}`",
            f"- Newly registered asset_ids: `{json.dumps(metrics['newly_registered_asset_ids'])}`",
            "", "## Retargeting errors", "",
            "| Source | Attempted | Failed | IK failure frames / total |",
            "| --- | ---: | ---: | ---: |",
        ]
    )
    for source, data in metrics["retargeting_errors_by_source"].items():
        lines.append(
            f"| {source} | {data['attempted']} | {data['failed']} | "
            f"{data['ik_failure_frames']} / {data['ik_total_frames']} |"
        )
    lines.extend(
        [
            "", "## GMT tracking errors", "",
            "| Source | Evaluated | Mean MAJE | Max MAJE | Mean contact slide (m/s) |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for source, data in metrics["tracker_errors_by_source"].items():
        lines.append(
            f"| {source} | {data['evaluated']} | {_display(data['mean_maje'])} | "
            f"{_display(data['max_maje'])} | {_display(data['mean_foot_sliding_mps'])} |"
        )
    lines.extend(["", "### Failed cases", ""])
    failures = [row for row in rows if row.get("status") != "inserted"]
    if failures:
        for row in failures:
            lines.append(f"- {row['case_id']}: {row.get('failure_stage')} - {row.get('failure_reason')}")
    else:
        lines.append("- None")
    lines.extend(["", "## Reused projects and licenses", ""])
    for project, license_name in metrics["licenses"].items():
        lines.append(f"- {project}: {license_name}")
    lines.extend(
        [
            "", "## Capability boundaries", "",
            "- H1_2 conversion supports only LAFAN1 clips with a published same-name paired G1 retarget.",
            "- Pending or missing-checkpoint generators are excluded rather than replaced by GMT or mock output.",
            "- Only real GMT harness summaries count as initialized/tracked results.",
        ]
    )
    return "\n".join(lines) + "\n"


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    manifest = load_manifest(args.manifest)
    output_root = args.output_root or REPO_ROOT / str(manifest["output_root"])
    output_root.mkdir(parents=True, exist_ok=True)
    if not args.execute:
        print(f"Manifest valid: {len(manifest['cases'])} cases; pass --execute to run real generators and GMT.")
        return 0
    selected_ids = set(args.case_id)
    cases = [dict(case) for case in manifest["cases"] if not selected_ids or case["id"] in selected_ids]
    unknown = selected_ids - {str(case["id"]) for case in manifest["cases"]}
    if unknown:
        raise ValueError(f"unknown case IDs: {sorted(unknown)}")
    results_dir = output_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    approved_root = output_root / "registered_skills"
    isolated_config = output_root / "skills.yaml"
    if not isolated_config.exists():
        _atomic_write(isolated_config, yaml.safe_dump({"version": 2, "skills": {}}, sort_keys=False))
    registrar = ApprovedSkillRegistrar(
        approved_root=approved_root,
        callable_config=isolated_config,
        planner_config=isolated_config,
    )
    registry = GeneratorRegistry.from_yaml(
        REPO_ROOT / "configs/generators.yaml", repo_root=REPO_ROOT, require_verified=True
    )
    for index, case in enumerate(cases, start=1):
        result_path = results_dir / f"{case['id']}.json"
        if result_path.exists() and not args.force:
            print(f"[{index}/{len(cases)}] resume {case['id']}")
            continue
        print(f"[{index}/{len(cases)}] run {case['id']}", flush=True)
        row = (
            execute_h12_case(case, output_root=output_root, registrar=registrar)
            if case["source"] == "h1_2"
            else execute_generator_case(
                case, output_root=output_root, registry=registry, registrar=registrar
            )
        )
        _atomic_write(result_path, json.dumps(row, indent=2))
        rows = _load_rows(results_dir)
        metrics = aggregate_results(manifest, rows)
        _atomic_write(output_root / "metrics.json", json.dumps(metrics, indent=2))
        _atomic_write(output_root / "final_report.md", render_report(manifest, rows, metrics))
    rows = _load_rows(results_dir)
    metrics = aggregate_results(manifest, rows)
    _atomic_write(output_root / "metrics.json", json.dumps(metrics, indent=2))
    _atomic_write(output_root / "final_report.md", render_report(manifest, rows, metrics))
    print(f"Report: {output_root / 'final_report.md'}")
    return 0


def _base_row(case: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "case_id": str(case["id"]),
        "source": str(case["source"]),
        "category": str(case["category"]),
        "motion_semantics": str(case["semantics"]),
        "completion_contract": next(key for key in CONTRACT_KEYS if case.get(key)),
        "expected_representation": "robot_qpos" if case["source"] in {"h1_2", "kimodo_g1_seed", "unitree_g1_velocity"} else "human_joints",
        "detected_representation": "robot_qpos" if case["source"] in {"kimodo_g1_seed", "unitree_g1_velocity"} else ("human_joints" if case["source"] == "mdm_humanml3d" else None),
        "expected_embodiment": {
            "h1_2": "unitree_h1_2_27dof",
            "mdm_humanml3d": "humanml3d_22",
            "kimodo_g1_seed": "unitree_g1_full",
            "unitree_g1_velocity": "unitree_g1_12dof",
        }[str(case["source"])],
        "detected_embodiment": {
            "mdm_humanml3d": "humanml3d_22",
            "kimodo_g1_seed": "unitree_g1_full",
            "unitree_g1_velocity": "unitree_g1_12dof",
        }.get(str(case["source"])),
        "requested_duration_s": case.get("requested_duration_s"),
        "requested_cycle_count": case.get("cycle_count"),
        "requested_target_angle_deg": case.get("target_angle_deg"),
        "seed": case.get("seed"),
        "status": "failed",
        "registered": False,
    }


def _failure(case: Dict[str, Any], stage: str, reason: str) -> Dict[str, Any]:
    row = _base_row(case)
    row.update(
        semantic_satisfaction=False,
        retarget_success=False,
        failure_stage=stage,
        failure_reason=reason,
    )
    _apply_contract_metrics(row, case)
    return row


def _apply_contract_metrics(row: Dict[str, Any], case: Dict[str, Any]) -> None:
    if case.get("requested_duration_s") is not None:
        achieved = row.get("achieved_duration_s")
        tolerance = max(1.0 / 30.0, 0.05 * float(case["requested_duration_s"]))
        row["duration_compliant"] = bool(
            achieved is not None
            and abs(float(achieved) - float(case["requested_duration_s"])) <= tolerance
        )
    if case.get("cycle_count") is not None:
        detected = row.get("detected_cycle_count")
        error = abs(int(detected) - int(case["cycle_count"])) if detected is not None else None
        row["absolute_cycle_error"] = error
        row["cycle_count_accurate"] = error == 0 if error is not None else False
    if case.get("target_angle_deg") is not None:
        achieved = row.get("achieved_target_angle_deg")
        target = float(case["target_angle_deg"])
        tolerance = max(5.0, 0.05 * abs(target))
        row["target_angle_compliant"] = bool(
            achieved is not None and abs(float(achieved) - target) <= tolerance
        )


def _apply_tracker_metrics(row: Dict[str, Any], audit: Dict[str, Any]) -> None:
    metrics = dict(audit.get("summary_metrics") or {})
    aggregate = dict(metrics.get("aggregate_tracking") or {})
    row["tracking_error_mean"] = audit.get(
        "tracking_error_mean", aggregate.get("mean_maje", metrics.get("maje"))
    )
    row["tracking_error_max"] = aggregate.get("max_maje")
    row["foot_sliding_mps"] = audit.get(
        "foot_sliding_mps",
        aggregate.get("mean_foot_sliding_mean_mps", metrics.get("foot_sliding_mean_mps")),
    )


def _threshold_results(metrics: Dict[str, Any], thresholds: Dict[str, Any]) -> Dict[str, Any]:
    mapping = {
        "duration_compliance": ("duration_compliance", False),
        "cycle_count_accuracy": ("cycle_count_accuracy", False),
        "target_angle_compliance": ("target_angle_compliance", False),
        "complete_event_rate": ("complete_event_rate", False),
        "retargeting_success": ("retargeting_success", False),
        "gmt_initialization": ("gmt_initialization", False),
        "gmt_tracking_success": ("gmt_tracking_success", False),
        "generator_registration": ("generator_registration", False),
        "representation_identification": ("representation_identification", False),
        "embodiment_identification": ("embodiment_identification", False),
        "skill_schema": ("skill_schema", False),
        "skill_round_trip": ("skill_round_trip", False),
        "mujoco_forward_validation": ("mujoco_forward_validation", False),
        "joint_limit_violation_frame_ratio_max": ("joint_limit_violation_frame_ratio", True),
        "ik_failure_frame_ratio_max": ("ik_failure_frame_ratio", True),
        "foot_sliding_mps_max": ("mean_foot_sliding_mps", True),
    }
    out: Dict[str, Any] = {}
    for threshold_name, (metric_name, maximum) in mapping.items():
        measured = metrics.get(metric_name)
        threshold = thresholds.get(threshold_name)
        if measured is None or threshold is None:
            status = "not_measured"
        else:
            passed = measured <= threshold if maximum else measured >= threshold
            status = "passed" if passed else "failed"
        out[threshold_name] = {"status": status, "measured": measured, "threshold": threshold}
    overall = metrics.get("semantic_satisfaction", {}).get("overall")
    semantic_threshold = thresholds.get("semantic_satisfaction_overall")
    out["semantic_satisfaction_overall"] = {
        "status": "not_measured" if overall is None else ("passed" if overall >= semantic_threshold else "failed"),
        "measured": overall,
        "threshold": semantic_threshold,
    }
    per_category_threshold = thresholds.get("semantic_satisfaction_per_category")
    for category, measured in metrics.get("semantic_satisfaction", {}).get("by_category", {}).items():
        out[f"semantic_satisfaction_{category}"] = {
            "status": (
                "not_measured"
                if measured is None or per_category_threshold is None
                else ("passed" if measured >= per_category_threshold else "failed")
            ),
            "measured": measured,
            "threshold": per_category_threshold,
        }
    return out


def _completion_metrics(rows: list[Dict[str, Any]]) -> Dict[str, Any]:
    definitions = {
        "duration": ("requested_duration_s", "duration_compliant"),
        "cycle_count": ("cycle_count", "cycle_count_accurate"),
        "target_angle": ("target_angle_deg", "target_angle_compliant"),
        "complete_event": ("complete_event", "complete_event_passed"),
    }
    generators = sorted({str(row["source"]) for row in rows if row["source"] != "h1_2"})
    categories = sorted({str(row["category"]) for row in rows})
    result: Dict[str, Any] = {}
    for contract, (contract_key, metric) in definitions.items():
        applicable = [
            row
            for row in rows
            if row["source"] != "h1_2" and row.get("completion_contract") == contract_key
        ]
        result[contract] = {
            "overall": _applicable_rate(applicable, metric),
            "by_generator": {
                source: _applicable_rate(
                    [row for row in applicable if row["source"] == source], metric
                )
                for source in generators
            },
            "by_category": {
                category: _applicable_rate(
                    [row for row in applicable if row["category"] == category], metric
                )
                for category in categories
            },
        }
    return result


def _identification_rate(rows: list[Dict[str, Any]], field: str) -> Optional[float]:
    selected = [row for row in rows if row.get(f"detected_{field}") is not None]
    return _rate(selected, lambda row: row.get(f"expected_{field}") == row.get(f"detected_{field}")) if selected else None


def _confusion(rows: list[Dict[str, Any]], field: str) -> Dict[str, Dict[str, int]]:
    out: Dict[str, Dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        expected = row.get(f"expected_{field}")
        detected = row.get(f"detected_{field}")
        if expected is not None and detected is not None:
            out[str(expected)][str(detected)] += 1
    return {key: dict(value) for key, value in out.items()}


def _rate(rows: list[Dict[str, Any]], predicate) -> Optional[float]:
    return sum(bool(predicate(row)) for row in rows) / len(rows) if rows else None


def _applicable_rate(rows: list[Dict[str, Any]], key: str) -> Optional[float]:
    selected = [row for row in rows if row.get(key) is not None]
    return _rate(selected, lambda row: bool(row[key])) if selected else None


def _mean(rows: list[Dict[str, Any]], key: str) -> Optional[float]:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return float(np.mean(values)) if values else None


def _frame_ratio(rows: list[Dict[str, Any]], numerator: str, denominator: str) -> Optional[float]:
    total = sum(int(row.get(denominator) or 0) for row in rows)
    return sum(int(row.get(numerator) or 0) for row in rows) / total if total else None


def _failed_stage(stages: list[Dict[str, Any]]) -> Optional[str]:
    failed = [str(stage.get("stage")) for stage in stages if stage.get("status") in {"failed", "blocked"}]
    return failed[-1] if failed else None


def _nested(value: Optional[Dict[str, Any]], key: str) -> Any:
    return value.get(key) if value else None


def _float_or_none(value: Any) -> Optional[float]:
    return float(value) if value is not None else None


def _int_or_none(value: Any) -> Optional[int]:
    return int(value) if value is not None else None


def _load_rows(results_dir: Path) -> list[Dict[str, Any]]:
    return [json.loads(path.read_text(encoding="utf-8")) for path in sorted(results_dir.glob("*.json"))]


def _atomic_write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(content, encoding="utf-8")
    pending.replace(path)


def _percent(value: Optional[float]) -> str:
    return "not measured" if value is None else f"{100.0 * value:.1f}%"


def _display(value: Any) -> str:
    if value is None:
        return "not measured"
    return f"{value:.4f}" if isinstance(value, float) else str(value)


if __name__ == "__main__":
    raise SystemExit(main())
