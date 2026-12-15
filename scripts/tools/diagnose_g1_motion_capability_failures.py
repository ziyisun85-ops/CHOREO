from __future__ import annotations

import hashlib
import json
import math
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.generation.tracker_audit import gmt_tracker_audit
from source_adapter.skill import load_skill, save_skill
from source_adapter.diffusion.diffusion_motion import (
    DiffusionMotionAdapter,
    DiffusionSourceConfig,
)
from source_adapter.diffusion.gmr_retarget import GMRRetargetAdapter
from scripts.tools.benchmark_g1_motion_capability import (
    _materialize_sample_config,
    load_benchmark_config,
)


FOCUS_ACTIONS = ("crouch_down", "kick_forward", "kick_sideways")
FAILURE_FAMILIES = {
    "crouch_down": "support transition",
    "half_squat": "support transition",
    "squat": "support transition",
    "stand_up": "support transition",
    "kick_forward": "single-leg swing",
    "kick_sideways": "single-leg swing",
    "raise_both_arms": "upper body / torso",
    "twist_torso_left": "upper body / torso",
    "bend_forward": "upper body / torso",
    "walk_backward": "locomotion reversal",
}
OLD_CONFIGS = {
    "crouch_down": REPO_ROOT / "configs" / "sources" / "diffusion_full_body_crouch_subclip_gmr.yaml",
    "kick_forward": REPO_ROOT / "configs" / "sources" / "diffusion_full_body_kick_subclip_gmr.yaml",
}
OLD_RAW = {
    "crouch_down": REPO_ROOT / "outputs" / "validation" / "gmr_mdm_prompt_probes" / "crouch_results.npy",
    "kick_forward": REPO_ROOT / "outputs" / "validation" / "gmr_mdm_prompt_probes" / "kick_results.npy",
}
BENCHMARK_ROOT = REPO_ROOT / "outputs" / "benchmarks" / "g1_motion_capability_v1"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact_summary(
    *,
    label: str,
    raw_path: Path,
    config_path: Optional[Path],
    sample_config_path: Path,
    seed: int,
) -> Dict[str, Any]:
    source_cfg = yaml.safe_load(sample_config_path.read_text(encoding="utf-8"))
    base_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8")) if config_path and config_path.exists() else {}
    retarget = source_cfg.get("retargeting", {}) or {}
    generation = source_cfg.get("generation", {}) or {}
    model = source_cfg.get("model", {}) or {}
    return {
        "label": label,
        "prompt": generation.get("prompt"),
        "seed": int(seed),
        "raw_output_sha256": _sha256(raw_path),
        "model_name": model.get("name"),
        "checkpoint_path": model.get("checkpoint_path"),
        "model_repository": model.get("repository"),
        "source_config": str(sample_config_path.resolve()),
        "resolved_source_config": str(config_path.resolve()) if config_path and config_path.exists() else None,
        "retarget_profile": retarget.get("retarget_profile"),
        "gmr_ik_config": str(
            GMRRetargetAdapter(repo_root=REPO_ROOT).ik_config_by_source_format["mdm_results_npy"]
        ),
        "input_fps": float((source_cfg.get("output", {}) or {}).get("fps", 0.0) or 0.0),
        "output_fps": float(retarget.get("output_fps", 0.0) or 0.0),
        "frame_count": int(np.asarray(np.load(raw_path, allow_pickle=True).item()["motion"]).shape[-1]),
        "warm_start": "stable_stand_bridge blend for 30 frames",
        "root_initialization": "reset_to_reference_frame(reference frame 0) via tracker audit harness",
        "replay_setup": "MuJoCo forward pass over exported qpos before tracker audit",
        "tracker_audit_settings": {
            "source_type": "diffusion_generated",
            "control_dt": 0.02,
            "fall_min_root_height": 0.20,
            "capture_step_trace": False,
        },
        "gmr_revision": (base_cfg.get("retargeting", {}) or {}).get("gmr_revision"),
    }


def _run_direct_window(raw_path: Path, *, skill_name: str) -> Dict[str, Any]:
    adapter = GMRRetargetAdapter(repo_root=REPO_ROOT)
    result = adapter.retarget(
        source_motion=raw_path,
        source_format="mdm_results_npy",
        target_robot="g1_23dof",
        output_fps=30.0,
        skill_name=skill_name,
        start_frame=20,
        end_frame=60,
    )
    if result["status"] != "ok":
        return {
            "status": str(result["reason"]),
            "audit_status": None,
            "diagnostics": result.get("diagnostics") or {},
        }
    with tempfile.TemporaryDirectory(prefix="g1_cap_diag_direct_") as td:
        library_root = Path(td) / "library"
        save_skill(result["skill"], str(library_root))
        audit = gmt_tracker_audit(
            str(library_root),
            result["skill"].name,
            repo_root=REPO_ROOT,
            source_type="diffusion_generated",
            fps=float(result["skill"].fps),
            timeout=600.0,
        )
    return {
        "status": "tracked" if audit.get("passed", False) else str(audit.get("reason") or audit.get("status")),
        "audit_status": audit.get("status"),
        "diagnostics": result.get("diagnostics") or {},
    }


def _run_benchmark_window(
    config: Dict[str, Any],
    *,
    action: Dict[str, Any],
    raw_path: Path,
    seed: int,
) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="g1_cap_diag_bench_") as td:
        td = Path(td)
        (td / "raw").mkdir(parents=True, exist_ok=True)
        _materialize_sample_config(
            config,
            action=action,
            config_path=td / "source_config.yaml",
            output_dir=td / "raw",
            seed=seed,
            start_frame=20,
            end_frame=60,
            skill_name_suffix="focused_diagnostic",
        )
        shutil.copy2(raw_path, td / "raw" / "results.npy")
        status = DiffusionMotionAdapter(
            DiffusionSourceConfig.from_yaml(str(td / "source_config.yaml"))
        ).convert_file(
            str(td / "raw" / "results.npy"),
            library_root=str(td / "library"),
            status_dir=str(td / "status"),
        )
    audit = (status.get("diagnostics") or {}).get("tracker_audit") or {}
    return {
        "status": "tracked" if audit.get("passed", False) else str(status.get("reason") or audit.get("reason") or audit.get("status") or status.get("status")),
        "audit_status": audit.get("status"),
        "diagnostics": status.get("diagnostics") or {},
    }


def _joint_violation(dof: np.ndarray, joint_limits: Dict[str, Any]) -> float:
    worst = 0.0
    for idx, joint_name in enumerate(joint_limits):
        lo, hi = joint_limits[joint_name]
        value = float(dof[idx])
        worst = max(worst, max(float(lo) - value, 0.0), max(value - float(hi), 0.0))
    return float(worst)


def _reference_step_metrics(motion, joint_limits: Dict[str, Any], fps: float) -> List[Dict[str, Any]]:
    qpos = np.asarray(motion.qpos, dtype=np.float32)
    qvel = np.asarray(motion.qvel, dtype=np.float32)
    out = []
    for idx in range(int(motion.num_frames)):
        pose_jump = 0.0 if idx == 0 else float(np.max(np.abs(qpos[idx] - qpos[idx - 1])))
        vel_jump = 0.0 if idx == 0 else float(np.max(np.abs(qvel[idx] - qvel[idx - 1])))
        out.append(
            {
                "reference_frame_index": int(idx),
                "reference_time_s": float(idx) / float(fps),
                "reference_root_height": float(qpos[idx, 2]),
                "reference_root_velocity_norm": float(np.linalg.norm(qvel[idx, 0:3])),
                "reference_joint_limit_violation": _joint_violation(qpos[idx, 7:], joint_limits),
                "reference_pose_jump": pose_jump,
                "reference_velocity_jump": vel_jump,
            }
        )
    return out


def _dominant_failure(step_trace: List[Dict[str, Any]], failed_reason: str) -> Dict[str, Any]:
    first_margin = next((step for step in step_trace if float(step.get("success_margin", 1.0)) < 0.0), None)
    first_tilt = next(
        (
            step
            for step in step_trace
            if max(abs(float(step.get("base_roll", 0.0))), abs(float(step.get("base_pitch", 0.0)))) > 1.0
        ),
        None,
    )
    first_maje = next((step for step in step_trace if float(step.get("maje", 0.0)) > 0.2), None)
    candidates = []
    if first_margin is not None:
        candidates.append(("fall_margin", int(first_margin["step"])))
    if first_tilt is not None:
        candidates.append(("tilt_exceeded", int(first_tilt["step"])))
    if first_maje is not None:
        candidates.append(("tracking_error", int(first_maje["step"])))
    if candidates:
        criterion, frame = sorted(candidates, key=lambda item: item[1])[0]
        return {"criterion": criterion, "frame": int(frame)}
    return {"criterion": failed_reason or "tracker_audit_failed", "frame": int(step_trace[-1]["step"]) if step_trace else None}


def _max_metric(step_trace: List[Dict[str, Any]], criterion: str) -> str:
    if not step_trace:
        return ""
    if criterion == "fall_margin":
        value = min(float(step.get("success_margin", 0.0)) for step in step_trace)
        return f"min_success_margin={value:.3f}"
    if criterion == "tilt_exceeded":
        value = max(
            max(abs(float(step.get("base_roll", 0.0))), abs(float(step.get("base_pitch", 0.0))))
            for step in step_trace
        )
        return f"max_roll_pitch={value:.3f}"
    if criterion == "tracking_error":
        value = max(float(step.get("maje", 0.0)) for step in step_trace)
        return f"max_maje={value:.3f}"
    return criterion


def _rerun_failure_diagnostic(config: Dict[str, Any], row: Dict[str, Any]) -> Dict[str, Any]:
    action_id = str(row["action_id"])
    sample_dir = Path(row["artifact_directory"])
    raw_path = sample_dir / "raw" / "results.npy"
    action = next(item for item in config["suites"]["core"] if str(item["action_id"]) == action_id)
    direct = GMRRetargetAdapter(repo_root=REPO_ROOT)
    result = direct.retarget(
        source_motion=raw_path,
        source_format="mdm_results_npy",
        target_robot="g1_23dof",
        output_fps=30.0,
        skill_name=f"{action_id}_diagnostic_full_clip",
    )
    assert result["status"] == "ok", (action_id, result["reason"])
    diag_root = sample_dir / "diagnostics"
    diag_root.mkdir(parents=True, exist_ok=True)
    library_root = diag_root / "full_clip_library"
    if library_root.exists():
        shutil.rmtree(library_root)
    save_skill(result["skill"], str(library_root))
    audit = gmt_tracker_audit(
        str(library_root),
        result["skill"].name,
        repo_root=REPO_ROOT,
        source_type="diffusion_generated",
        fps=float(result["skill"].fps),
        timeout=600.0,
        capture_step_trace=True,
    )
    failed = list(audit.get("failed_segment_results") or [])
    failed_result = dict(failed[0] if failed else {})
    step_trace = list((failed_result.get("diagnostics") or {}).get("step_trace") or [])
    reference = _reference_step_metrics(result["skill"], result["joint_limits"], float(result["skill"].fps))
    per_frame = []
    for step in step_trace:
        ref_idx = int(round(float(step["sim_time_s"]) * float(result["skill"].fps)))
        ref_idx = max(0, min(ref_idx, len(reference) - 1))
        enriched = {
            **step,
            **reference[ref_idx],
            "failed_reason": failed_result.get("failed_reason"),
            "both_feet_contact": bool(step.get("foot_contacts", {}).get("left")) and bool(step.get("foot_contacts", {}).get("right")),
            "no_foot_contact": not bool(step.get("foot_contacts", {}).get("left")) and not bool(step.get("foot_contacts", {}).get("right")),
        }
        per_frame.append(enriched)
    dominant = _dominant_failure(per_frame, str(failed_result.get("failed_reason") or audit.get("reason") or ""))
    full_row = _load_json(sample_dir / "row.json")
    best_window = None
    if full_row.get("best_found_verified_subclip_start") is not None and full_row.get("best_found_verified_subclip_end") is not None:
        best_window = f"[{full_row['best_found_verified_subclip_start']}, {full_row['best_found_verified_subclip_end']})"
    payload = {
        "action_id": action_id,
        "prompt": row["prompt"],
        "failure_family": FAILURE_FAMILIES.get(action_id, "other"),
        "first_failure_frame": dominant["frame"],
        "dominant_criterion": dominant["criterion"],
        "max_metric": _max_metric(per_frame, dominant["criterion"]),
        "best_verified_window": best_window,
        "row_status": full_row.get("status"),
        "retarget_diagnostics": result.get("diagnostics") or {},
        "tracker_audit": audit,
        "per_frame": per_frame,
    }
    (diag_root / "failure_diagnostics.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> int:
    config = load_benchmark_config(REPO_ROOT / "configs" / "benchmarks" / "g1_motion_capability_v1.yaml")
    mdm_rows = _load_json(BENCHMARK_ROOT / "mdm_gmr_results.json")
    actions = {item["action_id"]: item for item in config["suites"]["core"]}
    comparisons = []
    for action_id in FOCUS_ACTIONS:
        sample_dir = BENCHMARK_ROOT / "samples" / action_id
        sample_cfg = sample_dir / "source_config.yaml"
        current_raw = sample_dir / "raw" / "results.npy"
        current = {
            "artifact": _artifact_summary(
                label="benchmark",
                raw_path=current_raw,
                config_path=None,
                sample_config_path=sample_cfg,
                seed=10,
            ),
            "direct_window": _run_direct_window(current_raw, skill_name=f"{action_id}_current_direct"),
            "benchmark_window": _run_benchmark_window(config, action=actions[action_id], raw_path=current_raw, seed=10),
        }
        previous = None
        note = ""
        if action_id in OLD_RAW:
            old_cfg = OLD_CONFIGS[action_id]
            previous = {
                "artifact": _artifact_summary(
                    label="historical_validation",
                    raw_path=OLD_RAW[action_id],
                    config_path=old_cfg,
                    sample_config_path=old_cfg,
                    seed=21 if action_id == "crouch_down" else 22,
                ),
                "direct_window": _run_direct_window(OLD_RAW[action_id], skill_name=f"{action_id}_old_direct"),
                "benchmark_window": _run_benchmark_window(
                    config,
                    action=actions[action_id],
                    raw_path=OLD_RAW[action_id],
                    seed=21 if action_id == "crouch_down" else 22,
                ),
            }
            if current["direct_window"]["status"] == previous["direct_window"]["status"] == "tracked":
                note = "same artifact tracks on both paths; old/new raw outputs differ"
            elif current["direct_window"]["status"] == current["benchmark_window"]["status"]:
                note = "paths agree on current artifact; discrepancy is source artifact variation"
        else:
            note = "no dedicated historical artifact; compared old direct mechanics against benchmark path on current artifact"
        comparisons.append({"action_id": action_id, "historical": previous, "benchmark": current, "note": note})
    (BENCHMARK_ROOT / "focus_action_comparisons.json").write_text(json.dumps(comparisons, indent=2), encoding="utf-8")

    failures = [dict(row) for row in mdm_rows if row.get("status") == "tracking_fail"]
    diagnostics = [_rerun_failure_diagnostic(config, row) for row in failures]
    lines = [
        "# G1 capability failure diagnosis",
        "",
        "## Focused [20,60) comparison",
        "",
    ]
    for item in comparisons:
        lines.append(f"- `{item['action_id']}`: {item['note']}")
    lines.extend(
        [
            "",
            "## Failure table",
            "",
            "| action | failure family | first failure frame | dominant criterion | max metric | best verified window | notes |",
            "| --- | --- | --- | --- | --- | --- | --- |",
        ]
    )
    for item in diagnostics:
        notes = []
        if item["action_id"] in {"crouch_down", "kick_sideways"} and item.get("best_verified_window"):
            notes.append("benchmark search previously missed an interior passing window")
        if item["action_id"] == "kick_forward":
            notes.append("benchmark artifact differs from old passing kick artifact")
        lines.append(
            "| {action} | {family} | {frame} | {criterion} | {metric} | {window} | {notes} |".format(
                action=item["action_id"],
                family=item["failure_family"],
                frame=item.get("first_failure_frame"),
                criterion=item.get("dominant_criterion"),
                metric=item.get("max_metric"),
                window=item.get("best_verified_window") or "",
                notes="; ".join(notes),
            )
        )
    (BENCHMARK_ROOT / "failure_diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("G1 capability failure diagnosis written.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
