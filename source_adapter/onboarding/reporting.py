"""Report serialization for motion-source onboarding."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional


FAILURE_STAGES = (
    "unlabeled_clip",
    "adapter_required",
    "retarget_route_unavailable",
    "source_incompatible",
    "source_semantics_uncertain",
    "qpos_validation_failed",
    "runtime_failed",
    "contract_failed",
    "import_failed",
)


@dataclass
class MotionSourceOnboardingRunResult:
    summary_path: str
    summary_csv_path: str
    summary_md_path: str
    failed_clips_path: str
    per_clip_root: str
    source_profile_path: str
    adapter_decision_path: str
    deepseek_plan_path: str
    skill_root: str


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def write_csv(path: Path, rows: List[Dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    key: json.dumps(value, sort_keys=True)
                    if isinstance(value, (dict, list, tuple))
                    else value
                    for key, value in row.items()
                }
            )
    return path


def write_summary_md(path: Path, summary: Dict[str, Any]) -> Path:
    lines = [
        "# Motion Source Onboarding",
        "",
        f"- discovered clips: {summary['totals']['discovered_clips']}",
        f"- imported clips: {summary['totals']['imported_clips']}",
        f"- manual contract review clips: {summary['totals']['manual_contract_review_clips']}",
        f"- unlabeled clips: {summary['totals']['unlabeled_clips']}",
        f"- failed clips: {summary['totals']['failed_clips']}",
        f"- apply: {summary['apply']}",
        f"- validate_runtime: {summary['validate_runtime']}",
        "",
        "## Failure Counts",
        "",
        *[f"- {stage}: {summary['failure_counts'].get(stage, 0)}" for stage in FAILURE_STAGES],
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def failure_row(
    *,
    clip_path: Path,
    source_clip_id: Optional[str],
    action_id: Optional[str],
    display_name: Optional[str],
    route: Optional[str],
    adapter_id: Optional[str],
    failure_stage: str,
    failure_reason: str,
    source_hash: str,
    per_clip_report_path: Path,
) -> Dict[str, Any]:
    return {
        "source_path": str(clip_path),
        "source_clip_id": source_clip_id,
        "action_id": action_id,
        "display_name": display_name,
        "route": route,
        "adapter_id": adapter_id,
        "final_status": "failed",
        "failure_stage": failure_stage,
        "failure_reason": failure_reason,
        "imported_asset_path": None,
        "source_hash": source_hash,
        "runtime_metrics": {},
        "source_metadata": {},
        "per_clip_report_path": str(per_clip_report_path),
    }
