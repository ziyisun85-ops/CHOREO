"""Batch GMT tracker validation for existing Skill assets."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
from fnmatch import fnmatch
import json
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.skill import load_skill  # noqa: E402
from scripts.validation import view_skill_mujoco as viewer  # noqa: E402


def _split_patterns(value: Optional[str]) -> list[str]:
    if value in (None, ""):
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _matches_any(value: str, patterns: Iterable[str]) -> bool:
    patterns = list(patterns)
    if not patterns:
        return True
    return any(fnmatch(value, pattern) for pattern in patterns)


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns: List[str] = []
    for row in rows:
        for key in row:
            if key not in columns:
                columns.append(key)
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
    return str(path)


def _write_json(path: Path, payload: Dict[str, Any]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return str(path)


def _runtime_valid(metrics: Dict[str, Any], failure_reason: Optional[str]) -> bool:
    return (
        str(metrics.get("clip_completion_status") or "") == "completed"
        and not bool(metrics.get("fell"))
        and not bool(metrics.get("safety_trigger_errors") or [])
        and int(metrics.get("joint_limit_violations") or 0) == 0
        and not str(failure_reason or "").strip()
    )


def _quality_block(metrics: Dict[str, Any], failure_reason: Optional[str]) -> Dict[str, Any]:
    return {
        "runtime_valid": _runtime_valid(metrics, failure_reason),
        "tracking_error_mean": metrics.get("tracking_error_mean"),
        "tracking_error_max": metrics.get("tracking_error_max"),
        "foot_slip_score": dict(metrics.get("foot_slip") or {}).get("total"),
        "safety_status": str(metrics.get("safety_trigger_status") or "unknown"),
        "completion_status": str(metrics.get("clip_completion_status") or "unknown"),
        "runtime_duration_s": metrics.get("rollout_duration_s"),
        "fell": bool(metrics.get("fell")),
        "failure_reason": failure_reason,
    }


def _apply_update(asset, metrics: Dict[str, Any], failure_reason: Optional[str]) -> None:
    entry_dir = Path(asset.root) / asset.asset_id
    metadata_path = entry_dir / "metadata.yaml"
    tracker_audit_path = entry_dir / "tracker_audit.json"

    metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
    quality = dict(metadata.get("quality") or {})
    quality.update(_quality_block(metrics, failure_reason))
    metadata["quality"] = quality
    metadata_path.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")

    tracker_audit = json.loads(tracker_audit_path.read_text(encoding="utf-8") or "{}")
    gmt_g1 = dict(tracker_audit.get("gmt_g1") or {})
    gmt_g1.update(
        {
            "status": "runtime_valid" if _runtime_valid(metrics, failure_reason) else "failed",
            "source": "batch_track_skill",
            "runtime_metrics": dict(metrics),
            "failure_reason": failure_reason,
        }
    )
    tracker_audit["gmt_g1"] = gmt_g1
    tracker_audit_path.write_text(json.dumps(tracker_audit, indent=2), encoding="utf-8")


def discover_batch_assets(
    roots: Iterable[str | Path],
    *,
    include: str = "*",
    exclude: Optional[str] = None,
    limit: Optional[int] = None,
) -> List[viewer.ViewSkillAsset]:
    include_patterns = _split_patterns(include) or ["*"]
    exclude_patterns = _split_patterns(exclude)
    assets: List[viewer.ViewSkillAsset] = []
    for root_value in roots:
        root = Path(root_value)
        if not root.exists():
            continue
        for entry_dir in sorted(path for path in root.iterdir() if path.is_dir()):
            asset_id = entry_dir.name
            if not _matches_any(asset_id, include_patterns):
                continue
            if exclude_patterns and _matches_any(asset_id, exclude_patterns):
                continue
            if not (entry_dir / "metadata.yaml").exists() or not (entry_dir / "qpos.npy").exists():
                continue
            motion = load_skill(str(root), asset_id)
            assets.append(
                viewer.ViewSkillAsset(
                    asset_id=asset_id,
                    action_id=motion.name,
                    source_clip_id=viewer._source_clip_id(motion.source.metadata),
                    fps=float(motion.fps),
                    num_frames=int(motion.num_frames),
                    motion=motion,
                )
            )
            setattr(assets[-1], "root", str(root))
            if limit is not None and len(assets) >= int(limit):
                return assets
    return assets


def run_batch_track_skill(
    *,
    roots: Iterable[str | Path],
    report_root: str | Path,
    apply: bool = False,
    include: str = "*",
    exclude: Optional[str] = None,
    limit: Optional[int] = None,
    runtime_config_path: str | Path = "configs/harness.yaml",
    review_runner: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    assets = discover_batch_assets(
        roots,
        include=include,
        exclude=exclude,
        limit=limit,
    )
    runner = None
    rows: List[Dict[str, Any]] = []
    try:
        if assets and review_runner is None:
            runner = viewer._default_runner_factory(runtime_config_path)(False)
        for asset in assets:
            try:
                result = (
                    review_runner(asset, runtime_config_path=runtime_config_path, runner=runner)
                    if review_runner is not None
                    else viewer.run_tracking_review(
                        asset,
                        runner=runner,
                        runtime_config_path=runtime_config_path,
                        speed=1.0,
                        console=False,
                    )
                )
                metrics = dict(result.get("validation_metrics") or {})
                track_result = result.get("track_result")
                failure_reason = (
                    getattr(track_result, "failed_reason", None)
                    or (None if str(metrics.get("clip_completion_status") or "") == "completed" else str(result.get("final_status") or "failed"))
                )
                runtime_valid = _runtime_valid(metrics, failure_reason)
                row = {
                    "root": getattr(asset, "root", ""),
                    "asset_id": asset.asset_id,
                    "action_id": asset.action_id,
                    "source_clip_id": asset.source_clip_id,
                    "completed": str(metrics.get("clip_completion_status") or "") == "completed",
                    "failed": not runtime_valid,
                    "fell": bool(metrics.get("fell")),
                    "safety_trigger": str(metrics.get("safety_trigger_status") or "unknown"),
                    "tracking_error_mean": metrics.get("tracking_error_mean"),
                    "tracking_error_max": metrics.get("tracking_error_max"),
                    "runtime_duration_s": metrics.get("rollout_duration_s"),
                    "failure_reason": failure_reason,
                    "runtime_valid": runtime_valid,
                }
                rows.append(row)
                if apply:
                    _apply_update(asset, metrics, failure_reason)
            except Exception as exc:  # noqa: BLE001
                rows.append(
                    {
                        "root": getattr(asset, "root", ""),
                        "asset_id": asset.asset_id,
                        "action_id": asset.action_id,
                        "source_clip_id": asset.source_clip_id,
                        "completed": False,
                        "failed": True,
                        "fell": None,
                        "safety_trigger": "error",
                        "tracking_error_mean": None,
                        "tracking_error_max": None,
                        "runtime_duration_s": None,
                        "failure_reason": str(exc),
                        "runtime_valid": False,
                    }
                )
    finally:
        split_viewer = getattr(runner, "split_viewer", None)
        if split_viewer is not None and hasattr(split_viewer, "close"):
            split_viewer.close()

    summary = {
        "roots": [str(Path(root)) for root in roots],
        "apply": bool(apply),
        "total_assets": len(rows),
        "runtime_valid": sum(1 for row in rows if row["runtime_valid"]),
        "failed": sum(1 for row in rows if not row["runtime_valid"]),
    }
    report_dir = Path(report_root)
    passed_rows = [row for row in rows if row["runtime_valid"]]
    failed_rows = [row for row in rows if not row["runtime_valid"]]
    summary_json = _write_json(report_dir / "summary.json", {"summary": summary, "rows": rows})
    summary_csv = _write_csv(report_dir / "summary.csv", rows)
    passed_csv = _write_csv(report_dir / "passed.csv", passed_rows)
    failed_csv = _write_csv(report_dir / "failed.csv", failed_rows)
    return {
        "summary": summary,
        "rows": rows,
        "summary_json": summary_json,
        "summary_csv": summary_csv,
        "passed_csv": passed_csv,
        "failed_csv": failed_csv,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--roots", nargs="+", required=True)
    parser.add_argument("--report-root", required=True)
    parser.add_argument("--apply", action="store_true")
    parser.add_argument("--include", default="*")
    parser.add_argument("--exclude", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--runtime-config", default="configs/harness.yaml")
    args = parser.parse_args()

    result = run_batch_track_skill(
        roots=args.roots,
        report_root=args.report_root,
        apply=args.apply,
        include=args.include,
        exclude=args.exclude,
        limit=args.limit,
        runtime_config_path=args.runtime_config,
    )
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
