from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sys
import traceback
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.gmt_motion_adapter import load_gmt_motion
from source_adapter.generation.tracker_audit import gmt_tracker_audit
from source_adapter.skill import load_skill, save_skill
from source_adapter.diffusion.diffusion_motion import (
    DiffusionMotionAdapter,
    DiffusionSourceConfig,
)
from source_adapter.diffusion.gmr_retarget import GMRRetargetAdapter
from source_adapter.qpos.qpos_clip import QposClipAdapter, role_for_skill
from task_plan.skill_registry import SkillSpec


REQUIRED_GMR_ROUTE_FIELDS = (
    "resolved_adapter",
    "resolved_adapter_class",
    "resolved_adapter_module",
    "retarget_profile",
    "retarget_backend",
)
REPORT_MDM_COLUMNS = [
    "action_id",
    "prompt",
    "suite",
    "group",
    "seed",
    "source_config",
    "resolved_adapter",
    "resolved_adapter_class",
    "resolved_adapter_module",
    "retarget_profile",
    "retarget_backend",
    "gmr_revision",
    "provenance_ok",
    "input_frames",
    "output_frames",
    "fps",
    "status",
    "full_clip_pass",
    "best_found_verified_subclip_start",
    "best_found_verified_subclip_end",
    "best_found_verified_subclip_frames",
    "best_found_verified_subclip_seconds",
    "first_failure_frame",
    "failure_stage",
    "failure_reason",
    "max_joint_limit_violation",
    "max_root_height_issue",
    "max_pose_jump",
    "max_velocity_jump",
    "max_foot_sliding",
    "finite_array_check",
    "replay_check",
    "tracker_audit_summary",
    "artifact_directory",
]
REPORT_GMT_COLUMNS = [
    "action_id",
    "suite",
    "source_path",
    "format",
    "frame_count",
    "fps",
    "discovery_source",
    "status",
    "full_clip_pass",
    "failure_stage",
    "failure_reason",
    "replay_check",
    "tracker_audit_summary",
    "artifact_directory",
]


def has_gmr_route_evidence(
    *,
    runtime_route: Optional[Dict[str, Any]],
    persisted_metadata: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    runtime_route = dict(runtime_route or {})
    persisted_metadata = dict(persisted_metadata or {})
    missing_runtime = [k for k in REQUIRED_GMR_ROUTE_FIELDS if not runtime_route.get(k)]
    missing_persisted = [k for k in REQUIRED_GMR_ROUTE_FIELDS if not persisted_metadata.get(k)]
    backend_ok = (
        runtime_route.get("retarget_backend") == "gmr"
        and persisted_metadata.get("retarget_backend") == "gmr"
    )
    return {
        "ok": not missing_runtime and not missing_persisted and backend_ok,
        "missing_runtime": missing_runtime,
        "missing_persisted": missing_persisted,
        "backend_ok": backend_ok,
    }


def extract_longest_valid_window(
    valid_frames: Iterable[bool],
    *,
    min_frames: int,
    fps: float,
) -> Optional[Dict[str, Any]]:
    flags = [bool(v) for v in valid_frames]
    best_start = -1
    best_len = 0
    cur_start = -1
    cur_len = 0
    for idx, flag in enumerate(flags):
        if flag:
            if cur_len == 0:
                cur_start = idx
            cur_len += 1
            if cur_len > best_len:
                best_start = cur_start
                best_len = cur_len
        else:
            cur_start = -1
            cur_len = 0
    if best_len < int(min_frames):
        return None
    return {
        "start_frame": int(best_start),
        "end_frame": int(best_start + best_len),
        "frames": int(best_len),
        "seconds": float(best_len) / float(fps),
    }


def classify_result(
    *,
    runtime_ok: bool,
    persisted_ok: bool,
    generation_ok: bool,
    retarget_ok: bool,
    replay_ok: bool,
    full_audit_ok: bool,
    verified_window: Optional[Dict[str, Any]],
) -> str:
    if not runtime_ok or not persisted_ok:
        return "source_route_fail"
    if not generation_ok:
        return "mdm_generation_fail"
    if not retarget_ok:
        return "retarget_fail"
    if not replay_ok:
        return "replay_fail"
    if full_audit_ok:
        return "full_clip_pass"
    if verified_window:
        return "verified_subclip_pass"
    return "tracking_fail"


def normalize_mdm_row_fields(row: Dict[str, Any]) -> Dict[str, Any]:
    for old_key, new_key in (
        ("longest_valid_subclip_start", "best_found_verified_subclip_start"),
        ("longest_valid_subclip_end", "best_found_verified_subclip_end"),
        ("longest_valid_subclip_frames", "best_found_verified_subclip_frames"),
        ("longest_valid_subclip_seconds", "best_found_verified_subclip_seconds"),
        ("longest_verified_subclip_start", "best_found_verified_subclip_start"),
        ("longest_verified_subclip_end", "best_found_verified_subclip_end"),
        ("longest_verified_subclip_frames", "best_found_verified_subclip_frames"),
        ("longest_verified_subclip_seconds", "best_found_verified_subclip_seconds"),
    ):
        if new_key not in row and old_key in row:
            row[new_key] = row.get(old_key)
        row.pop(old_key, None)
    return row


def load_benchmark_config(path: str | Path) -> Dict[str, Any]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise ValueError(f"benchmark config must be a mapping: {path}")
    suites = raw.get("suites") or {}
    if not isinstance(suites, dict):
        raise ValueError("benchmark config suites must be a mapping")
    normalized_suites = {}
    for suite_name, items in suites.items():
        if not isinstance(items, list):
            raise ValueError(f"suite {suite_name} must be a list")
        normalized_suites[str(suite_name)] = [dict(item) for item in items]
    return {
        **raw,
        "suites": normalized_suites,
    }


def discover_gmt_native_controls(
    config: Dict[str, Any],
    *,
    repo_root: Path,
) -> List[Dict[str, Any]]:
    discovered: List[Dict[str, Any]] = []
    seen: set[str] = set()
    discovery = dict(config.get("gmt_native_discovery") or {})
    for root_text in discovery.get("gmt_roots") or []:
        root = _resolve_path(repo_root, root_text)
        if root is None or not root.exists():
            continue
        for glob in discovery.get("motion_globs") or []:
            for path in sorted(root.glob(glob)):
                if not path.is_file():
                    continue
                key = str(path.resolve())
                if key in seen:
                    continue
                try:
                    motion = load_gmt_motion(str(path))
                except Exception:
                    continue
                if motion.dof_pos.shape[1] != 23:
                    continue
                discovered.append(
                    {
                        "action_id": path.stem,
                        "suite": "gmt_native",
                        "source_path": str(path.resolve()),
                        "format": "gmt_pkl",
                        "frame_count": int(motion.num_frames),
                        "fps": float(motion.fps),
                        "motions_root": str((root / "assets" / "motions").resolve()),
                        "discovery_source": "gmt_root",
                    }
                )
                seen.add(key)
    for root_text in discovery.get("skill_roots") or []:
        root = _resolve_path(repo_root, root_text)
        if root is None or not root.exists():
            continue
        for metadata_path in sorted(root.glob("*/metadata.yaml")):
            try:
                metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
            except Exception:
                continue
            source = metadata.get("source") or {}
            tracking = metadata.get("tracking") or {}
            trajectory = metadata.get("trajectory") or {}
            if source.get("type") == "diffusion_generated":
                continue
            if tracking.get("primary_tracker") != "gmt_g1":
                continue
            if trajectory.get("dof_order") != "gmt_g1_23":
                continue
            key = str(metadata_path.resolve())
            if key in seen:
                continue
            identity = metadata.get("identity") or {}
            discovered.append(
                {
                    "action_id": str(identity.get("name") or metadata_path.parent.name),
                    "suite": "gmt_native",
                    "source_path": str(metadata_path.parent.resolve()),
                    "format": "skill",
                    "frame_count": int(identity.get("num_frames", 0) or 0),
                    "fps": float(identity.get("fps", 0.0) or 0.0),
                    "library_root": str(root.resolve()),
                    "library_entry": metadata_path.parent.name,
                    "discovery_source": "assets/actions/skills",
                }
            )
            seen.add(key)
    return discovered


def render_capability_matrix(
    *,
    mdm_rows: List[Dict[str, Any]],
    gmt_rows: List[Dict[str, Any]],
    manifest: Dict[str, Any],
) -> str:
    mdm_counts = _status_counts(mdm_rows)
    gmt_counts = _status_counts(gmt_rows)
    lines = [
        "# G1 Motion Capability Matrix v1",
        "",
        "## Capability matrix",
        "",
        "| action_id | suite | group | status | full_clip_pass | resolved_adapter | provenance_ok |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in mdm_rows:
        lines.append(
            "| {action_id} | {suite} | {group} | {status} | {full_clip_pass} | {resolved_adapter} | {provenance_ok} |".format(
                action_id=row.get("action_id", ""),
                suite=row.get("suite", ""),
                group=row.get("group", ""),
                status=row.get("status", ""),
                full_clip_pass=row.get("full_clip_pass", False),
                resolved_adapter=row.get("resolved_adapter_class", "") or row.get("resolved_adapter", ""),
                provenance_ok=row.get("provenance_ok", False),
            )
        )
    lines.extend(
        [
            "",
            "## Counts by status",
            "",
        ]
    )
    for key in sorted(mdm_counts):
        lines.append(f"- MDM {key}: {mdm_counts[key]}")
    for key in sorted(gmt_counts):
        lines.append(f"- GMT-native {key}: {gmt_counts[key]}")
    for group in ("upper_body", "locomotion", "lower_body", "composite"):
        rows = [row for row in mdm_rows if row.get("group") == group]
        lines.extend(["", f"## {group.replace('_', '-').title()} summary", ""])
        if not rows:
            lines.append("- no rows")
            continue
        counts = _status_counts(rows)
        for key in sorted(counts):
            lines.append(f"- {key}: {counts[key]}")
    lines.extend(
        [
            "",
            "## GMT-native control summary",
            "",
            "| action_id | source | status |",
            "| --- | --- | --- |",
        ]
    )
    for row in gmt_rows:
        lines.append(
            f"| {row.get('action_id', '')} | {row.get('discovery_source', '')} | {row.get('status', '')} |"
        )
    mdm_failures = sum(1 for row in mdm_rows if row.get("status") not in {"full_clip_pass", "verified_subclip_pass"})
    gmt_failures = sum(1 for row in gmt_rows if row.get("status") != "full_clip_pass")
    lines.extend(
        [
            "",
            "## Diagnosis comparing GMT-native and MDM->GMR failures",
            "",
            f"- GMT-native failures: {gmt_failures}",
            f"- MDM->GMR failures: {mdm_failures}",
        ]
    )
    commands = manifest.get("commands", [])
    lines.extend(["", "## Reproducibility metadata", ""])
    for command in commands:
        lines.append(f"- `{command}`")
    for key in ("generated_at_utc", "python", "cwd", "config_path"):
        if manifest.get(key):
            lines.append(f"- {key}: `{manifest[key]}`")
    return "\n".join(lines) + "\n"


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    config_path = REPO_ROOT / "configs" / "benchmarks" / "g1_motion_capability_v1.yaml"
    config = load_benchmark_config(config_path)
    output_root = _resolve_path(REPO_ROOT, args.output_root or config["output_root"])
    assert output_root is not None
    output_root.mkdir(parents=True, exist_ok=True)

    manifest = _load_json(output_root / "manifest.json", default={})
    commands = list(manifest.get("commands") or [])
    command = _command_string(args)
    if command not in commands:
        commands.append(command)
    manifest.update(
        {
            "benchmark": str(config.get("benchmark_name", "g1_motion_capability_v1")),
            "config_path": str(config_path.resolve()),
            "cwd": str(REPO_ROOT.resolve()),
            "python": sys.executable,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "commands": commands,
        }
    )

    existing_mdm = _load_existing_mdm_rows(output_root=output_root, config=config)
    existing_gmt = _load_json(output_root / "gmt_native_results.json", default=[])
    target_action_ids = {str(v) for v in (args.action_id or [])}
    mdm_rows = []
    for row in existing_mdm:
        if row.get("suite") != args.suite:
            mdm_rows.append(dict(row))
            continue
        if target_action_ids and str(row.get("action_id")) not in target_action_ids:
            mdm_rows.append(dict(row))
    gmt_rows = [dict(row) for row in existing_gmt]

    if args.suite == "gmt_native":
        gmt_rows = [row for row in gmt_rows if row.get("suite") != "gmt_native"]
        gmt_rows.extend(run_gmt_native_suite(config, output_root=output_root, force=args.force))
    else:
        mdm_rows.extend(
            run_mdm_suite(
                config,
                suite=args.suite,
                output_root=output_root,
                seed=args.seed if args.seed is not None else int(config.get("default_seed", 0) or 0),
                force=args.force,
                action_ids=target_action_ids or None,
            )
        )

    mdm_rows = sorted(mdm_rows, key=lambda row: (str(row.get("suite", "")), str(row.get("action_id", ""))))
    gmt_rows = sorted(gmt_rows, key=lambda row: str(row.get("action_id", "")))
    _normalize_benchmark_provenance(
        output_root=output_root,
        mdm_rows=mdm_rows,
        pinned_revision=str(config["gmr"].get("pinned_revision", "") or ""),
    )
    _write_json(output_root / "manifest.json", manifest)
    _write_json(output_root / "mdm_gmr_results.json", mdm_rows)
    _write_json(output_root / "gmt_native_results.json", gmt_rows)
    _write_csv(output_root / "mdm_gmr_results.csv", REPORT_MDM_COLUMNS, mdm_rows)
    _write_csv(output_root / "gmt_native_results.csv", REPORT_GMT_COLUMNS, gmt_rows)
    (output_root / "capability_matrix.md").write_text(
        render_capability_matrix(mdm_rows=mdm_rows, gmt_rows=gmt_rows, manifest=manifest),
        encoding="utf-8",
    )
    return 0


def run_mdm_suite(
    config: Dict[str, Any],
    *,
    suite: str,
    output_root: Path,
    seed: int,
    force: bool,
    action_ids: Optional[set[str]] = None,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    actions = list(config["suites"].get(suite) or [])
    if action_ids:
        actions = [action for action in actions if str(action["action_id"]) in action_ids]
    for action in actions:
        action_id = str(action["action_id"])
        sample_dir = output_root / "samples" / action_id
        sample_dir.mkdir(parents=True, exist_ok=True)
        row_path = sample_dir / "row.json"
        if row_path.exists() and not force:
            rows.append(json.loads(row_path.read_text(encoding="utf-8")))
            continue
        rows.append(run_single_mdm_sample(config, action=action, sample_dir=sample_dir, seed=seed))
    return rows


def run_single_mdm_sample(
    config: Dict[str, Any],
    *,
    action: Dict[str, Any],
    sample_dir: Path,
    seed: int,
) -> Dict[str, Any]:
    action_id = str(action["action_id"])
    prompt = str(action["prompt"])
    suite = str(action["suite"])
    group = str(action["group"])
    raw_dir = sample_dir / "raw"
    library_root = sample_dir / "library"
    provenance_path = sample_dir / "provenance.json"
    raw_dir.mkdir(parents=True, exist_ok=True)
    library_root.mkdir(parents=True, exist_ok=True)
    config_path = sample_dir / "source_config.yaml"
    generated_path = raw_dir / "results.npy"
    row: Dict[str, Any] = {
        "action_id": action_id,
        "prompt": prompt,
        "suite": suite,
        "group": group,
        "seed": int(seed),
        "source_config": str(config_path.resolve()),
        "resolved_adapter": "",
        "resolved_adapter_class": "",
        "resolved_adapter_module": "",
        "retarget_profile": str(config["gmr"]["retarget_profile"]),
        "retarget_backend": "gmr",
        "gmr_revision": str(config["gmr"].get("pinned_revision", "") or ""),
        "provenance_ok": False,
        "input_frames": 0,
        "output_frames": 0,
        "fps": float(config["gmr"]["output_fps"]),
        "status": "internal_error",
        "full_clip_pass": False,
        "best_found_verified_subclip_start": None,
        "best_found_verified_subclip_end": None,
        "best_found_verified_subclip_frames": None,
        "best_found_verified_subclip_seconds": None,
        "first_failure_frame": None,
        "failure_stage": "",
        "failure_reason": "",
        "max_joint_limit_violation": 0.0,
        "max_root_height_issue": 0.0,
        "max_pose_jump": 0.0,
        "max_velocity_jump": 0.0,
        "max_foot_sliding": 0.0,
        "finite_array_check": False,
        "replay_check": False,
        "tracker_audit_summary": "",
        "artifact_directory": str(sample_dir.resolve()),
    }
    try:
        materialized = _materialize_sample_config(
            config,
            action=action,
            config_path=config_path,
            output_dir=raw_dir,
            seed=seed,
        )
        adapter = DiffusionMotionAdapter(DiffusionSourceConfig.from_yaml(str(config_path)))
        generation = adapter.generate(
            execute=True,
            overrides={
                "prompt": prompt,
                "seed": seed,
                "output_dir": str(raw_dir),
            },
        )
        _write_json(sample_dir / "generation_status.json", generation)
        generation_ok = generation.get("status") == "ran" and generated_path.exists()
        if not generation_ok:
            row["status"] = "mdm_generation_fail"
            row["failure_stage"] = "mdm_generation"
            row["failure_reason"] = str(generation.get("reason") or generation.get("status"))
            return _write_row(sample_dir, row)
        row["input_frames"] = _input_frame_count(generated_path)

        status = adapter.convert_file(
            str(generated_path),
            library_root=str(library_root),
            status_dir=str(sample_dir),
        )
        _write_json(sample_dir / "conversion_status.json", status)
        runtime_route = (
            ((status.get("diagnostics") or {}).get("route_evidence"))
            or {}
        )
        persisted_route = {
            **dict(runtime_route or {}),
            "source_config": str(config_path.resolve()),
            "prompt": prompt,
            "suite": suite,
            "action_id": action_id,
            "retarget_profile": str(runtime_route.get("retarget_profile", row["retarget_profile"]) or row["retarget_profile"]),
            "retarget_backend": "gmr",
            "gmr_revision": str(
                runtime_route.get("gmr_revision")
                or config["gmr"].get("pinned_revision", "")
                or ""
            ),
        }
        _write_json(provenance_path, persisted_route)
        row["resolved_adapter"] = str(runtime_route.get("resolved_adapter", "") or "")
        row["resolved_adapter_class"] = str(runtime_route.get("resolved_adapter_class", "") or "")
        row["resolved_adapter_module"] = str(runtime_route.get("resolved_adapter_module", "") or "")
        row["retarget_profile"] = str(runtime_route.get("retarget_profile", row["retarget_profile"]) or row["retarget_profile"])
        row["gmr_revision"] = str(
            runtime_route.get("gmr_revision")
            or config["gmr"].get("pinned_revision", "")
            or ""
        )
        row["provenance_ok"] = bool(
            has_gmr_route_evidence(
                runtime_route=runtime_route,
                persisted_metadata=persisted_route,
            )["ok"]
        )
        _fill_diagnostics(row, status.get("diagnostics") or {})
        row["replay_check"] = bool(((status.get("diagnostics") or {}).get("replay_check") or {}).get("passed", False))
        row["finite_array_check"] = bool(((status.get("diagnostics") or {}).get("finite_check") or {}).get("passed", False))
        row["tracker_audit_summary"] = str((((status.get("diagnostics") or {}).get("tracker_audit")) or {}).get("status", "") or "")
        row["first_failure_frame"] = _first_failure_frame(
            (((status.get("diagnostics") or {}).get("tracker_audit")) or {}),
            fps=float(config["gmr"]["output_fps"]),
            control_dt=float(config.get("control_dt", 0.02)),
        )
        gmr_shape = (((status.get("diagnostics") or {}).get("gmr_backend")) or {}).get("qpos_wxyz_shape") or []
        if gmr_shape:
            row["output_frames"] = int(gmr_shape[0])

        if status.get("status") != "converted":
            reason = str(status.get("reason") or status.get("status"))
            if reason == "tracker_audit_failed":
                verified_window = _search_longest_verified_window(
                    config=config,
                    raw_results_path=generated_path,
                    sample_dir=sample_dir,
                    action=action,
                    seed=seed,
                    total_frames=int(row["input_frames"]),
                )
                row["status"] = classify_result(
                    runtime_ok=bool(runtime_route),
                    persisted_ok=bool(row["provenance_ok"]),
                    generation_ok=True,
                    retarget_ok=True,
                    replay_ok=bool(row["replay_check"]),
                    full_audit_ok=False,
                    verified_window=verified_window,
                )
                row["failure_stage"] = "tracker_audit"
                row["failure_reason"] = reason
                if verified_window:
                    row["best_found_verified_subclip_start"] = verified_window["start_frame"]
                    row["best_found_verified_subclip_end"] = verified_window["end_frame"]
                    row["best_found_verified_subclip_frames"] = verified_window["frames"]
                    row["best_found_verified_subclip_seconds"] = verified_window["seconds"]
                return _write_row(sample_dir, row)
            row["status"] = classify_result(
                runtime_ok=bool(runtime_route),
                persisted_ok=bool(row["provenance_ok"]),
                generation_ok=True,
                retarget_ok=False,
                replay_ok=bool(row["replay_check"]),
                full_audit_ok=False,
                verified_window=None,
            )
            row["failure_stage"] = "retarget" if row["status"] != "source_route_fail" else "source_route"
            row["failure_reason"] = reason
            return _write_row(sample_dir, row)

        entry_name = materialized["output"]["skill_name"]
        motion = load_skill(str(library_root), entry_name)
        persisted_metadata = {
            **persisted_route,
            **dict(motion.source.metadata or {}),
        }
        _write_json(provenance_path, persisted_metadata)
        route_check = has_gmr_route_evidence(
            runtime_route=runtime_route,
            persisted_metadata=persisted_metadata,
        )
        row["provenance_ok"] = bool(route_check["ok"])
        row["output_frames"] = int(motion.num_frames)
        row["fps"] = float(motion.fps)
        row["retarget_backend"] = str(persisted_metadata.get("retarget_backend", row["retarget_backend"]) or row["retarget_backend"])
        row["gmr_revision"] = str(
            persisted_metadata.get("gmr_revision")
            or row["gmr_revision"]
            or config["gmr"].get("pinned_revision", "")
            or ""
        )
        audit = ((status.get("diagnostics") or {}).get("tracker_audit")) or {}
        row["tracker_audit_summary"] = audit.get("status", "")
        row["first_failure_frame"] = _first_failure_frame(audit, fps=float(motion.fps), control_dt=float(config.get("control_dt", 0.02)))
        full_audit_ok = bool(audit.get("passed", False))
        verified_window = None
        if full_audit_ok:
            verified_window = {
                "start_frame": 0,
                "end_frame": int(motion.num_frames),
                "frames": int(motion.num_frames),
                "seconds": float(motion.num_frames) / float(motion.fps),
            }
        else:
            verified_window = _search_longest_verified_window(
                config=config,
                raw_results_path=generated_path,
                sample_dir=sample_dir,
                action=action,
                seed=seed,
                total_frames=int(row["input_frames"]),
            )
        row["status"] = classify_result(
            runtime_ok=bool(runtime_route),
            persisted_ok=bool(route_check["ok"]),
            generation_ok=True,
            retarget_ok=True,
            replay_ok=bool(row["replay_check"]),
            full_audit_ok=full_audit_ok,
            verified_window=verified_window,
        )
        row["full_clip_pass"] = full_audit_ok and bool(route_check["ok"])
        if row["status"] in {"source_route_fail", "replay_fail"}:
            row["failure_stage"] = "source_route" if row["status"] == "source_route_fail" else "replay"
            row["failure_reason"] = (
                "missing_runtime_or_persisted_gmr_proof"
                if row["status"] == "source_route_fail"
                else "mujoco_replay_check_failed"
            )
        elif row["status"] == "tracking_fail":
            row["failure_stage"] = "tracker_audit"
            row["failure_reason"] = str(audit.get("reason") or audit.get("status") or "tracker_audit_failed")
        if verified_window:
            row["best_found_verified_subclip_start"] = verified_window["start_frame"]
            row["best_found_verified_subclip_end"] = verified_window["end_frame"]
            row["best_found_verified_subclip_frames"] = verified_window["frames"]
            row["best_found_verified_subclip_seconds"] = verified_window["seconds"]
        return _write_row(sample_dir, row)
    except Exception as exc:  # noqa: BLE001
        row["status"] = "internal_error"
        row["failure_stage"] = "internal_error"
        row["failure_reason"] = f"{type(exc).__name__}: {exc}"
        (sample_dir / "internal_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        return _write_row(sample_dir, row)


def run_gmt_native_suite(
    config: Dict[str, Any],
    *,
    output_root: Path,
    force: bool,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    gmr_helper = GMRRetargetAdapter(repo_root=REPO_ROOT)
    controls = discover_gmt_native_controls(config, repo_root=REPO_ROOT)
    for control in controls:
        action_id = str(control["action_id"])
        sample_dir = output_root / "samples" / f"gmt_native__{action_id}"
        sample_dir.mkdir(parents=True, exist_ok=True)
        row_path = sample_dir / "row.json"
        if row_path.exists() and not force:
            rows.append(json.loads(row_path.read_text(encoding="utf-8")))
            continue
        row = {
            "action_id": action_id,
            "suite": "gmt_native",
            "source_path": control["source_path"],
            "format": control["format"],
            "frame_count": int(control.get("frame_count", 0) or 0),
            "fps": float(control.get("fps", 0.0) or 0.0),
            "discovery_source": control["discovery_source"],
            "status": "internal_error",
            "full_clip_pass": False,
            "failure_stage": "",
            "failure_reason": "",
            "replay_check": False,
            "tracker_audit_summary": "",
            "artifact_directory": str(sample_dir.resolve()),
        }
        try:
            library_root = sample_dir / "library"
            library_root.mkdir(parents=True, exist_ok=True)
            entry_name = _export_gmt_control(control, library_root=library_root)
            motion = load_skill(str(library_root), entry_name)
            replay = gmr_helper._replay_check(motion.qpos)
            row["replay_check"] = bool(replay.get("passed", False))
            if not row["replay_check"]:
                row["status"] = "replay_fail"
                row["failure_stage"] = "replay"
                row["failure_reason"] = str(replay.get("reason") or "mujoco_replay_check_failed")
                rows.append(_write_row(sample_dir, row))
                continue
            audit = gmt_tracker_audit(
                str(library_root),
                entry_name,
                repo_root=REPO_ROOT,
                fps=float(motion.fps),
                source_type=motion.source.type,
            )
            row["tracker_audit_summary"] = str(audit.get("status", ""))
            row["status"] = "full_clip_pass" if audit.get("passed", False) else "tracking_fail"
            row["full_clip_pass"] = bool(audit.get("passed", False))
            if not row["full_clip_pass"]:
                row["failure_stage"] = "tracker_audit"
                row["failure_reason"] = str(audit.get("reason") or audit.get("status") or "tracker_audit_failed")
            rows.append(_write_row(sample_dir, row))
        except Exception as exc:  # noqa: BLE001
            row["status"] = "internal_error"
            row["failure_stage"] = "internal_error"
            row["failure_reason"] = f"{type(exc).__name__}: {exc}"
            (sample_dir / "internal_error.txt").write_text(traceback.format_exc(), encoding="utf-8")
            rows.append(_write_row(sample_dir, row))
    return rows


def _materialize_sample_config(
    config: Dict[str, Any],
    *,
    action: Dict[str, Any],
    config_path: Path,
    output_dir: Path,
    seed: int,
    start_frame: Optional[int] = None,
    end_frame: Optional[int] = None,
    skill_name_suffix: str = "",
) -> Dict[str, Any]:
    action_id = str(action["action_id"])
    prompt = str(action["prompt"])
    name = action_id if not skill_name_suffix else f"{action_id}_{skill_name_suffix}"
    materialized = {
        "schema_version": 1,
        "source_name": f"benchmark_{name}",
        "source_type": "diffusion_generated",
        "license": config["mdm"]["license"],
        "model": {
            "name": config["mdm"]["model_name"],
            "repository": config["mdm"]["repository"],
            "repo_dir": config["mdm"]["repo_dir"],
            "checkpoint_path": config["mdm"]["checkpoint_path"],
        },
        "generation": {
            "entrypoint": list(config["mdm"]["generation_entrypoint"]),
            "prompt": prompt,
        },
        "output": {
            "representation": config["mdm"]["representation"],
            "skeleton": config["mdm"]["skeleton"],
            "fps": float(config["mdm"]["input_fps"]),
            "raw_output_dir": str(output_dir.resolve()),
            "raw_output_format": config["mdm"]["raw_output_format"],
            "skill_name": name,
            "skill_export_path": str((config_path.parent / "library" / name).resolve()),
        },
        "role": {
            "skill_type": config["mdm"]["skill_type"],
            "recovery_tag": config["mdm"]["recovery_tag"],
        },
        "target_robot": "unitree_g1",
        "retargeting": {
            "retarget_profile": config["gmr"]["retarget_profile"],
            "base_pose_skill": "stable_stand_bridge",
            "base_library_root": str((config_path.parent / "library").resolve()),
            "active_side": "full_body",
            "controlled_joints": [],
            "output_fps": float(config["gmr"]["output_fps"]),
        },
    }
    if start_frame is not None:
        materialized["retargeting"]["start_frame"] = int(start_frame)
    if end_frame is not None:
        materialized["retargeting"]["end_frame"] = int(end_frame)
    config_path.write_text(yaml.safe_dump(materialized, sort_keys=False), encoding="utf-8")
    return materialized


def _search_longest_verified_window(
    *,
    config: Dict[str, Any],
    raw_results_path: Path,
    sample_dir: Path,
    action: Dict[str, Any],
    seed: int,
    total_frames: int,
) -> Optional[Dict[str, Any]]:
    min_frames = int(config["min_verified_subclip_frames"])
    fps = float(config["mdm"]["input_fps"])
    cache: Dict[Tuple[int, int], Dict[str, Any]] = {}
    total_frames = int(total_frames)

    def verify_window(start: int, end: int) -> Dict[str, Any]:
        key = (int(start), int(end))
        if key in cache:
            return cache[key]
        sub_dir = sample_dir / "subclip_cache" / f"{start:04d}_{end:04d}"
        sub_dir.mkdir(parents=True, exist_ok=True)
        (sub_dir / "raw").mkdir(parents=True, exist_ok=True)
        sub_config = _materialize_sample_config(
            config,
            action=action,
            config_path=sub_dir / "source_config.yaml",
            output_dir=sub_dir / "raw",
            seed=seed,
            start_frame=start,
            end_frame=end,
            skill_name_suffix=f"subclip_{start:04d}_{end:04d}",
        )
        shutil.copy2(raw_results_path, sub_dir / "raw" / "results.npy")
        adapter = DiffusionMotionAdapter(
            DiffusionSourceConfig.from_yaml(str(sub_dir / "source_config.yaml"))
        )
        status = adapter.convert_file(
            str(sub_dir / "raw" / "results.npy"),
            library_root=str(sub_dir / "library"),
            status_dir=str(sub_dir),
        )
        _write_json(sub_dir / "conversion_status.json", status)
        passed = bool(
            status.get("status") == "converted"
            and ((status.get("diagnostics") or {}).get("tracker_audit") or {}).get("passed", False)
        )
        failure_frame = _first_failure_frame(
            ((status.get("diagnostics") or {}).get("tracker_audit")) or {},
            fps=float(config["gmr"]["output_fps"]),
            control_dt=float(config.get("control_dt", 0.02)),
        )
        cache[key] = {
            "passed": passed,
            "start_frame": start,
            "end_frame": end,
            "frames": end - start,
            "seconds": float(end - start) / fps,
            "first_failure_frame": failure_frame,
        }
        return cache[key]
    seeds = []
    for start in range(0, total_frames - min_frames + 1):
        current = verify_window(start, start + min_frames)
        if current["passed"]:
            seeds.append((start, start + min_frames))
    if not seeds:
        return None
    best = dict(verify_window(*seeds[0]))
    clusters: List[Tuple[int, int]] = []
    cur_start, cur_end = seeds[0]
    for seed_start, seed_end in seeds[1:]:
        if seed_start <= cur_end:
            cur_end = max(cur_end, seed_end)
            continue
        clusters.append((cur_start, cur_end))
        cur_start, cur_end = seed_start, seed_end
    clusters.append((cur_start, cur_end))
    for start, end in clusters:
        current = verify_window(start, end)
        if current["passed"] and current["frames"] > best["frames"]:
            best = dict(current)
        left = start
        right = end
        while left > 0:
            candidate = verify_window(left - 1, right)
            if not candidate["passed"]:
                break
            left -= 1
            if candidate["frames"] > best["frames"]:
                best = dict(candidate)
        while right < total_frames:
            candidate = verify_window(left, right + 1)
            if not candidate["passed"]:
                break
            right += 1
            if candidate["frames"] > best["frames"]:
                best = dict(candidate)
    return best


def _export_gmt_control(control: Dict[str, Any], *, library_root: Path) -> str:
    if control["format"] == "skill":
        motion = load_skill(control["library_root"], control["library_entry"])
        entry_name = f"gmt_native__{control['action_id']}"
        motion.name = entry_name
        save_skill(motion, str(library_root))
        return entry_name
    adapter = QposClipAdapter(motions_root=control["motions_root"])
    entry_name = f"gmt_native__{control['action_id']}"
    spec = SkillSpec(
        name=entry_name,
        library_entry=entry_name,
        motion_file=control["source_path"],
        fps=float(control["fps"]),
        description=f"GMT native benchmark import for {control['action_id']}",
    )
    motion = adapter.convert(spec, role=role_for_skill("walk_forward"))
    save_skill(motion, str(library_root))
    return entry_name


def _fill_diagnostics(row: Dict[str, Any], diagnostics: Dict[str, Any]) -> None:
    joint_limit_violations = diagnostics.get("joint_limit_violations") or {}
    root_height = diagnostics.get("abnormal_root_height") or {}
    pose_jumps = diagnostics.get("pose_jumps") or {}
    velocity_jumps = diagnostics.get("velocity_jumps") or {}
    foot_sliding = diagnostics.get("foot_sliding") or {}
    row["max_joint_limit_violation"] = _max_joint_limit_violation(joint_limit_violations)
    row["max_root_height_issue"] = _max_root_height_issue(root_height)
    row["max_pose_jump"] = max([float(v) for v in pose_jumps.values()] or [0.0])
    row["max_velocity_jump"] = max([float(v) for v in velocity_jumps.values()] or [0.0])
    row["max_foot_sliding"] = float(foot_sliding.get("total_sliding_m", 0.0) or 0.0)


def _max_joint_limit_violation(joint_limit_violations: Dict[str, Dict[str, Any]]) -> float:
    worst = 0.0
    for item in joint_limit_violations.values():
        lo = float(item.get("lo", 0.0))
        hi = float(item.get("hi", 0.0))
        vmin = float(item.get("min", lo))
        vmax = float(item.get("max", hi))
        worst = max(worst, max(lo - vmin, 0.0), max(vmax - hi, 0.0))
    return worst


def _max_root_height_issue(root_height: Dict[str, Any]) -> float:
    return max(
        max(float(root_height.get("expected_min", 0.0)) - float(root_height.get("min", 0.0)), 0.0),
        max(float(root_height.get("max", 0.0)) - float(root_height.get("expected_max", 0.0)), 0.0),
    )


def _first_failure_frame(audit: Dict[str, Any], *, fps: float, control_dt: float) -> Optional[int]:
    failed = list(audit.get("failed_segment_results") or [])
    if not failed:
        return None
    result = failed[0]
    steps = int(result.get("num_frames", 0) or 0)
    if steps <= 0:
        return None
    return int(round(float(steps) * float(control_dt) * float(fps)))


def _input_frame_count(results_npy: Path) -> int:
    payload = np.load(results_npy, allow_pickle=True)
    payload = payload.item() if hasattr(payload, "item") else payload
    motion = payload.get("motion") if isinstance(payload, dict) else None
    if motion is None:
        raise ValueError(f"results.npy missing motion array: {results_npy}")
    array = np.asarray(motion)
    if array.ndim == 4:
        return int(array.shape[-1])
    if array.ndim == 3:
        return int(array.shape[0])
    raise ValueError(f"unsupported motion array shape: {array.shape}")


def _write_row(sample_dir: Path, row: Dict[str, Any]) -> Dict[str, Any]:
    normalize_mdm_row_fields(row)
    _write_json(sample_dir / "row.json", row)
    return row


def _parse_args(argv: Optional[List[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", required=True, choices=["core", "extended", "composite", "gmt_native"])
    parser.add_argument("--output-root", default="")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--action-id", action="append", default=[])
    return parser.parse_args(argv)


def _command_string(args: argparse.Namespace) -> str:
    parts = ["python", "scripts/tools/benchmark_g1_motion_capability.py", "--suite", args.suite]
    if args.output_root:
        parts.extend(["--output-root", args.output_root])
    if args.seed is not None:
        parts.extend(["--seed", str(args.seed)])
    if args.force:
        parts.append("--force")
    for action_id in args.action_id:
        parts.extend(["--action-id", str(action_id)])
    return " ".join(parts)


def _resolve_path(repo_root: Path, path_text: str | Path | None) -> Optional[Path]:
    if path_text is None or path_text == "":
        return None
    path = Path(path_text)
    if not path.is_absolute():
        path = repo_root / path
    return path.resolve()


def _load_json(path: Path, *, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _load_existing_mdm_rows(*, output_root: Path, config: Dict[str, Any]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen: set[Tuple[str, str]] = set()
    samples_root = output_root / "samples"
    for suite_name, actions in (config.get("suites") or {}).items():
        if suite_name == "gmt_native":
            continue
        for action in actions or []:
            action_id = str(action.get("action_id") or "")
            row_path = samples_root / action_id / "row.json"
            if not row_path.exists():
                continue
            row = json.loads(row_path.read_text(encoding="utf-8"))
            normalize_mdm_row_fields(row)
            key = (str(row.get("suite", suite_name)), str(row.get("action_id", action_id)))
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    return rows


def _normalize_benchmark_provenance(
    *,
    output_root: Path,
    mdm_rows: List[Dict[str, Any]],
    pinned_revision: str,
) -> None:
    if not pinned_revision:
        return
    samples_root = output_root / "samples"
    for row in mdm_rows:
        row["gmr_revision"] = str(row.get("gmr_revision") or pinned_revision)
        action_id = str(row.get("action_id") or "")
        if not action_id:
            continue
        sample_dir = samples_root / action_id
        row_path = sample_dir / "row.json"
        if row_path.exists():
            payload = json.loads(row_path.read_text(encoding="utf-8"))
            normalize_mdm_row_fields(payload)
            payload["gmr_revision"] = str(payload.get("gmr_revision") or pinned_revision)
            _write_json(row_path, payload)
        provenance_path = sample_dir / "provenance.json"
        if provenance_path.exists():
            payload = json.loads(provenance_path.read_text(encoding="utf-8"))
            payload["gmr_revision"] = str(payload.get("gmr_revision") or pinned_revision)
            _write_json(provenance_path, payload)


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_csv(path: Path, columns: List[str], rows: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            normalize_mdm_row_fields(row)
            writer.writerow({key: _csv_value(row.get(key)) for key in columns})


def _csv_value(value: Any) -> Any:
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False)
    return value


def _status_counts(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for row in rows:
        status = str(row.get("status", ""))
        counts[status] = counts.get(status, 0) + 1
    return counts


if __name__ == "__main__":
    raise SystemExit(main())
