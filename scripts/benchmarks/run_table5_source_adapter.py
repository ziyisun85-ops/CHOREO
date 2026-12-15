"""Run the extended Table 5 heterogeneous-source adapter benchmark."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import time
from typing import Any

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.diffusion.diffusion_motion import DiffusionMotionAdapter, DiffusionSourceConfig
from source_adapter.diffusion.humanml3d_retarget import (
    G1_DOF_INDICES,
    load_joint_limits,
)
from source_adapter.generation.tracker_audit import gmt_tracker_audit
from source_adapter.qpos.library_reimport import LibraryQposReimportAdapter
from source_adapter.skill import load_skill, save_skill
from source_adapter.trajectory_smoothing import trajectory_kinematics


DEFAULT_CONFIG = REPO_ROOT / "configs/benchmarks/table5_source_adapter.yaml"
SOURCE_NAMES = ("qpos", "rl_policy", "diffusion")


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_revision(path: Path) -> str:
    completed = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=path,
        capture_output=True,
        text=True,
        timeout=10.0,
    )
    if completed.returncode:
        raise RuntimeError(f"cannot resolve git revision for {path}: {completed.stderr.strip()}")
    return completed.stdout.strip()


def _assert_provenance(label: str, actual: str, expected: str) -> str:
    if actual != expected:
        raise RuntimeError(f"{label} provenance mismatch: expected {expected}, got {actual}")
    return actual


def _verify_runtime_provenance(config: dict[str, Any], selected_source: str) -> dict[str, str]:
    expected = dict(config["provenance"])
    verified: dict[str, str] = {}
    if selected_source in {"all", "rl_policy"}:
        source_path = REPO_ROOT / str(config["rl_policy"]["source_config"])
        source = yaml.safe_load(source_path.read_text(encoding="utf-8")) or {}
        policy_path = Path(os.path.expandvars(str(source["policy"]["path"]))).expanduser()
        unitree_root = Path(os.path.expandvars(os.environ.get("HUMASKILL_UNITREE_RL_ROOT", "")))
        if not policy_path.is_file():
            raise FileNotFoundError(f"Unitree policy not found: {policy_path}")
        if not unitree_root.is_dir():
            raise FileNotFoundError("HUMASKILL_UNITREE_RL_ROOT must point to Unitree RL Gym")
        verified["unitree_policy_sha256"] = _assert_provenance(
            "Unitree policy", _sha256(policy_path), expected["unitree_policy_sha256"]
        )
        verified["unitree_rl_gym_commit"] = _assert_provenance(
            "Unitree RL Gym commit", _git_revision(unitree_root), expected["unitree_rl_gym_commit"]
        )
    if selected_source in {"all", "diffusion"}:
        source = DiffusionSourceConfig.from_yaml(str(config["diffusion"]["source_config"]))
        checkpoint_path = Path(source.checkpoint_path)
        repo_path = Path(source.repo_dir)
        clip_path = repo_path.parent / "clip_cache" / "ViT-B-32.pt"
        for label, path in (("MDM checkpoint", checkpoint_path), ("CLIP weight", clip_path)):
            if not path.is_file():
                raise FileNotFoundError(f"{label} not found: {path}")
        verified["mdm_checkpoint_sha256"] = _assert_provenance(
            "MDM checkpoint", _sha256(checkpoint_path), expected["mdm_checkpoint_sha256"]
        )
        verified["clip_weight_sha256"] = _assert_provenance(
            "CLIP weight", _sha256(clip_path), expected["clip_weight_sha256"]
        )
        verified["mdm_commit"] = _assert_provenance(
            "MDM commit", _git_revision(repo_path), expected["mdm_commit"]
        )
    return {**expected, **verified}


def _load_config(path: Path) -> dict[str, Any]:
    config = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if int(config.get("version", 0)) != 2:
        raise ValueError("extended Table 5 config must have version: 2")
    for source in SOURCE_NAMES:
        threshold = float((config.get("thresholds") or {}).get(source, -1.0))
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"invalid threshold for {source}: {threshold}")
    required_quality = {
        "max_abs_position_step_rad",
        "max_abs_velocity_rad_s",
        "max_abs_acceleration_rad_s2",
        "max_abs_jerk_rad_s3",
    }
    for source in ("rl_policy", "diffusion"):
        quality = dict((config.get("trajectory_quality") or {}).get(source) or {})
        if set(quality) != required_quality:
            raise ValueError(
                f"trajectory_quality.{source} must contain exactly "
                f"{sorted(required_quality)}"
            )
        for key, raw_limit in quality.items():
            limit = float(raw_limit)
            if not np.isfinite(limit) or limit <= 0.0:
                raise ValueError(
                    f"trajectory_quality.{source}.{key} must be positive and finite"
                )
    video = dict(config.get("video") or {})
    expected_fps = float(video.get("expected_fps", -1.0))
    fps_tolerance = float(video.get("fps_tolerance", -1.0))
    if not np.isfinite(expected_fps) or expected_fps <= 0.0:
        raise ValueError("video.expected_fps must be positive and finite")
    if not np.isfinite(fps_tolerance) or fps_tolerance < 0.0:
        raise ValueError("video.fps_tolerance must be non-negative and finite")
    provenance = config.get("provenance") or {}
    required_provenance = {
        "unitree_rl_gym_commit": 40,
        "unitree_policy_sha256": 64,
        "mdm_commit": 40,
        "mdm_checkpoint_sha256": 64,
        "clip_weight_sha256": 64,
    }
    for key, length in required_provenance.items():
        value = str(provenance.get(key) or "")
        if len(value) != length or not re.fullmatch(r"[0-9a-f]+", value):
            raise ValueError(f"provenance field {key!r} must be {length} lowercase hex characters")
    return config


def _selected_ids(ids: list[str], count: int, seed: int) -> set[str]:
    if count < 0 or count > len(ids):
        raise ValueError(f"sample count {count} is outside [0, {len(ids)}]")
    return set(random.Random(seed).sample(ids, count))


def _expand_cases(config: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    qcfg = dict(config["qpos_library"])
    library_root = (REPO_ROOT / str(qcfg["library_root"])).resolve()
    asset_ids = sorted(
        path.name
        for path in library_root.glob(str(qcfg.get("asset_glob") or "sm_*"))
        if path.is_dir() and (path / "metadata.yaml").is_file()
    )
    if len(asset_ids) < int(qcfg["expected_min_assets"]):
        raise ValueError(
            f"action library has {len(asset_ids)} assets, expected at least {qcfg['expected_min_assets']}"
        )
    sample_size = int(qcfg["execution_sample_size"])
    sample_manifest = qcfg.get("execution_sample_manifest")
    if sample_manifest:
        manifest_path = (REPO_ROOT / str(sample_manifest)).resolve()
        manifest_ids = [
            line.strip()
            for line in manifest_path.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        execution_ids = set(manifest_ids)
        if len(manifest_ids) != sample_size or len(execution_ids) != sample_size:
            raise ValueError(
                f"qpos execution sample manifest must contain {sample_size} unique assets"
            )
        missing_sample_assets = sorted(execution_ids - set(asset_ids))
        if missing_sample_assets:
            raise ValueError(
                f"qpos execution sample manifest references missing assets: "
                f"{missing_sample_assets[:10]}"
            )
    else:
        execution_ids = _selected_ids(
            asset_ids,
            sample_size,
            int(qcfg["execution_sample_seed"]),
        )
    qpos_cases = [
        {
            "id": f"library_{asset_id}",
            "source_asset_id": asset_id,
            "library_root": str(library_root),
            "execution_selected": asset_id in execution_ids,
            "video_selected": False,
        }
        for asset_id in asset_ids
    ]

    groups: dict[str, list[dict[str, Any]]] = {"qpos": qpos_cases}
    for source, prefix, values_key in (
        ("rl_policy", "rl_velocity", "commands"),
        ("diffusion", "mdm_right_arm", "prompts"),
    ):
        source_config = dict(config[source])
        count = int(source_config["case_count"])
        seed_start = int(source_config["seed_start"])
        values = list(source_config[values_key])
        if count <= 0 or not values:
            raise ValueError(f"{source} requires a positive case_count and non-empty {values_key}")
        cases = []
        for index in range(count):
            seed = seed_start + index
            case = {
                "id": f"{prefix}_{seed}",
                "seed": seed,
                "execution_selected": True,
                "video_selected": False,
                "video_expected_fps": float(
                    (config.get("video") or {}).get("expected_fps", 50.0)
                ),
                "video_fps_tolerance": float(
                    (config.get("video") or {}).get("fps_tolerance", 0.1)
                ),
            }
            if source == "rl_policy":
                case.update(
                    command=list(values[index % len(values)]),
                    duration_s=float(source_config["duration_s"]),
                )
            else:
                case["prompt"] = str(values[index % len(values)])
            cases.append(case)
        video_ids = _selected_ids(
            [str(case["id"]) for case in cases],
            int(source_config["video_sample_count"]),
            int(source_config["video_sample_seed"]),
        )
        for case in cases:
            case["video_selected"] = str(case["id"]) in video_ids
        groups[source] = cases

    all_ids = [str(case["id"]) for cases in groups.values() for case in cases]
    if len(all_ids) != len(set(all_ids)):
        raise ValueError("expanded Table 5 case IDs must be unique")
    config["expanded_case_counts"] = {key: len(value) for key, value in groups.items()}
    config["expected_case_ids"] = sorted(all_ids)
    config["library_inventory_sha256"] = hashlib.sha256(
        "\n".join(asset_ids).encode("utf-8")
    ).hexdigest()
    return groups


def _base(case: dict[str, Any], source: str) -> dict[str, Any]:
    execution_selected = bool(case.get("execution_selected", True))
    return {
        "case_id": str(case["id"]),
        "source": source,
        "import_success": False,
        "execution_selected": execution_selected,
        "execution_success": False if execution_selected else None,
        "video_selected": bool(case.get("video_selected", False)),
        "video_success": False if case.get("video_selected") else None,
        "video_expected_fps": case.get("video_expected_fps"),
        "video_fps_tolerance": case.get("video_fps_tolerance"),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _verify_skill(library_root: Path, entry: str) -> tuple[Any, dict[str, Any]]:
    skill = load_skill(str(library_root), entry)
    finite = bool(np.all(np.isfinite(skill.qpos)) and np.all(np.isfinite(skill.qvel)))
    shape_valid = bool(
        skill.qpos.shape == (skill.num_frames, 30)
        and skill.qvel.shape == (skill.num_frames, 29)
    )
    joint_names = list(G1_DOF_INDICES)
    limits = load_joint_limits(
        str(REPO_ROOT / "assets/robots/g1/g1.xml"), joint_names
    )
    lower = np.asarray([limits[name][0] for name in joint_names], dtype=np.float32)
    upper = np.asarray([limits[name][1] for name in joint_names], dtype=np.float32)
    dof_pos = np.asarray(skill.qpos[:, 7:], dtype=np.float32)
    outside = (dof_pos < lower - 1e-6) | (dof_pos > upper + 1e-6)
    margin = np.minimum(dof_pos - lower, upper - dof_pos)
    return skill, {
        "schema_valid": shape_valid,
        "finite": finite,
        "round_trip_valid": bool(skill.asset_id == entry),
        "joint_limit_violation_values": int(np.count_nonzero(outside)),
        "minimum_joint_limit_margin_rad": float(np.min(margin)),
        "trajectory_quality": trajectory_kinematics(dof_pos, float(skill.fps)),
        "frames": int(skill.num_frames),
        "fps": float(skill.fps),
    }


def _audit(
    row: dict[str, Any],
    library_root: Path,
    entry: str,
    source_type: str,
    video_output_dir: Path,
) -> None:
    skill, checks = _verify_skill(library_root, entry)
    row.update(checks)
    row["asset_id"] = entry
    row["import_success"] = bool(
        all(checks[key] for key in ("schema_valid", "finite", "round_trip_valid"))
        and checks["joint_limit_violation_values"] == 0
    )
    if not row["import_success"]:
        row["failure_stage"] = "skill_schema"
        return
    if not row["execution_selected"]:
        row["execution_status"] = "not_sampled"
        return
    audit = gmt_tracker_audit(
        str(library_root),
        entry,
        repo_root=REPO_ROOT,
        skill=str(skill.action_id or skill.name),
        source_type=source_type,
        fps=float(skill.fps),
        python_executable=sys.executable,
        record_video=bool(row["video_selected"]),
        video_output_dir=str(video_output_dir),
    )
    row["tracker_audit"] = audit
    row["tracker_initialized"] = bool(audit.get("initialized"))
    row["fell"] = bool(audit.get("fell"))
    row["tracking_error_mean"] = audit.get("tracking_error_mean")
    row["foot_sliding_mps"] = audit.get("foot_sliding_mps")
    row["execution_success"] = bool(
        audit.get("passed") and audit.get("admitted", True) and not audit.get("fell")
    )
    if row["video_selected"]:
        video = dict(audit.get("video") or {})
        video_path = Path(str(video.get("path") or ""))
        row["video_path"] = str(video_path) if video.get("path") else None
        row["video_size_bytes"] = video.get("size_bytes")
        row["video_sha256"] = video.get("sha256")
        row["video_fps"] = None
        row["video_frame_count"] = 0
        row["video_decodable"] = False
        if video_path.is_file() and video_path.stat().st_size > 1000:
            import cv2

            capture = cv2.VideoCapture(str(video_path))
            row["video_fps"] = float(capture.get(cv2.CAP_PROP_FPS))
            row["video_frame_count"] = int(
                capture.get(cv2.CAP_PROP_FRAME_COUNT)
            )
            ok, _frame = capture.read()
            capture.release()
            row["video_decodable"] = bool(ok)
        expected_video_fps = float(row.get("video_expected_fps") or 50.0)
        fps_tolerance = float(row.get("video_fps_tolerance") or 0.1)
        row["video_success"] = bool(
            video_path.is_file()
            and video_path.stat().st_size > 1000
            and video.get("sha256")
            and row["video_decodable"]
            and row["video_frame_count"] > 0
            and abs(float(row["video_fps"]) - expected_video_fps) <= fps_tolerance
        )
        row["video_error"] = audit.get("video_error")
    if not row["execution_success"]:
        row["failure_stage"] = "tracker_execution"
        row["failure_reason"] = audit.get("admission_reason") or audit.get("reason")


def _video_dir(case_root: Path, source: str, case_id: str) -> Path:
    return case_root.parents[1] / "videos" / source / case_id


def _run_qpos(case: dict[str, Any], case_root: Path) -> dict[str, Any]:
    row = _base(case, "qpos")
    try:
        source_root = Path(str(case["library_root"]))
        source_asset_id = str(case["source_asset_id"])
        source = load_skill(str(source_root), source_asset_id)
        started = time.perf_counter_ns()
        skill = LibraryQposReimportAdapter().convert(
            source, source_asset_id=source_asset_id
        )
        entry = save_skill(skill, str(case_root / "skills"))
        row["processing_time_ms"] = (time.perf_counter_ns() - started) / 1e6
        row["source_asset_id"] = source_asset_id
        row["source_action_id"] = source.action_id
        row["source_origin_type"] = source.source.type
        _audit(
            row,
            entry.parent,
            entry.name,
            "qpos_clip",
            _video_dir(case_root, "qpos", str(case["id"])),
        )
    except Exception as exc:  # noqa: BLE001
        row["failure_stage"] = row.get("failure_stage") or "qpos_library_reimport"
        row["failure_reason"] = f"{type(exc).__name__}:{exc}"
    return row


def _run_rl(case: dict[str, Any], source_config: str, case_root: Path) -> dict[str, Any]:
    row = _base(case, "rl_policy")
    try:
        vx, vy, yaw_rate = map(float, case["command"])
        request = {
            "intent": "walk forward",
            "canonical_skill": str(case["id"]),
            "motion_semantics": "walk_forward",
            "semantic_category": "locomotion",
            "input_conditions": {
                "linear_velocity_x": vx,
                "linear_velocity_y": vy,
                "yaw_rate": yaw_rate,
            },
            "requested_duration_s": float(case["duration_s"]),
            "cycle_count": None,
            "target_angle_deg": None,
            "complete_event": False,
            "max_duration_s": None,
            "seed": int(case["seed"]),
        }
        request_path = case_root / "generation_request.json"
        _atomic_write(request_path, json.dumps(request, indent=2))
        library_root = case_root / "skills"
        command = [
            sys.executable,
            str(REPO_ROOT / "scripts/rollout_rl_policy_to_skill.py"),
            "--config", source_config,
            "--output", str(library_root),
            "--request-json", str(request_path),
            "--seed", str(case["seed"]),
        ]
        started = time.perf_counter()
        proc = subprocess.run(command, cwd=REPO_ROOT, capture_output=True, text=True)
        row["generation_time_s"] = time.perf_counter() - started
        row["generator_returncode"] = int(proc.returncode)
        row["generator_stdout"] = (proc.stdout or "")[-4000:]
        match = re.findall(r"^EXPORTED_SKILL_PATH=(.+)$", proc.stdout or "", re.MULTILINE)
        conversion = re.findall(r"^CONVERSION_NS=(\d+)$", proc.stdout or "", re.MULTILINE)
        if proc.returncode or len(match) != 1:
            raise RuntimeError((proc.stderr or proc.stdout or "RL generator failed")[-2000:])
        entry = Path(match[0].strip())
        row["processing_time_ms"] = int(conversion[-1]) / 1e6 if conversion else None
        row["seed"] = int(case["seed"])
        row["command"] = list(case["command"])
        row["checkpoint"] = str(
            (yaml.safe_load((REPO_ROOT / source_config).read_text()) or {})["policy"]["path"]
        )
        _audit(
            row,
            entry.parent,
            entry.name,
            "rl_rollout",
            _video_dir(case_root, "rl_policy", str(case["id"])),
        )
    except Exception as exc:  # noqa: BLE001
        row["failure_stage"] = row.get("failure_stage") or "rl_generation_or_import"
        row["failure_reason"] = f"{type(exc).__name__}:{exc}"
    return row


def _run_diffusion(
    case: dict[str, Any],
    source_config: str,
    duration_s: float,
    case_root: Path,
    *,
    reuse_raw: bool = False,
) -> dict[str, Any]:
    row = _base(case, "diffusion")
    try:
        config = DiffusionSourceConfig.from_yaml(source_config)
        adapter = DiffusionMotionAdapter(config)
        raw_root = case_root / "raw"
        raw_path = raw_root / "results.npy"
        if reuse_raw:
            if not raw_path.is_file():
                raise FileNotFoundError(f"reusable MDM raw output not found: {raw_path}")
            payload = np.load(raw_path, allow_pickle=True).item()
            provenance = dict(payload.get("choreo_provenance") or {})
            text_values = payload.get("text")
            if text_values is None:
                text_values = []
            prompt = str(text_values[0] if isinstance(text_values, (list, tuple, np.ndarray)) else text_values)
            if provenance.get("synthetic_fixture") is not False:
                raise RuntimeError("reusable MDM output lacks real-generation provenance")
            if str(provenance.get("model") or "").lower() != "mdm":
                raise RuntimeError(f"reusable raw model is not MDM: {provenance}")
            if int(provenance.get("seed", -1)) != int(case["seed"]):
                raise RuntimeError(
                    f"reusable MDM seed mismatch: {provenance.get('seed')} != {case['seed']}"
                )
            if prompt.strip() != str(case["prompt"]).strip():
                raise RuntimeError(
                    f"reusable MDM prompt mismatch: {prompt!r} != {case['prompt']!r}"
                )
            motion = np.asarray(payload.get("motion"))
            if motion.size == 0 or not np.all(np.isfinite(motion)):
                raise RuntimeError("reusable MDM motion is empty or non-finite")
            generation = {
                "status": "reused",
                "output": str(raw_path),
                "verified_seed": int(case["seed"]),
                "verified_prompt": prompt,
                "synthetic_fixture": False,
            }
            row["generation_time_s"] = 0.0
        else:
            started = time.perf_counter()
            generation = adapter.generate(
                execute=True,
                overrides={
                    "prompt": str(case["prompt"]),
                    "seed": str(case["seed"]),
                    "duration": str(duration_s),
                    "output_dir": str(raw_root),
                },
            )
            row["generation_time_s"] = time.perf_counter() - started
        row["generation_status"] = generation
        if generation.get("status") not in {"ran", "reused"}:
            raise RuntimeError(str(generation.get("reason") or generation.get("stderr") or generation))
        started_ns = time.perf_counter_ns()
        conversion = adapter.convert_file(
            str(raw_path),
            library_root=str(case_root / "skills"),
            status_dir=str(case_root / "status"),
            tracker_audit=False,
        )
        row["processing_time_ms"] = (time.perf_counter_ns() - started_ns) / 1e6
        row["conversion_status"] = conversion
        if conversion.get("status") != "converted" or not conversion.get("output_skill"):
            raise RuntimeError(json.dumps(conversion, sort_keys=True))
        entry = Path(str(conversion["output_skill"]))
        payload = np.load(raw_path, allow_pickle=True).item()
        provenance = dict(payload.get("choreo_provenance") or {})
        if provenance.get("synthetic_fixture") is not False:
            raise RuntimeError("MDM output lacks real-generation provenance")
        row["model_provenance"] = provenance
        row["prompt"] = str(case["prompt"])
        row["seed"] = int(case["seed"])
        _audit(
            row,
            entry.parent,
            entry.name,
            "diffusion_generated",
            _video_dir(case_root, "diffusion", str(case["id"])),
        )
    except Exception as exc:  # noqa: BLE001
        row["failure_stage"] = row.get("failure_stage") or "diffusion_generation_or_import"
        row["failure_reason"] = f"{type(exc).__name__}:{exc}"
    return row


def _rate(rows: list[dict[str, Any]], key: str) -> float:
    return sum(bool(row.get(key)) for row in rows) / len(rows) if rows else 0.0


def aggregate(config: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    expected_ids = set(config["expected_case_ids"])
    actual_ids = {str(row["case_id"]) for row in rows}
    by_source = {}
    for source in SOURCE_NAMES:
        selected = [row for row in rows if row["source"] == source]
        execution_rows = [row for row in selected if row.get("execution_selected")]
        video_rows = [row for row in selected if row.get("video_selected")]
        threshold = float(config["thresholds"][source])
        import_rate = _rate(selected, "import_success")
        execution_rate = _rate(execution_rows, "execution_success")
        expected_source_count = int(config["expanded_case_counts"][source])
        video_required = int(
            config[source]["video_sample_count"] if source != "qpos" else 0
        )
        video_hashes = [str(row.get("video_sha256") or "") for row in video_rows]
        unique_video_hashes = {digest for digest in video_hashes if digest}
        videos_are_unique = bool(
            video_required == 0
            or (
                len(video_hashes) == video_required
                and len(unique_video_hashes) == video_required
            )
        )
        quality_limits = dict((config.get("trajectory_quality") or {}).get(source) or {})
        quality_complete = bool(
            not quality_limits
            or all(
                all(
                    key in (row.get("trajectory_quality") or {})
                    and np.isfinite(
                        float((row.get("trajectory_quality") or {})[key])
                    )
                    for key in quality_limits
                )
                for row in selected
            )
        )
        quality_maxima = {
            key: max(
                (
                    float((row.get("trajectory_quality") or {}).get(key, np.inf))
                    for row in selected
                ),
                default=0.0,
            )
            for key in quality_limits
        }
        quality_passed = bool(
            not quality_limits
            or (
                quality_complete
                and all(
                    quality_maxima[key] <= float(limit)
                    for key, limit in quality_limits.items()
                )
            )
        )
        by_source[source] = {
            "import_samples": len(selected),
            "expected_import_samples": expected_source_count,
            "import_successes": sum(bool(row.get("import_success")) for row in selected),
            "import_success_rate": import_rate,
            "execution_samples": len(execution_rows),
            "execution_successes": sum(bool(row.get("execution_success")) for row in execution_rows),
            "execution_success_rate": execution_rate,
            "execution_rate_given_import": _rate(
                [row for row in execution_rows if row.get("import_success")],
                "execution_success",
            ),
            "video_samples_required": video_required,
            "video_samples_written": sum(bool(row.get("video_success")) for row in video_rows),
            "video_unique_contents": len(unique_video_hashes),
            "video_content_unique": videos_are_unique,
            "trajectory_quality_limits": quality_limits,
            "trajectory_quality_maxima": quality_maxima,
            "trajectory_quality_complete": quality_complete,
            "trajectory_quality_passed": quality_passed,
            "video_paths": [row.get("video_path") for row in video_rows if row.get("video_success")],
            "threshold": threshold,
            "threshold_passed": bool(
                len(selected) == expected_source_count
                and import_rate >= threshold
                and execution_rows
                and execution_rate >= threshold
                and len(video_rows) == video_required
                and all(row.get("video_success") for row in video_rows)
                and videos_are_unique
                and quality_passed
            ),
            "mean_processing_time_ms": (
                float(np.mean([row["processing_time_ms"] for row in selected if row.get("processing_time_ms") is not None]))
                if any(row.get("processing_time_ms") is not None for row in selected)
                else None
            ),
        }
    complete = actual_ids == expected_ids
    return {
        "benchmark": config["benchmark_name"],
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "provenance": dict(config.get("verified_provenance") or config["provenance"]),
        "library_inventory_sha256": config["library_inventory_sha256"],
        "result_set_complete": complete,
        "result_cases": len(rows),
        "expected_cases": len(expected_ids),
        "per_source": by_source,
        "all_thresholds_passed": complete and all(v["threshold_passed"] for v in by_source.values()),
        "failures": [
            {
                "case_id": row["case_id"],
                "stage": row.get("failure_stage") or (
                    "trajectory_quality"
                    if row.get("source") in {"rl_policy", "diffusion"}
                    and any(
                        float((row.get("trajectory_quality") or {}).get(key, np.inf))
                        > float(limit)
                        for key, limit in (
                            (config.get("trajectory_quality") or {}).get(
                                row.get("source"), {}
                            )
                        ).items()
                    )
                    else "unknown"
                ),
                "reason": row.get("failure_reason") or (
                    "trajectory quality exceeds configured limit"
                    if row.get("source") in {"rl_policy", "diffusion"}
                    and any(
                        float((row.get("trajectory_quality") or {}).get(key, np.inf))
                        > float(limit)
                        for key, limit in (
                            (config.get("trajectory_quality") or {}).get(
                                row.get("source"), {}
                            )
                        ).items()
                    )
                    else "unspecified failure"
                ),
            }
            for row in rows
            if not row.get("import_success")
            or (row.get("execution_selected") and not row.get("execution_success"))
            or (row.get("video_selected") and not row.get("video_success"))
            or (
                row.get("source") in {"rl_policy", "diffusion"}
                and any(
                    float((row.get("trajectory_quality") or {}).get(key, np.inf))
                    > float(limit)
                    for key, limit in (
                        (config.get("trajectory_quality") or {}).get(
                            row.get("source"), {}
                        )
                    ).items()
                )
            )
        ],
    }


def render_report(metrics: dict[str, Any]) -> str:
    lines = [
        "# Table 5：异构来源接入（扩展样本）",
        "",
        f"生成时间：{metrics['generated_at']}",
        "",
        "动作库中的全部 Skill 均从标准 qpos 重新进入 adapter；导入成功要求 schema、有限数值、关节限位和保存/加载 round-trip 全部通过。执行成功要求冻结 GMT + Unitree G1 MuJoCo 完整执行、无跌倒并通过 admission。qpos 执行样本在运行前随机选定后固化为资产清单，库增长不会重新洗牌；RL/diffusion 视频同样在执行前随机选定。",
        "",
        "| 来源 | 导入样本 | 导入成功率 | 执行样本 | 执行成功率 | 随机视频 | 平均转换耗时 (ms) | 阈值 | 结论 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    display = {"qpos": "动作库 qpos 重转化", "rl_policy": "RL policy", "diffusion": "MDM diffusion"}
    for source in SOURCE_NAMES:
        value = metrics["per_source"][source]
        mean_ms = "—" if value["mean_processing_time_ms"] is None else f"{value['mean_processing_time_ms']:.3f}"
        videos = (
            "—" if value["video_samples_required"] == 0
            else (
                f"{value['video_samples_written']}/{value['video_samples_required']}"
                f"（唯一 {value['video_unique_contents']}）"
            )
        )
        lines.append(
            f"| {display[source]} | {value['import_samples']} | "
            f"{value['import_successes']}/{value['import_samples']} ({value['import_success_rate']:.1%}) | "
            f"{value['execution_samples']} | {value['execution_successes']}/{value['execution_samples']} "
            f"({value['execution_success_rate']:.1%}) | {videos} | {mean_ms} | "
            f"≥{value['threshold']:.0%} | {'通过' if value['threshold_passed'] else '未通过'} |"
        )
    lines.extend(["", f"总体阈值结论：{'全部通过' if metrics['all_thresholds_passed'] else '尚未全部通过'}。", ""])
    lines.extend([
        "## 生成轨迹质量",
        "",
        "| 来源 | 最大帧间关节步长 (rad) | 最大速度 (rad/s) | 最大加速度 (rad/s²) | 最大 jerk (rad/s³) | 结论 |",
        "|---|---:|---:|---:|---:|---|",
    ])
    for source in ("rl_policy", "diffusion"):
        value = metrics["per_source"][source]
        quality = value["trajectory_quality_maxima"]
        lines.append(
            f"| {display[source]} | {quality['max_abs_position_step_rad']:.4f} | "
            f"{quality['max_abs_velocity_rad_s']:.3f} | "
            f"{quality['max_abs_acceleration_rad_s2']:.3f} | "
            f"{quality['max_abs_jerk_rad_s3']:.3f} | "
            f"{'通过' if value['trajectory_quality_passed'] else '未通过'} |"
        )
    lines.append("")
    if metrics["failures"]:
        lines.extend(["## 失败样本", ""])
        for failure in metrics["failures"][:100]:
            lines.append(f"- `{failure['case_id']}`：{failure['stage']} — {failure['reason']}")
        if len(metrics["failures"]) > 100:
            lines.append(f"- 其余 {len(metrics['failures']) - 100} 个失败见机器可读结果。")
        lines.append("")
    lines.extend([
        "## 随机落盘视频",
        "",
    ])
    for source in ("rl_policy", "diffusion"):
        for path in metrics["per_source"][source]["video_paths"]:
            lines.append(f"- `{source}`：`{path}`")
    lines.extend([
        "",
        "## 固定来源版本",
        "",
        f"- 动作库 inventory SHA256：`{metrics['library_inventory_sha256']}`",
        f"- Unitree RL Gym commit：`{metrics['provenance']['unitree_rl_gym_commit']}`",
        f"- Unitree policy SHA256：`{metrics['provenance']['unitree_policy_sha256']}`",
        f"- MDM commit：`{metrics['provenance']['mdm_commit']}`",
        f"- MDM checkpoint SHA256：`{metrics['provenance']['mdm_checkpoint_sha256']}`",
        f"- CLIP weight SHA256：`{metrics['provenance']['clip_weight_sha256']}`",
        "",
    ])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--source", choices=("all", *SOURCE_NAMES), default="all")
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--force", action="store_true")
    parser.add_argument(
        "--reuse-raw",
        action="store_true",
        help="for diffusion, verify and reuse existing real MDM results.npy before re-conversion",
    )
    parser.add_argument("--check", action="store_true", help="validate and expand the manifest")
    args = parser.parse_args(argv)
    config = _load_config(args.config)
    groups = _expand_cases(config)
    if args.check:
        counts = config["expanded_case_counts"]
        print(
            "Extended Table 5 manifest valid: "
            f"{counts['qpos']} full-library qpos reimports "
            f"({config['qpos_library']['execution_sample_size']} execution audits) + "
            f"{counts['rl_policy']} RL + {counts['diffusion']} diffusion; "
            f"5 preselected random videos per generated source"
        )
        return 0
    config["verified_provenance"] = _verify_runtime_provenance(config, args.source)
    output_root = REPO_ROOT / str(config["output_root"])
    results_root = output_root / "results"
    results_root.mkdir(parents=True, exist_ok=True)
    selected_ids = set(args.case_id)
    known_ids = {str(case["id"]) for cases in groups.values() for case in cases}
    if selected_ids - known_ids:
        raise ValueError(f"unknown case ids: {sorted(selected_ids - known_ids)}")
    for source in SOURCE_NAMES:
        if args.source not in {"all", source}:
            continue
        for index, case in enumerate(groups[source], start=1):
            if selected_ids and case["id"] not in selected_ids:
                continue
            result_path = results_root / f"{case['id']}.json"
            if result_path.exists() and not args.force:
                previous = json.loads(result_path.read_text(encoding="utf-8"))
                was_selected = bool(previous.get("execution_selected", True))
                is_selected = bool(case.get("execution_selected", True))
                if source == "qpos" and was_selected and not is_selected:
                    # The library inventory can grow between resumptions.  A
                    # seeded random sample then changes even though the source
                    # asset already has a valid conversion result.  Reconcile
                    # deselected rows without replaying GMT; newly selected
                    # rows still fall through and receive a real audit below.
                    previous["execution_selected"] = False
                    previous["execution_success"] = None
                    previous["execution_status"] = "not_sampled"
                    if previous.get("failure_stage") == "tracker_execution":
                        previous.pop("failure_stage", None)
                        previous.pop("failure_reason", None)
                    _atomic_write(
                        result_path,
                        json.dumps(previous, indent=2, ensure_ascii=False),
                    )
                    continue
                if source == "qpos" and not was_selected and is_selected:
                    print(
                        f"reaudit selected {case['id']} "
                        f"({index}/{len(groups[source])})",
                        flush=True,
                    )
                else:
                    if index % 100 == 0 or source != "qpos":
                        print(f"resume {case['id']} ({index}/{len(groups[source])})")
                    continue
            print(f"run {case['id']} ({index}/{len(groups[source])})", flush=True)
            case_root = output_root / "artifacts" / str(case["id"])
            case_root.mkdir(parents=True, exist_ok=True)
            if source == "qpos":
                row = _run_qpos(case, case_root)
            elif source == "rl_policy":
                row = _run_rl(case, str(config["rl_policy"]["source_config"]), case_root)
            else:
                row = _run_diffusion(
                    case,
                    str(config["diffusion"]["source_config"]),
                    float(config["diffusion"]["duration_s"]),
                    case_root,
                    reuse_raw=bool(args.reuse_raw),
                )
            _atomic_write(result_path, json.dumps(row, indent=2, ensure_ascii=False))
    rows = [
        json.loads(path.read_text(encoding="utf-8"))
        for path in sorted(results_root.glob("*.json"))
    ]
    metrics = aggregate(config, rows)
    _atomic_write(output_root / "metrics.json", json.dumps(metrics, indent=2, ensure_ascii=False))
    _atomic_write(output_root / "table5.md", render_report(metrics))
    with (output_root / "cases.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        fields = [
            "case_id", "source", "source_asset_id", "import_success",
            "execution_selected", "execution_success", "video_selected",
            "video_success", "video_path", "processing_time_ms", "generation_time_s",
            "video_fps", "video_frame_count", "video_decodable",
            "minimum_joint_limit_margin_rad", "joint_limit_violation_values",
            "asset_id", "failure_stage", "failure_reason",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Table 5: {output_root / 'table5.md'}")
    return 0 if metrics["all_thresholds_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
