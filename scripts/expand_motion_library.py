"""Promote existing Source Adapter outputs through the production admission gate.

This script does not convert motion itself. It resumes verified Source Adapter
artifacts, applies semantic identity, deduplicates, then runs the existing real
GMT/boundary ValidationGate and transactional registrar.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any, Iterable

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.skill import load_skill, save_skill
from source_adapter.validation_gate.gate import ValidationGate
from source_adapter.validation_gate.registry_writer import ApprovedSkillRegistrar


OUTPUT_ROOT = REPO_ROOT / "outputs" / "motion_library_expansion"
PRODUCTION_ROOT = REPO_ROOT / "assets" / "actions" / "skills"
REQUEST_RESULTS = (
    REPO_ROOT / "outputs" / "source_adapter_benchmark" / "request_v2" / "results"
)
REQUEST_SKILLS = (
    REPO_ROOT
    / "outputs"
    / "source_adapter_benchmark"
    / "request_v2"
    / "registered_skills"
)
CAPABILITY_RESULTS = (
    REPO_ROOT
    / "outputs"
    / "benchmarks"
    / "g1_motion_capability_v1"
    / "gmt_native_results.json"
)
LEGACY_CANDIDATES = REPO_ROOT / "assets" / "actions" / "candidates" / "legacy"
SEMANTIC_CANDIDATES = REPO_ROOT / "assets" / "actions" / "candidates" / "semantic"
G1_MOVES_ROOT = REPO_ROOT / "external_assets" / "datasets" / "g1-moves"
OPENHE_ROOT = REPO_ROOT / "external_assets" / "motion_sources" / "openhe_g1" / "raw"
G1_MOVES_REVISION = "895d064b2385725e6aabf540461c219afc3e0916"


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def _fingerprint(qpos: np.ndarray) -> str:
    """Semantic dedup trajectory hash at the recorded 1e-4 numeric threshold."""
    quantized = np.ascontiguousarray(np.round(np.asarray(qpos, dtype=np.float32), 4))
    return hashlib.sha256(quantized.tobytes()).hexdigest()


def _semantic_label(action_id: str) -> str:
    value = action_id.lower()
    if "sprint" in value or "run" in value:
        return "running"
    if "jump" in value:
        return "jumping"
    if "fight" in value or "punch" in value:
        return "fighting"
    if "dance" in value:
        return "dancing"
    if "kick" in value:
        return "kicking"
    if "crouch" in value or "squat" in value:
        return "crouching"
    if "stand_up" in value or "getup" in value or "get_up" in value:
        return "standing_up"
    if "turn" in value:
        return "turning"
    if "walk" in value:
        return "walking"
    return "posture"


def _request_candidates() -> Iterable[dict[str, Any]]:
    for path in sorted(REQUEST_RESULTS.glob("*.json")):
        row = json.loads(path.read_text(encoding="utf-8"))
        if not row.get("registered") or not row.get("asset_id"):
            continue
        action_id = str(row["case_id"])
        yield {
            "action_id": action_id,
            "semantic_label": _semantic_label(str(row.get("motion_semantics") or action_id)),
            "category": str(row.get("category") or "unknown"),
            "source": str(row.get("source") or "unknown"),
            "source_path": str(REQUEST_SKILLS / str(row["asset_id"])),
            "prior_result": str(path),
        }


def _capability_candidates(*, specialized_only: bool) -> Iterable[dict[str, Any]]:
    rows = json.loads(CAPABILITY_RESULTS.read_text(encoding="utf-8"))
    for row in rows:
        if not row.get("full_clip_pass"):
            continue
        action_id = str(row["action_id"])
        is_lafan_semantic = action_id.startswith("lafan1_g1_sem_")
        if specialized_only == is_lafan_semantic:
            continue
        if is_lafan_semantic and not any(
            token in action_id for token in ("dance", "fight", "jumps", "run", "sprint")
        ):
            continue
        artifact = Path(str(row["artifact_directory"]))
        entries = sorted(
            path.parent
            for path in (artifact / "library").glob("*/metadata.yaml")
        )
        if len(entries) != 1:
            continue
        yield {
            "action_id": action_id,
            "semantic_label": _semantic_label(action_id),
            "category": (
                "locomotion"
                if _semantic_label(action_id) in {"running", "walking", "turning"}
                else "expressive_dance"
                if _semantic_label(action_id) == "dancing"
                else "dynamic_contact"
            ),
            "source": "lafan1_retargeted" if is_lafan_semantic else "gmt_reference_motion",
            "source_path": str(entries[0]),
            "prior_result": str(CAPABILITY_RESULTS),
        }


def _skill_candidates(root: Path, source: str, prefix: str = "") -> Iterable[dict[str, Any]]:
    for metadata in sorted(root.rglob("metadata.yaml")):
        source_path = metadata.parent
        try:
            payload = yaml.safe_load(metadata.read_text(encoding="utf-8")) or {}
            name = str((payload.get("identity") or {}).get("name") or source_path.name)
        except (OSError, ValueError, yaml.YAMLError):
            continue
        action_id = f"{prefix}{name}"
        yield {
            "action_id": action_id,
            "semantic_label": _semantic_label(action_id),
            "category": (
                "locomotion"
                if _semantic_label(action_id) in {"running", "walking", "turning"}
                else "expressive_dance"
                if _semantic_label(action_id) == "dancing"
                else "dynamic_contact"
            ),
            "source": source,
            "source_path": str(source_path),
            "prior_result": str(metadata),
        }


def _previous_action_ids() -> set[str]:
    handled: set[str] = set()
    for checkpoint in OUTPUT_ROOT.glob("iteration_*/checkpoint.json"):
        try:
            payload = json.loads(checkpoint.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        handled.update(
            str(row["action_id"])
            for row in payload.get("results", [])
            if row.get("action_id") and row.get("status") != "failed"
        )
    return handled


def _semantic_candidates() -> list[dict[str, Any]]:
    handled = _previous_action_ids()
    buckets: dict[str, list[tuple[tuple[float, float, str], dict[str, Any]]]] = {}
    for item in _skill_candidates(SEMANTIC_CANDIDATES, "lafan1_retargeted_semantic"):
        if item["action_id"] in handled:
            continue
        metadata_path = Path(item["prior_result"])
        try:
            metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}
        except (OSError, ValueError, yaml.YAMLError):
            continue
        segmentation = dict(
            metadata.get("segmentation")
            or (metadata.get("semantics") or {}).get("segmentation")
            or {}
        )
        quality = dict(metadata.get("quality") or {})
        if not bool(segmentation.get("planner_candidate")) or bool(segmentation.get("material_only")):
            continue
        if not bool(quality.get("runtime_valid")) or bool(quality.get("fell")):
            continue
        if float(quality.get("foot_slip_score", float("inf"))) > 0.20:
            continue
        transition = float(segmentation.get("transition_suitability_score", 0.0))
        risk = float(segmentation.get("tracker_risk_score", 1.0))
        if transition < 0.60:
            continue
        item["preflight"] = {
            "transition_suitability_score": transition,
            "tracker_risk_score": risk,
            "prior_foot_slip_score": float(quality["foot_slip_score"]),
        }
        buckets.setdefault(str(item["semantic_label"]), []).append(
            ((risk, -transition, str(item["action_id"])), item)
        )
    for rows in buckets.values():
        rows.sort(key=lambda pair: pair[0])
    priority = [
        "standing_up", "jumping", "fighting", "kicking", "dancing",
        "running", "turning", "crouching", "walking", "posture",
    ]
    ordered: list[dict[str, Any]] = []
    while any(buckets.values()):
        for label in priority:
            rows = buckets.get(label) or []
            if rows:
                ordered.append(rows.pop(0)[1])
        for label in sorted(set(buckets) - set(priority)):
            rows = buckets[label]
            if rows:
                ordered.append(rows.pop(0)[1])
    return ordered


def candidates_for_iteration(iteration: int) -> list[dict[str, Any]]:
    if iteration == 1:
        return list(_request_candidates())
    if iteration == 2:
        return list(_capability_candidates(specialized_only=False))
    if iteration == 3:
        return list(_capability_candidates(specialized_only=True))
    if iteration == 5:
        return []
    if iteration == 6:
        return _semantic_candidates()
    raise ValueError("iteration must be 1 through 6")


def _g1_moves_candidates() -> list[dict[str, Any]]:
    rows = []
    for path in sorted(G1_MOVES_ROOT.rglob("*.pkl")):
        category = path.relative_to(G1_MOVES_ROOT).parts[0]
        action_id = f"g1moves_{category}_{path.stem}".lower()
        rows.append(
            {
                "action_id": action_id,
                "semantic_label": "dancing" if category == "dance" else "fighting",
                "category": "expressive_dance" if category == "dance" else "dynamic_contact",
                "source": "g1_moves",
                "source_path": str(path),
                "source_group": category,
                "source_url": "https://huggingface.co/datasets/exptech/g1-moves",
                "source_revision": G1_MOVES_REVISION,
                "license": "CC-BY-4.0",
            }
        )
    return rows


def _openhe_candidates() -> list[dict[str, Any]]:
    rows = []
    for path in sorted(OPENHE_ROOT.rglob("*.pkl")):
        group = path.relative_to(OPENHE_ROOT).parts[0]
        action_id = f"openhe_{group}_{path.stem}".lower()
        rows.append(
            {
                "action_id": action_id,
                "semantic_label": _semantic_label(str(path)),
                "category": (
                    "locomotion"
                    if _semantic_label(str(path)) in {"running", "walking", "turning"}
                    else "expressive_dance"
                    if _semantic_label(str(path)) == "dancing"
                    else "dynamic_contact"
                ),
                "source": "openhe_g1_qpos",
                "source_path": str(path),
                "source_group": group,
                "source_url": "https://huggingface.co/OpenHESim",
                "license": "see source asset provenance",
            }
        )
    return rows


def _run_raw_qpos_iteration(iteration: int, selected: list[dict[str, Any]], limit: int) -> dict[str, Any]:
    from source_adapter.onboarding.onboarding_agent import OnboardingAgent

    iteration_root = OUTPUT_ROOT / f"iteration_{iteration}"
    intake_root = iteration_root / "intake"
    agent = OnboardingAgent(
        intake_dir=intake_root,
        pending_root=iteration_root / "pending",
        repo_root=REPO_ROOT,
        run_gmt_checks=True,
        planner_visible=True,
    )
    selected = selected[:limit]
    results: list[dict[str, Any]] = []
    checkpoint = {
        "iteration": iteration,
        "candidate_limit": limit,
        "deduplication": {
            "method": "semantic_label + SHA256(float32 qpos rounded to 4 decimals)",
            "numeric_threshold": 0.0001,
        },
        "selected_candidates": len(selected),
        "results": results,
    }
    checkpoint_path = iteration_root / "checkpoint.json"
    for index, item in enumerate(selected, start=1):
        row = dict(item)
        row["index"] = index
        try:
            source = Path(item["source_path"])
            target_dir = intake_root / str(item.get("source_group") or source.parent.parent.name)
            target_dir.mkdir(parents=True, exist_ok=True)
            intake_path = target_dir / f"{item['action_id']}.pkl"
            shutil.copy2(source, intake_path)
            row["source_sha256"] = hashlib.sha256(source.read_bytes()).hexdigest()
            result = agent.onboard(intake_path, execute=True)
            row["onboarding_result"] = result.to_dict()
            row["status"] = result.status
            row["registered"] = result.status == "registered"
            if row["registered"]:
                row["asset_id"] = Path(str(result.library_entry)).name
                row["production_path"] = str(Path(str(result.library_root)) / str(result.library_entry))
        except Exception as exc:  # noqa: BLE001
            row.update(status="failed", registered=False, failure_reason=f"{type(exc).__name__}:{exc}")
        results.append(row)
        _atomic_json(checkpoint_path, checkpoint)
        print(f"[{index}/{len(selected)}] {item['action_id']}: {row['status']}", flush=True)
    checkpoint["summary"] = {
        "registered": sum(bool(row.get("registered")) for row in results),
        "deduplicated": 0,
        "rejected": sum(row.get("status") == "rejected" for row in results),
        "blocked": sum(row.get("status") == "blocked" for row in results),
        "failed": sum(row.get("status") == "failed" for row in results),
    }
    _atomic_json(checkpoint_path, checkpoint)
    return checkpoint


def _production_keys() -> set[tuple[str, str]]:
    keys: set[tuple[str, str]] = set()
    for metadata in PRODUCTION_ROOT.glob("*/metadata.yaml"):
        try:
            motion = load_skill(str(PRODUCTION_ROOT), metadata.parent.name)
        except (OSError, ValueError):
            continue
        label = str(
            motion.semantic_metadata.get("semantic_label")
            or _semantic_label(str(motion.action_id or motion.name))
        )
        keys.add((label, _fingerprint(motion.qpos)))
    return keys


def _load_source_motion(source_path: Path, staging_root: Path):
    try:
        return load_skill(str(source_path.parent), source_path.name)
    except ValueError as exc:
        message = str(exc)
        if (
            ("identity.asset_id" not in message or "must match directory" not in message)
            and "identity.action_id is required" not in message
        ):
            raise
    metadata = yaml.safe_load((source_path / "metadata.yaml").read_text(encoding="utf-8")) or {}
    identity = metadata.setdefault("identity", {})
    asset_id = str(identity.get("asset_id") or "")
    if not asset_id:
        raise ValueError(f"{source_path}: missing identity.asset_id")
    normalized = staging_root / asset_id
    if not normalized.exists():
        normalized.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(source_path, normalized)
    normalized_metadata = normalized / "metadata.yaml"
    staged = yaml.safe_load(normalized_metadata.read_text(encoding="utf-8")) or {}
    staged_identity = staged.setdefault("identity", {})
    if not staged_identity.get("action_id"):
        # ponytail: normalize legacy candidates only in the disposable iteration copy.
        staged_identity["action_id"] = str(staged_identity.get("name") or source_path.name)
        temporary = normalized_metadata.with_suffix(".yaml.tmp")
        temporary.write_text(yaml.safe_dump(staged, sort_keys=False), encoding="utf-8")
        temporary.replace(normalized_metadata)
    return load_skill(str(normalized.parent), normalized.name)


def _prepare_candidate(item: dict[str, Any], pending_root: Path, staging_root: Path) -> Path:
    source_path = Path(item["source_path"])
    motion = _load_source_motion(source_path, staging_root)
    action_id = str(item["action_id"])
    motion.name = action_id
    motion.action_id = action_id
    motion.semantic_metadata.update(
        {
            "semantic_label": str(item["semantic_label"]),
            "action_category": str(item["category"]),
            "motion_library_expansion_source": str(source_path),
        }
    )
    return save_skill(motion, str(pending_root))


def run_iteration(iteration: int, limit: int) -> dict[str, Any]:
    if iteration == 4:
        return _run_raw_qpos_iteration(iteration, _g1_moves_candidates(), limit)
    if iteration == 5:
        return _run_raw_qpos_iteration(iteration, _openhe_candidates(), limit)
    iteration_root = OUTPUT_ROOT / f"iteration_{iteration}"
    pending_root = iteration_root / "pending"
    rejected_root = iteration_root / "rejected"
    staging_root = iteration_root / "source_assets"
    gate = ValidationGate(
        gmt_config=str(REPO_ROOT / "configs" / "harness.yaml"),
        library_root=str(PRODUCTION_ROOT),
        pending_root=pending_root,
        quarantine_root=rejected_root,
        outputs_root=iteration_root / "validation",
        run_gmt_checks=True,
    )
    registrar = ApprovedSkillRegistrar()
    known = _production_keys()
    results: list[dict[str, Any]] = []
    selected = candidates_for_iteration(iteration)[:limit]
    checkpoint = {
        "iteration": iteration,
        "candidate_limit": limit,
        "deduplication": {
            "method": "semantic_label + SHA256(float32 qpos rounded to 4 decimals)",
            "numeric_threshold": 0.0001,
        },
        "selected_candidates": len(selected),
        "results": results,
    }
    checkpoint_path = iteration_root / "checkpoint.json"
    for index, item in enumerate(selected, start=1):
        row = dict(item)
        row["index"] = index
        try:
            source_path = Path(item["source_path"])
            source_motion = _load_source_motion(source_path, staging_root)
            key = (str(item["semantic_label"]), _fingerprint(source_motion.qpos))
            row["trajectory_fingerprint"] = key[1]
            if key in known:
                row.update(status="deduplicated", registered=False)
            else:
                candidate = _prepare_candidate(item, pending_root, staging_root)
                row["candidate_path"] = str(candidate)
                record = gate.admit(candidate)
                row["approval_record"] = record.report_path
                row["checks"] = record.checks
                if not record.approved:
                    row.update(status="rejected", registered=False)
                else:
                    token = registrar.register(record, planner_visible=True)
                    row.update(
                        status="registered",
                        registered=True,
                        asset_id=token.approved_path.name,
                        production_path=str(token.approved_path),
                    )
                    known.add(key)
        except Exception as exc:  # noqa: BLE001
            row.update(
                status="failed",
                registered=False,
                failure_reason=f"{type(exc).__name__}:{exc}",
            )
        results.append(row)
        _atomic_json(checkpoint_path, checkpoint)
        print(f"[{index}/{len(selected)}] {item['action_id']}: {row['status']}", flush=True)
    checkpoint["summary"] = {
        "registered": sum(bool(row.get("registered")) for row in results),
        "deduplicated": sum(row.get("status") == "deduplicated" for row in results),
        "rejected": sum(row.get("status") == "rejected" for row in results),
        "failed": sum(row.get("status") == "failed" for row in results),
    }
    _atomic_json(checkpoint_path, checkpoint)
    return checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iteration", type=int, required=True, choices=tuple(range(1, 7)))
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    result = run_iteration(args.iteration, max(0, min(int(args.limit), 2000)))
    print(json.dumps(result["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
