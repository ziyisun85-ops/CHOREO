from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
import sys
from typing import Any, Dict, List

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.tools.benchmark_g1_motion_capability import (  # type: ignore
    REPORT_MDM_COLUMNS,
    normalize_mdm_row_fields,
)
from scripts.tools.diagnose_g1_motion_capability_failures import (  # type: ignore
    FAILURE_FAMILIES,
)


OUTPUT_ROOT = REPO_ROOT / "outputs" / "benchmarks" / "g1_motion_capability_v1"
MDM_RESULTS_JSON = OUTPUT_ROOT / "mdm_gmr_results.json"
MDM_RESULTS_CSV = OUTPUT_ROOT / "mdm_gmr_results.csv"
REGISTRY_JSON = OUTPUT_ROOT / "verified_motion_candidate_registry_v1.json"
FULL_CLIP_CSV = OUTPUT_ROOT / "verified_motion_candidate_registry_full_clip.csv"
SUBCLIP_CSV = OUTPUT_ROOT / "verified_motion_candidate_registry_verified_subclip.csv"
SUMMARY_MD = OUTPUT_ROOT / "verified_motion_candidate_registry.md"
REGISTRY_COLUMNS = [
    "candidate_type",
    "action_id",
    "prompt",
    "seed",
    "raw_motion_hash",
    "mdm_checkpoint",
    "source_config",
    "gmr_revision",
    "retarget_profile",
    "resolved_adapter",
    "resolved_adapter_class",
    "resolved_adapter_module",
    "retarget_backend",
    "provenance_ok",
    "tracker",
    "audit_status",
    "verified_frame_range",
    "fps",
    "artifact_path",
]


def _load_json(path: Path, default):
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _write_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REGISTRY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _artifact_metadata(artifact_path: Path) -> Dict[str, Any]:
    metadata_path = artifact_path / "metadata.yaml"
    return yaml.safe_load(metadata_path.read_text(encoding="utf-8")) or {}


def _ensure_artifact_provenance(artifact_path: Path, row: Dict[str, Any]) -> Dict[str, Any]:
    metadata_path = artifact_path / "metadata.yaml"
    metadata = _artifact_metadata(artifact_path)
    source = metadata.setdefault("source", {})
    source_metadata = source.setdefault("metadata", {})
    changed = False
    for key in (
        "resolved_adapter",
        "resolved_adapter_class",
        "resolved_adapter_module",
        "retarget_profile",
        "retarget_backend",
        "gmr_revision",
    ):
        value = row.get(key)
        if value and not source_metadata.get(key):
            source_metadata[key] = value
            changed = True
    if changed:
        metadata_path.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")
    return metadata


def _conversion_status(sample_dir: Path, row: Dict[str, Any]) -> Dict[str, Any]:
    if row["status"] == "full_clip_pass":
        return _load_json(sample_dir / "conversion_status.json", {})
    start = int(row["best_found_verified_subclip_start"])
    end = int(row["best_found_verified_subclip_end"])
    cache_dir = sample_dir / "subclip_cache" / f"{start:04d}_{end:04d}"
    return _load_json(cache_dir / "conversion_status.json", {})


def _candidate_entry(row: Dict[str, Any]) -> Dict[str, Any]:
    sample_dir = Path(row["artifact_directory"])
    source_config = yaml.safe_load(Path(row["source_config"]).read_text(encoding="utf-8")) or {}
    raw_motion_path = sample_dir / "raw" / "results.npy"
    conversion = _conversion_status(sample_dir, row)
    artifact_path = Path(conversion["output_skill"])
    metadata = _ensure_artifact_provenance(artifact_path, row)
    start = int(row["best_found_verified_subclip_start"] or 0)
    end = int(row["best_found_verified_subclip_end"] or row["output_frames"])
    audit_status = (
        (((conversion.get("diagnostics") or {}).get("tracker_audit")) or {}).get("status")
        or metadata.get("tracker_audit", {}).get("status")
        or row.get("tracker_audit_summary")
        or ""
    )
    return {
        "candidate_type": "full_clip" if row["status"] == "full_clip_pass" else "verified_subclip",
        "action_id": row["action_id"],
        "prompt": row["prompt"],
        "seed": row["seed"],
        "raw_motion_hash": _sha256(raw_motion_path),
        "mdm_checkpoint": str((((source_config.get("model") or {}).get("checkpoint_path")) or "")),
        "source_config": row["source_config"],
        "gmr_revision": row["gmr_revision"],
        "retarget_profile": row["retarget_profile"],
        "resolved_adapter": row["resolved_adapter"],
        "resolved_adapter_class": row["resolved_adapter_class"],
        "resolved_adapter_module": row["resolved_adapter_module"],
        "retarget_backend": row["retarget_backend"],
        "provenance_ok": row["provenance_ok"],
        "tracker": str((((metadata.get("tracking") or {}).get("primary_tracker")) or "gmt_g1")),
        "audit_status": str(audit_status),
        "verified_frame_range": f"[{start}, {end})",
        "fps": row["fps"],
        "artifact_path": str(artifact_path),
    }


def _remaining_failures(rows: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    grouped: Dict[str, List[str]] = {}
    for row in rows:
        if row["status"] in {"full_clip_pass", "verified_subclip_pass"}:
            continue
        family = FAILURE_FAMILIES.get(str(row["action_id"]), "other")
        grouped.setdefault(family, []).append(str(row["action_id"]))
    for actions in grouped.values():
        actions.sort()
    return dict(sorted(grouped.items(), key=lambda item: item[0]))


def _write_summary(
    *,
    full_clip: List[Dict[str, Any]],
    subclip: List[Dict[str, Any]],
    remaining_failures: Dict[str, List[str]],
) -> None:
    lines = [
        "# Verified Motion Candidate Registry v1",
        "",
        f"- full-clip candidates: {len(full_clip)}",
        f"- verified-subclip candidates: {len(subclip)}",
        f"- remaining failures: {sum(len(v) for v in remaining_failures.values())}",
        "",
        "## Full-clip candidates",
        "",
        "| action_id | prompt | seed | verified frame range | artifact path |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in full_clip:
        lines.append(
            f"| {row['action_id']} | {row['prompt']} | {row['seed']} | {row['verified_frame_range']} | {row['artifact_path']} |"
        )
    lines.extend(
        [
            "",
            "## Verified-subclip candidates",
            "",
            "| action_id | prompt | seed | verified frame range | artifact path |",
            "| --- | --- | --- | --- | --- |",
        ]
    )
    for row in subclip:
        lines.append(
            f"| {row['action_id']} | {row['prompt']} | {row['seed']} | {row['verified_frame_range']} | {row['artifact_path']} |"
        )
    lines.extend(["", "## Remaining failure actions by family", ""])
    for family, actions in remaining_failures.items():
        lines.append(f"- {family}: {', '.join(actions)}")
    SUMMARY_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    rows = _load_json(MDM_RESULTS_JSON, [])
    normalized_rows = [normalize_mdm_row_fields(dict(row)) for row in rows]
    _write_json(MDM_RESULTS_JSON, normalized_rows)

    for row in normalized_rows:
        sample_dir = Path(row["artifact_directory"])
        row_path = sample_dir / "row.json"
        if row_path.exists():
            _write_json(row_path, normalize_mdm_row_fields(_load_json(row_path, {})))

    with MDM_RESULTS_CSV.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_MDM_COLUMNS)
        writer.writeheader()
        for row in normalized_rows:
            writer.writerow({key: row.get(key) for key in REPORT_MDM_COLUMNS})

    full_clip = [_candidate_entry(row) for row in normalized_rows if row["status"] == "full_clip_pass"]
    subclip = [_candidate_entry(row) for row in normalized_rows if row["status"] == "verified_subclip_pass"]
    full_clip.sort(key=lambda row: row["action_id"])
    subclip.sort(key=lambda row: row["action_id"])
    remaining_failures = _remaining_failures(normalized_rows)

    registry = {
        "registry_version": "verified_motion_candidate_registry_v1",
        "source_benchmark": str(MDM_RESULTS_JSON),
        "full_clip_candidates": full_clip,
        "verified_subclip_candidates": subclip,
        "remaining_failures_by_family": remaining_failures,
    }
    _write_json(REGISTRY_JSON, registry)
    _write_csv(FULL_CLIP_CSV, full_clip)
    _write_csv(SUBCLIP_CSV, subclip)
    _write_summary(
        full_clip=full_clip,
        subclip=subclip,
        remaining_failures=remaining_failures,
    )
    print(
        f"Verified Motion Candidate Registry written: full_clip={len(full_clip)} verified_subclip={len(subclip)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
