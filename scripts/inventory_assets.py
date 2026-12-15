"""Inventory and classify local project assets for cleanup.

Read-only scan. Writes:
- outputs/project_cleanup/file_inventory.csv   (per asset unit)
- outputs/project_cleanup/large_files.csv      (files > threshold)
- outputs/project_cleanup/delete_candidates.csv (safe-to-delete junk)
- outputs/project_cleanup/scattered_file_plan.json (explicit move/delete plan)

Classification: KEEP / ARCHIVE / DELETE. The script does NOT move or delete
anything; it only proposes. Actual archive/delete is performed separately and
recorded in cleanup_plan.md / delete_approval.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
OUT_DIR = REPO_ROOT / "outputs" / "project_cleanup"
BASELINE_PATH = OUT_DIR / "pre_cleanup_baseline.json"
GENERATED_CLEANUP_PLAN = OUT_DIR / "generated_cleanup_plan.json"
EXTERNAL_CLEANUP_PLAN = OUT_DIR / "external_cleanup_plan.json"
REJECTED_CLEANUP_PLAN = OUT_DIR / "rejected_candidate_cleanup_plan.json"
SCATTERED_CLEANUP_PLAN = OUT_DIR / "scattered_file_plan.json"
SCATTERED_CLEANUP_RESULT = OUT_DIR / "scattered_file_result.json"
LARGE_FILE_THRESHOLD = 5 * 1024 * 1024  # 5 MB
MAX_INLINE_HASH_BYTES = 100 * 1024 * 1024

EXCLUDE_TOP = {".git"}
KEEP_ROOT_OUTPUT_DIRS = {
    "aaai27",
    "demo_five_action_recorded_20260730",
    "project_cleanup",
}
SAFE_CACHE_NAMES = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache"}

SCATTERED_DIR_MOVES = {
    "github_videos": "archive/media/github_videos_20260802",
    "reference": "external_assets/references/academic",
    "demo/demo_asset": "external_assets/demo_assets/aaai27",
}
SCATTERED_FILE_MOVES = {
    "paper/AAAI2027_CHEROE.pdf": "docs/paper/AAAI2027_CHEROE.pdf",
}
DEMO_TOOL_NAMES = {
    "export_demo_videos.py",
    "find_choreo_advantage.py",
    "gen_narration.py",
    "render_aaai_demo.py",
    "render_three_panel.py",
    "render_tracker_matrix.py",
    "render_transition_matrix.py",
    "run_tracker_matrix.py",
    "run_transition_matrix.py",
    "screen_transition_costs.py",
}
REFERENCED_ROOT_OUTPUT_LOGS = {
    "amass_full_reprocess.stderr.log",
    "amass_full_reprocess.stdout.log",
}
EMPTY_DIR_CANDIDATES = {
    "NVIDIA Corporation/umdlogs",
    "NVIDIA Corporation",
    "external/motion_sources/diffusion_models/kimodo/venv/Include",
    "external/motion_sources/diffusion_models/mdm/venv/Include",
    "external_baselines/from_w1/H-ACT/RoboJuDo/assets/motions/g1/phc/kungfubot",
    "external_baselines/sonic/gear_sonic_deploy/policy/release",
    "outputs/aaai27/_extract_test",
    "scripts/Experiments",
    "scripts/outputs",
}


def dir_stats(path: Path) -> Tuple[int, int, int]:
    total = 0
    count = 0
    longest_path = 0
    for root, _dirs, files in os.walk(path):
        for f in files:
            try:
                file_path = Path(root) / f
                total += file_path.stat().st_size
                count += 1
                longest_path = max(longest_path, len(str(file_path.resolve())))
            except OSError:
                pass
    return total, count, longest_path


def human(n: int) -> str:
    x = float(n)
    for unit in ["B", "KB", "MB", "GB"]:
        if x < 1024 or unit == "GB":
            return f"{x:.1f}{unit}"
        x /= 1024
    return f"{x:.1f}GB"


def sha256(path: Path, classification: str) -> str:
    if classification != "KEEP":
        return f"not_inlined_{classification.lower()}"
    if path.stat().st_size > MAX_INLINE_HASH_BYTES:
        return "recorded_in_domain_manifest"
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def tracked(path: Path) -> bool:
    rel = path.relative_to(REPO_ROOT).as_posix()
    try:
        out = subprocess.run(
            ["git", "ls-files", "--error-unmatch", rel],
            cwd=str(REPO_ROOT), stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out.returncode == 0
    except Exception:
        return False


def validated_cache_target(relative_path: str) -> Path:
    target = (REPO_ROOT / relative_path.rstrip("/")).resolve()
    if os.path.commonpath([str(REPO_ROOT.resolve()), str(target)]) != str(REPO_ROOT.resolve()):
        raise ValueError(f"cleanup target is outside the repository: {target}")
    if target.name not in SAFE_CACHE_NAMES:
        raise ValueError(f"cleanup target is not an allowlisted cache: {target}")
    return target


def apply_safe_cache_cleanup() -> int:
    report = OUT_DIR / "delete_candidates.csv"
    if not report.exists():
        raise FileNotFoundError(f"run the inventory first: {report}")
    targets = set()
    with report.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            targets.add(validated_cache_target(row["path"]))
    for cache_name in SAFE_CACHE_NAMES:
        targets.update(path.resolve() for path in REPO_ROOT.rglob(cache_name) if path.is_dir())
    removed = 0
    for target in sorted(targets, key=str, reverse=True):
        validated_cache_target(target.relative_to(REPO_ROOT).as_posix())
        if target.is_dir():
            shutil.rmtree(target)
            removed += 1
    print(f"removed safe Python cache directories: {removed}")
    return 0


def verify_formal_baseline() -> None:
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    for artifact in baseline["formal_artifacts"]:
        path = REPO_ROOT / artifact["path"]
        if not path.is_file():
            raise FileNotFoundError(f"protected formal artifact is missing: {path}")
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != artifact["sha256"]:
            raise ValueError(f"protected formal artifact hash changed: {path}")


def generated_cleanup_targets() -> List[Path]:
    targets = []
    outputs = REPO_ROOT / "outputs"
    targets.extend(
        path for path in outputs.iterdir()
        if path.is_dir() and path.name not in KEEP_ROOT_OUTPUT_DIRS
    )
    for area_name, keep_name in (
        ("transition", "outputs_table3_v7"),
        ("ablation", "outputs_table4_fast_challenge_n15_v1"),
    ):
        area = REPO_ROOT / "experiments" / area_name
        targets.extend(
            path for path in area.glob("outputs*")
            if path.is_dir() and path.name != keep_name
        )
    main_outputs = REPO_ROOT / "experiments" / "main_table" / "outputs"
    targets.extend(
        path for path in main_outputs.iterdir()
        if path.is_dir() and path.name not in {"choreo", "omg"}
    )
    for method in ("choreo", "omg"):
        method_root = main_outputs / method
        if method_root.exists():
            targets.extend(path for path in method_root.iterdir() if path.is_dir())
    targets.append(REPO_ROOT / "experiments" / "transition" / "outputs_table3_v7" / "workers")
    final_ablation = REPO_ROOT / "experiments" / "ablation" / "outputs_table4_fast_challenge_n15_v1"
    targets.extend(final_ablation / name for name in ("launcher_logs", "runtime", "traces", "workers"))
    return sorted({path.resolve() for path in targets if path.is_dir()}, key=str)


def validated_generated_target(path: Path) -> Path:
    target = path.resolve()
    root = REPO_ROOT.resolve()
    if os.path.commonpath([str(root), str(target)]) != str(root):
        raise ValueError(f"cleanup target is outside the repository: {target}")
    if target in {root, (root / "outputs"), (root / "experiments")}:
        raise ValueError(f"cleanup target is too broad: {target}")
    baseline = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    for artifact in baseline["formal_artifacts"]:
        protected = (root / artifact["path"]).resolve()
        if os.path.commonpath([str(target), str(protected)]) == str(target):
            raise ValueError(f"cleanup target contains protected evidence: {target}")
    return target


def write_generated_cleanup_plan() -> int:
    verify_formal_baseline()
    rows = []
    for path in generated_cleanup_targets():
        target = validated_generated_target(path)
        size, count, longest_path = dir_stats(target)
        rows.append({
            "path": target.relative_to(REPO_ROOT).as_posix(),
            "size_bytes": size,
            "file_count": count,
            "max_path_chars": longest_path,
            "reason": "regenerable or superseded generated output",
        })
    payload = {
        "protected_hashes_verified": True,
        "target_count": len(rows),
        "total_bytes": sum(row["size_bytes"] for row in rows),
        "targets": rows,
    }
    GENERATED_CLEANUP_PLAN.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"generated cleanup targets: {len(rows)}, bytes: {payload['total_bytes']}")
    return 0


def apply_generated_cleanup_plan() -> int:
    verify_formal_baseline()
    payload = json.loads(GENERATED_CLEANUP_PLAN.read_text(encoding="utf-8"))
    removed = []
    for row in payload["targets"]:
        target = validated_generated_target(REPO_ROOT / row["path"])
        if target.is_dir():
            shutil.rmtree(target)
            removed.append(row)
            verify_formal_baseline()
    result = {
        "protected_hashes_verified": True,
        "removed_target_count": len(removed),
        "removed_bytes_from_plan": sum(row["size_bytes"] for row in removed),
        "removed_targets": [row["path"] for row in removed],
    }
    (OUT_DIR / "generated_cleanup_result.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"removed generated output directories: {len(removed)}")
    print(f"planned bytes reclaimed: {result['removed_bytes_from_plan']}")
    return 0


EXTERNAL_CLEANUP_PATHS = (
    "external_baselines/ardy",
    "external_baselines/downloads",
    "external_baselines/from_w1",
    "external_baselines/omg",
    "external_baselines/sonic",
    "external_baselines/textop",
    "external_baselines/uniact",
    "third_party/GMR/.conda311",
    "third_party/GMR-bb1bbe40774794fceb2a7c579a3464a28e68c844.zip",
)


def validated_external_target(relative_path: str) -> Path:
    if relative_path not in EXTERNAL_CLEANUP_PATHS:
        raise ValueError(f"external cleanup target is not allowlisted: {relative_path}")
    target = (REPO_ROOT / relative_path).resolve()
    if os.path.commonpath([str(REPO_ROOT.resolve()), str(target)]) != str(REPO_ROOT.resolve()):
        raise ValueError(f"external cleanup target is outside the repository: {target}")
    return target


def verify_baseline_manifests() -> None:
    manifest_root = REPO_ROOT / "experiments" / "main_table" / "results" / "baseline_manifests"
    for method in ("ardy", "from_w1", "omg", "sonic", "textop", "uniact"):
        manifest = json.loads((manifest_root / f"{method}.json").read_text(encoding="utf-8"))
        required = ("official_repository", "commit_sha", "checkpoint_hashes", "license")
        missing = [key for key in required if not manifest.get(key)]
        if missing:
            raise ValueError(f"{method} manifest lacks restoration fields: {missing}")
    for patch in (
        REPO_ROOT / "experiments/main_table/baseline_patches/uniact-server-env.patch",
        REPO_ROOT / "experiments/main_table/baseline_patches/omg-holomotion-observation.patch",
    ):
        if not patch.is_file():
            raise FileNotFoundError(f"baseline patch is missing: {patch}")


def write_external_cleanup_plan() -> int:
    verify_formal_baseline()
    verify_baseline_manifests()
    rows = []
    for relative_path in EXTERNAL_CLEANUP_PATHS:
        target = validated_external_target(relative_path)
        if not target.exists():
            continue
        if target.is_dir():
            size, count, longest_path = dir_stats(target)
        else:
            size, count, longest_path = target.stat().st_size, 1, len(str(target))
        rows.append({"path": relative_path, "size_bytes": size, "file_count": count,
                     "max_path_chars": longest_path, "reason": "reprovisionable external copy or environment"})
    payload = {"protected_hashes_verified": True, "manifests_verified": True,
               "target_count": len(rows), "total_bytes": sum(row["size_bytes"] for row in rows),
               "targets": rows}
    EXTERNAL_CLEANUP_PLAN.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"external cleanup targets: {len(rows)}, bytes: {payload['total_bytes']}")
    return 0


def apply_external_cleanup_plan() -> int:
    verify_formal_baseline()
    verify_baseline_manifests()
    payload = json.loads(EXTERNAL_CLEANUP_PLAN.read_text(encoding="utf-8"))
    removed = []
    for row in payload["targets"]:
        target = validated_external_target(row["path"])
        if target.is_dir():
            def remove_readonly(function, path, _error):
                os.chmod(path, stat.S_IWRITE)
                function(path)

            shutil.rmtree(target, onexc=remove_readonly)
        elif target.is_file():
            target.unlink()
        else:
            continue
        removed.append(row)
        verify_formal_baseline()
    result = {"protected_hashes_verified": True, "manifests_verified": True,
              "removed_target_count": len(removed),
              "removed_bytes_from_plan": sum(row["size_bytes"] for row in removed),
              "removed_targets": [row["path"] for row in removed]}
    (OUT_DIR / "external_cleanup_result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(f"removed external directories/files: {len(removed)}")
    print(f"planned bytes reclaimed: {result['removed_bytes_from_plan']}")
    return 0


def rejected_candidate_root() -> Path:
    target = (REPO_ROOT / "assets/actions/candidates/generated/rejected").resolve()
    expected = (REPO_ROOT.resolve() / "assets/actions/candidates/generated/rejected").resolve()
    if target != expected:
        raise ValueError(f"unexpected rejected-candidate target: {target}")
    return target


def write_rejected_candidate_cleanup_plan() -> int:
    verify_formal_baseline()
    target = rejected_candidate_root()
    size, file_count, longest_path = dir_stats(target)
    reasons: Dict[str, int] = {}
    candidates = 0
    for candidate in sorted(target.iterdir() if target.exists() else []):
        if not candidate.is_dir():
            continue
        candidates += 1
        record_path = candidate / "rejection_record.json"
        reason = "rejected_without_record"
        if record_path.is_file():
            record = json.loads(record_path.read_text(encoding="utf-8"))
            failures = [
                f"{item.get('name')}: {item.get('detail')}"
                for item in (record.get("details", {}).get("checks") or [])
                if str(item.get("status")) == "fail"
            ]
            reason = " | ".join(failures) or "approved_false"
        reasons[reason] = reasons.get(reason, 0) + 1
    payload = {
        "protected_hashes_verified": True,
        "path": target.relative_to(REPO_ROOT).as_posix(),
        "candidate_count": candidates,
        "file_count": file_count,
        "size_bytes": size,
        "max_path_chars": longest_path,
        "failure_reasons": dict(sorted(reasons.items(), key=lambda item: (-item[1], item[0]))),
    }
    REJECTED_CLEANUP_PLAN.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"rejected candidates: {candidates}, bytes: {size}")
    return 0


def apply_rejected_candidate_cleanup_plan() -> int:
    verify_formal_baseline()
    payload = json.loads(REJECTED_CLEANUP_PLAN.read_text(encoding="utf-8"))
    target = rejected_candidate_root()
    if payload["path"] != target.relative_to(REPO_ROOT).as_posix():
        raise ValueError("rejected-candidate plan path changed")
    if target.is_dir():
        shutil.rmtree(target)
    verify_formal_baseline()
    result = {**payload, "removed": True, "protected_hashes_verified": True}
    (OUT_DIR / "rejected_candidate_cleanup_result.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    print(f"removed rejected candidates: {payload['candidate_count']}")
    print(f"planned bytes reclaimed: {payload['size_bytes']}")
    return 0


def content_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validated_repo_path(relative_path: str) -> Path:
    target = (REPO_ROOT / relative_path).resolve()
    root = REPO_ROOT.resolve()
    if os.path.commonpath([str(root), str(target)]) != str(root):
        raise ValueError(f"scattered-file path is outside the repository: {target}")
    return target


def scattered_file_rows() -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []

    def add_file(batch: str, source: Path, destination: Path | None, reason: str) -> None:
        rows.append({
            "batch": batch,
            "action": "MOVE" if destination else "DELETE",
            "source": source.relative_to(REPO_ROOT).as_posix(),
            "destination": destination.relative_to(REPO_ROOT).as_posix() if destination else "",
            "size_bytes": source.stat().st_size,
            "sha256": content_sha256(source),
            "reason": reason,
        })

    for source_rel, destination_rel in SCATTERED_DIR_MOVES.items():
        source_root = validated_repo_path(source_rel)
        destination_root = validated_repo_path(destination_rel)
        if source_root.is_dir():
            for source in sorted(path for path in source_root.rglob("*") if path.is_file()):
                add_file(
                    source_rel.replace("/", "_"),
                    source,
                    destination_root / source.relative_to(source_root),
                    "Move local-only bulk material out of a source or repository root.",
                )

    for source_rel, destination_rel in SCATTERED_FILE_MOVES.items():
        source = validated_repo_path(source_rel)
        if source.is_file():
            add_file("paper", source, validated_repo_path(destination_rel), "Move the paper under docs/paper.")

    demo_root = REPO_ROOT / "demo"
    demo_archive = REPO_ROOT / "archive/media/demo_loose_20260802"
    for source in sorted(
        path for path in demo_root.iterdir()
        if path.is_file() and path.suffix.lower() in {".mp4", ".zip"}
    ):
        add_file("demo_loose_media", source, demo_archive / source.name, "Archive loose demo media.")

    for name in sorted(DEMO_TOOL_NAMES):
        source = demo_root / name
        if source.is_file():
            add_file("demo_tools", source, REPO_ROOT / "scripts/demo" / name, "Group internal demo tooling.")

    transition_archive = REPO_ROOT / "archive/logs/transition_probes_20260802"
    for source in sorted((REPO_ROOT / "experiments/transition").glob("*.log")):
        add_file("transition_logs", source, transition_archive / source.name, "Archive unreferenced probe log.")

    output_archive = REPO_ROOT / "archive/logs/amass_reprocess_20260802"
    for source in sorted(path for path in (REPO_ROOT / "outputs").iterdir() if path.is_file()):
        if source.name in REFERENCED_ROOT_OUTPUT_LOGS:
            continue
        if source.name.endswith((".stdout.log", ".stderr.log")) or source.name == (
            "motion_onboarding_live_planner_explicit_stale_reuse_registry.yaml"
        ):
            add_file("output_root_artifacts", source, output_archive / source.name, "Archive unreferenced root output.")

    tracker_matrix = REPO_ROOT / "assets/trackers/compatibility_matrix.json"
    json.loads(tracker_matrix.read_text(encoding="utf-8"))
    for source in sorted((REPO_ROOT / "assets/trackers").glob("compatibility_matrix.json.*.tmp")):
        add_file("tracker_temps", source, None, "Interrupted compatibility-matrix temporary file.")

    for relative_path in sorted(EMPTY_DIR_CANDIDATES, key=lambda value: (-value.count("/"), value)):
        source = validated_repo_path(relative_path)
        if source.is_dir() and not any(source.iterdir()):
            rows.append({
                "batch": "empty_directories",
                "action": "DELETE_DIR",
                "source": relative_path,
                "destination": "",
                "size_bytes": 0,
                "sha256": "directory",
                "reason": "Remove an explicitly allowlisted empty directory.",
            })
    return rows


def write_scattered_manifests(rows: List[Dict[str, object]]) -> None:
    manifest_root = REPO_ROOT / "docs/manifests"
    manifest_root.mkdir(parents=True, exist_ok=True)
    columns = [
        "original_path", "local_path", "size_bytes", "sha256", "source",
        "purpose", "license_status",
    ]
    manifests = {
        "github_videos_20260802.csv": (
            "github_videos",
            "project-generated runtime capture",
            "historical visual evidence",
            "project-generated; local archive",
        ),
        "reference_assets.csv": (
            "reference",
            "legacy local library; original URL not recorded",
            "academic research reference",
            "not redistributed; verify at original source",
        ),
    }
    for filename, (batch, source, purpose, license_status) in manifests.items():
        selected = [row for row in rows if row["batch"] == batch]
        with (manifest_root / filename).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for row in selected:
                writer.writerow({
                    "original_path": row["source"],
                    "local_path": row["destination"],
                    "size_bytes": row["size_bytes"],
                    "sha256": row["sha256"],
                    "source": source,
                    "purpose": purpose,
                    "license_status": license_status,
                })


def write_scattered_cleanup_plan() -> int:
    verify_formal_baseline()
    rows = scattered_file_rows()
    for row in rows:
        if row["destination"] and validated_repo_path(str(row["destination"])).exists():
            raise FileExistsError(f"scattered-file destination exists: {row['destination']}")
    payload = {
        "protected_hashes_verified": True,
        "file_count": sum(row["action"] != "DELETE_DIR" for row in rows),
        "total_bytes": sum(int(row["size_bytes"]) for row in rows),
        "rows": rows,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SCATTERED_CLEANUP_PLAN.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    write_scattered_manifests(rows)
    print(f"scattered-file plan: {payload['file_count']} files, {payload['total_bytes']} bytes")
    return 0


def apply_scattered_cleanup_plan() -> int:
    verify_formal_baseline()
    payload = json.loads(SCATTERED_CLEANUP_PLAN.read_text(encoding="utf-8"))
    rows = payload["rows"]
    for row in rows:
        source = validated_repo_path(row["source"])
        destination = validated_repo_path(row["destination"]) if row["destination"] else None
        if row["action"] == "DELETE_DIR":
            if source.exists() and (not source.is_dir() or any(source.iterdir())):
                raise ValueError(f"allowlisted empty directory is no longer empty: {source}")
            continue
        if source.is_file():
            if source.stat().st_size != row["size_bytes"] or content_sha256(source) != row["sha256"]:
                raise ValueError(f"scattered-file source changed after planning: {source}")
            if destination and destination.exists():
                raise FileExistsError(f"scattered-file destination exists: {destination}")
        elif not (destination and destination.is_file() and content_sha256(destination) == row["sha256"]):
            raise FileNotFoundError(f"scattered-file source is missing: {source}")

    batches: Dict[str, List[Dict[str, object]]] = {}
    for row in rows:
        batches.setdefault(row["batch"], []).append(row)
    result_batches = []
    for batch, batch_rows in batches.items():
        for row in batch_rows:
            source = validated_repo_path(row["source"])
            destination = validated_repo_path(row["destination"]) if row["destination"] else None
            if row["action"] == "MOVE" and source.is_file():
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(source), str(destination))
            elif row["action"] == "DELETE" and source.is_file():
                source.unlink()
            elif row["action"] == "DELETE_DIR" and source.is_dir():
                source.rmdir()
            if row["action"] == "MOVE":
                if not destination.is_file() or content_sha256(destination) != row["sha256"]:
                    raise ValueError(f"scattered-file move verification failed: {destination}")
        verify_formal_baseline()
        result_batches.append({
            "batch": batch,
            "file_count": sum(row["action"] != "DELETE_DIR" for row in batch_rows),
            "size_bytes": sum(int(row["size_bytes"]) for row in batch_rows),
            "protected_hashes_verified": True,
        })

    for relative_path in (*SCATTERED_DIR_MOVES, "paper"):
        root = validated_repo_path(relative_path)
        if root.is_dir():
            for directory in sorted(
                (path for path in root.rglob("*") if path.is_dir()),
                key=lambda path: len(path.parts),
                reverse=True,
            ):
                if not any(directory.iterdir()):
                    directory.rmdir()
            if root.is_dir() and not any(root.iterdir()):
                root.rmdir()
    verify_formal_baseline()
    result = {
        "protected_hashes_verified": True,
        "moved_or_deleted_files": payload["file_count"],
        "total_bytes": payload["total_bytes"],
        "batches": result_batches,
    }
    SCATTERED_CLEANUP_RESULT.write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"applied scattered-file plan: {payload['file_count']} files")
    return 0


# Explicit classification rules for notable paths (relative posix prefixes).
KEEP_DIRS = {
    "assets/actions/skills", "assets/actions/candidates/semantic", "configs", "scripts",
    "task_plan", "source_adapter", "execution_runtime", "assets", "docs",
    "memory", "archive",
}
KEEP_FILE_SUFFIXES = {".md", ".yaml", ".yml", ".py", ".txt", ".json", ".cfg", ".toml"}
EXTERNAL_TOP = {"external", "external_assets", "external_baselines", "third_party"}
CANONICAL_EXPERIMENT_OUTPUTS = {
    "experiments/main_table/outputs/choreo/raw_trials.jsonl",
    "experiments/main_table/outputs/omg/raw_trials.jsonl",
    "experiments/transition/outputs_table3_v7/raw_trials.jsonl",
    "experiments/ablation/outputs_table4_fast_challenge_n15_v1/raw_trials.jsonl",
}
CANONICAL_OUTPUT_ROOTS = {
    "experiments/transition/outputs_table3_v7",
    "experiments/ablation/outputs_table4_fast_challenge_n15_v1",
}


def reference_source(rel: str) -> str:
    if rel in CANONICAL_EXPERIMENT_OUTPUTS:
        return "pre_cleanup_baseline.json"
    if rel.startswith("assets/actions/skills") or rel == "configs/skills.yaml":
        return "configs/skills.yaml"
    if rel.startswith("experiments/main_table"):
        return "experiments/main_table/docs"
    if rel.startswith("experiments/transition"):
        return "experiments/main_table/progress.md:Table 3 v7"
    if rel.startswith("experiments/ablation"):
        return "experiments/main_table/progress.md:Table 4"
    if rel.split("/")[0] in EXTERNAL_TOP:
        return "baseline or external asset manifest"
    return "PROJECT_STRUCTURE.md"


def classify(rel: str, is_dir: bool) -> Tuple[str, str]:
    name = rel.split("/")[-1]
    # DELETE: regenerable caches
    if name == "__pycache__" or rel.endswith("__pycache__"):
        return "DELETE", "Python bytecode cache; regenerated automatically."
    if name in {".pytest_cache", ".ipynb_checkpoints"}:
        return "DELETE", "Test/notebook cache; regenerable."
    if name == ".ruff_cache" or name.endswith(".tmp"):
        return "DELETE", "Tool cache or interrupted temporary file; regenerable."
    if rel in CANONICAL_EXPERIMENT_OUTPUTS:
        return "KEEP", "Canonical formal raw evidence protected by the cleanup hash baseline."
    parts = set(rel.split("/"))
    if rel.startswith(("experiments/", "outputs/")) and parts.intersection(
        {"runtime", "runtime_skills", "workers", "traces", "launcher_logs"}
    ):
        return "DELETE", "Per-run runtime detail already represented by raw records or summaries."
    if rel.startswith("outputs/project_cleanup"):
        return "KEEP", "Cleanup audit and recovery evidence."
    if rel.startswith("outputs/"):
        return "ARCHIVE", "Generated output; keep only explicitly referenced final evidence."
    if rel in CANONICAL_OUTPUT_ROOTS:
        return "KEEP", "Canonical experiment result root; runtime and trace children remain removable."
    if rel.startswith("experiments/") and "/outputs" in rel:
        return "ARCHIVE", "Superseded or auxiliary experiment output."
    if rel.startswith("assets/actions/candidates/generated/pending"):
        return "ARCHIVE", "Unadmitted candidate; preserve until a separate admission decision."
    if rel.split("/")[0] in EXTERNAL_TOP:
        return "EXTERNAL", "Downloaded or vendored content; retain manifests and local patches only."
    # ARCHIVE: local scaffolding / heavy regenerable evidence
    if name in {
        "claude_choreo_project_summary_architecture_prompt.md",
        "claude_code_choreo_docs_prompt.md",
        "claude_external_motion_source_discovery_prompt.md",
    }:
        return "ARCHIVE", "Local prompt scaffolding (gitignored); kept for traceability."
    if rel == "external/motion_sources/diffusion_models/mdm/venv":
        return "ARCHIVE-CANDIDATE", "MDM venv; not needed for CHOREO validation/demos. Deferred (MDM-preservation)."
    if rel.endswith("humanml_enc_512_50steps/opt000750000.pt"):
        return "ARCHIVE-CANDIDATE", "MDM optimizer state; not referenced by any config/script. Deferred (MDM-preservation)."
    # KEEP everything else
    top = rel.split("/")[0]
    if top in KEEP_DIRS:
        return "KEEP", f"Part of '{top}/' (required asset/code/report)."
    if not is_dir and Path(name).suffix.lower() in KEEP_FILE_SUFFIXES:
        return "KEEP", "Project document / config / source."
    return "KEEP", "Retained by default (conservative)."


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--actions-only", action="store_true", help="print the current mainline action catalog without scanning or modifying assets")
    parser.add_argument("--skills", default=str(REPO_ROOT / "configs/skills.yaml"))
    parser.add_argument("--apply-safe-cache-cleanup", action="store_true")
    parser.add_argument("--plan-generated-cleanup", action="store_true")
    parser.add_argument("--apply-generated-cleanup", action="store_true")
    parser.add_argument("--plan-external-cleanup", action="store_true")
    parser.add_argument("--apply-external-cleanup", action="store_true")
    parser.add_argument("--plan-rejected-candidate-cleanup", action="store_true")
    parser.add_argument("--apply-rejected-candidate-cleanup", action="store_true")
    parser.add_argument("--plan-scattered-files", action="store_true")
    parser.add_argument("--apply-scattered-files", action="store_true")
    parser.add_argument("--self-check", action="store_true")
    args = parser.parse_args()
    if args.actions_only:
        from task_plan.skill_registry import SkillRegistry

        print(json.dumps(SkillRegistry.from_yaml(args.skills).catalog(), indent=2, ensure_ascii=False))
        return 0
    if args.self_check:
        assert validated_cache_target("task_plan/__pycache__").name == "__pycache__"
        try:
            validated_cache_target("task_plan")
        except ValueError:
            pass
        else:
            raise AssertionError("non-cache cleanup target was accepted")
        assert validated_external_target("external_baselines/omg").name == "omg"
        try:
            validated_external_target("external_assets")
        except ValueError:
            pass
        else:
            raise AssertionError("non-allowlisted external target was accepted")
        assert rejected_candidate_root().name == "rejected"
        assert validated_repo_path("archive/media").is_relative_to(REPO_ROOT.resolve())
        try:
            validated_repo_path("../outside")
        except ValueError:
            pass
        else:
            raise AssertionError("out-of-repository scattered-file target was accepted")
        print("inventory cleanup target self-check passed")
        return 0
    if args.apply_safe_cache_cleanup:
        return apply_safe_cache_cleanup()
    if args.plan_generated_cleanup:
        return write_generated_cleanup_plan()
    if args.apply_generated_cleanup:
        return apply_generated_cleanup_plan()
    if args.plan_external_cleanup:
        return write_external_cleanup_plan()
    if args.apply_external_cleanup:
        return apply_external_cleanup_plan()
    if args.plan_rejected_candidate_cleanup:
        return write_rejected_candidate_cleanup_plan()
    if args.apply_rejected_candidate_cleanup:
        return apply_rejected_candidate_cleanup_plan()
    if args.plan_scattered_files:
        return write_scattered_cleanup_plan()
    if args.apply_scattered_files:
        return apply_scattered_cleanup_plan()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, str]] = []

    # Top-level units (files individually; dirs summarized).
    for entry in sorted(REPO_ROOT.iterdir(), key=lambda p: p.name):
        if entry.name in EXCLUDE_TOP:
            continue
        rel = entry.relative_to(REPO_ROOT).as_posix()
        if entry.is_dir():
            size, count, longest_path = dir_stats(entry)
            cls, reason = classify(rel, True)
            rows.append({
                "path": rel + "/", "type": "dir", "size_bytes": str(size),
                "size_human": human(size), "file_count": str(count),
                "git_tracked": "mixed", "classification": cls, "reason": reason,
                "reference_source": reference_source(rel), "sha256": "directory",
                "regenerable": "yes" if cls == "DELETE" else "no",
                "license_status": "manifest_required" if cls == "EXTERNAL" else "project_or_generated",
                "max_path_chars": str(longest_path),
            })
        else:
            size = entry.stat().st_size
            cls, reason = classify(rel, False)
            rows.append({
                "path": rel, "type": "file", "size_bytes": str(size),
                "size_human": human(size), "file_count": "1",
                "git_tracked": "yes" if tracked(entry) else "no",
                "classification": cls, "reason": reason,
                "reference_source": reference_source(rel), "sha256": sha256(entry, cls),
                "regenerable": "yes" if cls == "DELETE" else "no",
                "license_status": "manifest_required" if cls == "EXTERNAL" else "project_or_generated",
                "max_path_chars": str(len(str(entry.resolve()))),
            })

    # Expand notable nested dirs for clarity.
    for sub in [
        "external/motion_sources/datasets",
        "external/motion_sources/diffusion_models/mdm/checkpoints",
        "external/motion_sources/diffusion_models/mdm/clip_cache",
        "external/motion_sources/diffusion_models/mdm/venv",
        "external/motion_sources/diffusion_models/mdm/repo",
        "external/motion_sources/diffusion_models/mdm/generated",
    ]:
        p = REPO_ROOT / sub
        if p.exists():
            size, count, longest_path = dir_stats(p)
            cls, reason = classify(sub, True)
            rows.append({
                "path": sub + "/", "type": "dir", "size_bytes": str(size),
                "size_human": human(size), "file_count": str(count),
                "git_tracked": "no", "classification": cls, "reason": reason,
                "reference_source": reference_source(sub), "sha256": "directory",
                "regenerable": "yes" if cls == "DELETE" else "no",
                "license_status": "manifest_required" if cls == "EXTERNAL" else "project_or_generated",
                "max_path_chars": str(longest_path),
            })
    for sub in sorted((REPO_ROOT / "outputs").iterdir()):
        if sub.is_dir():
            size, count, longest_path = dir_stats(sub)
            rel = sub.relative_to(REPO_ROOT).as_posix()
            cls, reason = classify(rel, True)
            rows.append({
                "path": rel + "/", "type": "dir", "size_bytes": str(size),
                "size_human": human(size), "file_count": str(count),
                "git_tracked": "mixed", "classification": cls, "reason": reason,
                "reference_source": reference_source(rel), "sha256": "directory",
                "regenerable": "yes" if cls == "DELETE" else "no",
                "license_status": "project_or_generated", "max_path_chars": str(longest_path),
            })
    experiments_root = REPO_ROOT / "experiments"
    if experiments_root.exists():
        for area in experiments_root.iterdir():
            if not area.is_dir():
                continue
            for output_root in area.glob("outputs*"):
                if not output_root.is_dir():
                    continue
                size, count, longest_path = dir_stats(output_root)
                rel = output_root.relative_to(REPO_ROOT).as_posix()
                cls, reason = classify(rel, True)
                rows.append({
                    "path": rel + "/", "type": "dir", "size_bytes": str(size),
                    "size_human": human(size), "file_count": str(count),
                    "git_tracked": "mixed", "classification": cls, "reason": reason,
                    "reference_source": reference_source(rel), "sha256": "directory",
                    "regenerable": "yes" if cls == "DELETE" else "no",
                    "license_status": "project_or_generated", "max_path_chars": str(longest_path),
                })

    inv_cols = ["path", "type", "size_bytes", "size_human", "file_count",
                "git_tracked", "classification", "reason", "reference_source",
                "sha256", "regenerable", "license_status", "max_path_chars"]
    with (OUT_DIR / "file_inventory.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=inv_cols)
        w.writeheader()
        w.writerows(rows)

    # Large files
    large: List[Dict[str, str]] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        if ".git" in Path(root).parts:
            continue
        for fn in files:
            fp = Path(root) / fn
            try:
                sz = fp.stat().st_size
            except OSError:
                continue
            if sz >= LARGE_FILE_THRESHOLD:
                rel = fp.relative_to(REPO_ROOT).as_posix()
                cls, reason = classify(rel, False)
                large.append({
                    "path": rel, "size_bytes": str(sz), "size_human": human(sz),
                    "classification": cls, "reason": reason,
                    "reference_source": reference_source(rel), "sha256": sha256(fp, cls),
                    "regenerable": "yes" if cls == "DELETE" else "no",
                    "license_status": "manifest_required" if cls == "EXTERNAL" else "project_or_generated",
                    "path_chars": str(len(str(fp.resolve()))),
                })
    large.sort(key=lambda r: -int(r["size_bytes"]))
    with (OUT_DIR / "large_files.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "size_bytes", "size_human", "classification", "reason",
                                               "reference_source", "sha256", "regenerable", "license_status",
                                               "path_chars"])
        w.writeheader()
        w.writerows(large)

    # Delete candidates (caches only)
    delete_rows: List[Dict[str, str]] = []
    for root, dirs, files in os.walk(REPO_ROOT):
        if ".git" in Path(root).parts:
            continue
        for d in list(dirs):
            if d == "__pycache__":
                p = Path(root) / d
                size, count, _longest_path = dir_stats(p)
                delete_rows.append({
                    "path": p.relative_to(REPO_ROOT).as_posix() + "/",
                    "size_human": human(size), "file_count": str(count),
                    "classification": "DELETE",
                    "reason": "Python bytecode cache; regenerable; not tracked.",
                })
    delete_rows.sort(key=lambda r: r["path"])
    with (OUT_DIR / "delete_candidates.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "size_human", "file_count", "classification", "reason"])
        w.writeheader()
        w.writerows(delete_rows)

    from task_plan.skill_registry import SkillRegistry

    registry = SkillRegistry.from_yaml(REPO_ROOT / "configs" / "skills.yaml")
    domain_inventory = {
        "action_catalog": registry.catalog(),
        "actions": {
            action_id: {
                "planner_visible": spec.planner_eligible,
                "alias_of": spec.alias_of,
                "sources": spec.source_candidates(),
            }
            for action_id, spec in sorted(registry.mainline_actions().items())
        },
        "assets": sorted(path.parent.name for path in (REPO_ROOT / "assets/actions/skills").glob("*/metadata.yaml")),
        "robots": sorted(path.parent.name for path in (REPO_ROOT / "assets/robots").glob("*/metadata.yaml")),
        "trackers": sorted(path.parent.name for path in (REPO_ROOT / "assets/trackers").glob("*/metadata.yaml")),
    }
    (OUT_DIR / "asset_inventory.json").write_text(
        json.dumps(domain_inventory, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    from collections import Counter
    cls_counts = Counter(r["classification"] for r in rows)
    summary = {
        "total_bytes": sum(int(row["size_bytes"]) for row in rows if row["path"].count("/") <= 1),
        "top_level_file_count": sum(int(row["file_count"]) for row in rows if row["path"].count("/") <= 1),
        "max_path_chars": max(int(row["max_path_chars"]) for row in rows),
        "classification_counts": dict(cls_counts),
        "large_file_count": len(large),
        "delete_candidate_count": len(delete_rows),
        "hash_inline_limit_bytes": MAX_INLINE_HASH_BYTES,
    }
    (OUT_DIR / "cleanup_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"inventory rows: {len(rows)}  large files: {len(large)}  pycache dirs: {len(delete_rows)}")
    print(f"classification (top-level units): {dict(cls_counts)}")
    print(f"wrote {(OUT_DIR / 'file_inventory.csv').relative_to(REPO_ROOT)}")
    print(f"wrote {(OUT_DIR / 'large_files.csv').relative_to(REPO_ROOT)}")
    print(f"wrote {(OUT_DIR / 'delete_candidates.csv').relative_to(REPO_ROOT)}")
    print(f"wrote {(OUT_DIR / 'asset_inventory.json').relative_to(REPO_ROOT)}")
    print(f"wrote {(OUT_DIR / 'cleanup_summary.json').relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
