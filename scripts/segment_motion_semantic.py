"""Semantic-level variable-length motion segmentation for LAFAN1 G1 material.

This pipeline is a heuristic upgrade over the fixed 8-second LAFAN1 windows in
``skillmotion_library/lafan1_g1_seg_*``. It detects natural cut points using
stability / contact / velocity / pose-change / heading-change signals, produces
variable-length SkillMotion segments, scores their boundary and transition
quality, assigns coarse labels, and exports them to a SEPARATE library at
``skillmotion_library_semantic/``.

It does not modify the main library, does not commit, and does not claim full
semantic understanding. Coarse labels are heuristic.

Outputs:
- ``skillmotion_library_semantic/<entry>/{metadata.yaml,qpos.npy,qvel.npy,features.npz}``
- ``outputs/semantic_segmentation/semantic_segments_index.csv``
- ``outputs/semantic_segmentation/semantic_segments_index.json``
- ``outputs/semantic_segmentation/semantic_segmentation_summary.json``
- ``outputs/semantic_segmentation/semantic_vs_fixed8_comparison.json``
- ``CHOREO_Semantic_Segmentation_Report.md``
"""

from __future__ import annotations

import argparse
import csv as csvmod
import datetime as _dt
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from middle_architecture.motion_segmentation import (
    SEGMENTATION_METHOD,
    SegmentationConfig,
    compute_frame_signals,
    label_segment,
    score_segment,
    segment_trajectory,
)
from middle_architecture.motion_segmentation.labeling import DYNAMIC_LABELS
from middle_architecture.skill_motion import (
    SkillMotionRole,
    save_skillmotion,
)
from middle_architecture.source_adapters.lafan1_csv_clip import (
    load_lafan1_g1_csv,
    make_lafan1_skillmotion_from_rows,
    non_overlapping_frame_ranges,
)

OUTPUT_ROOT = REPO_ROOT / "outputs" / "semantic_segmentation"
INDEX_CSV = OUTPUT_ROOT / "semantic_segments_index.csv"
INDEX_JSON = OUTPUT_ROOT / "semantic_segments_index.json"
SUMMARY_JSON = OUTPUT_ROOT / "semantic_segmentation_summary.json"
COMPARISON_JSON = OUTPUT_ROOT / "semantic_vs_fixed8_comparison.json"
REPORT_PATH = REPO_ROOT / "CHOREO_Semantic_Segmentation_Report.md"

LAFAN1_LICENSE_NOTE = (
    "lvhaidong/LAFAN1_Retargeting_Dataset README states the original LAFAN1 "
    "source data is CC BY-NC-ND 4.0; review before committing, publishing, or "
    "redistributing converted SkillMotion derivatives."
)

CSV_COLUMNS = [
    "name",
    "source_clip",
    "source_frame_start",
    "source_frame_end",
    "num_frames",
    "duration_sec",
    "semantic_hint",
    "semantic_confidence",
    "source_label_hint",
    "boundary_quality",
    "start_stability_score",
    "end_stability_score",
    "transition_suitability_score",
    "tracker_risk_score",
    "planner_candidate",
    "material_only",
    "avg_planar_speed_mps",
    "max_planar_speed_mps",
    "heading_change_deg",
    "duplicate_of",
]

# enum-safe role mapping for SkillMotion.role.skill_type
LABEL_TO_SKILL_TYPE = {
    "walk": "locomotion",
    "run": "locomotion",
    "stand": "stabilization",
    "dance": "full_body",
    "jump": "full_body",
    "fight": "full_body",
    "kick": "full_body",
    "fall": "full_body",
    "get_up": "recovery",
    "unknown": "locomotion",
}


def _safe_stem(stem: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", stem).strip("_").lower()


def git_branch() -> str:
    try:
        out = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip() or "unknown"
    except Exception:
        return "unknown"


def q_hash(qpos: np.ndarray, qvel: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(np.asarray(qpos, dtype=np.float32)).tobytes())
    digest.update(np.ascontiguousarray(np.asarray(qvel, dtype=np.float32)).tobytes())
    return digest.hexdigest()


def _segmentation_block(seg, source_clip: str) -> Dict[str, Any]:
    return {
        "method": SEGMENTATION_METHOD,
        "source_clip": source_clip,
        "source_frame_start": int(seg.frame_start),
        "source_frame_end": int(seg.frame_end),
        "duration_sec": float(seg.duration_sec),
        "boundary_quality": float(seg.boundary_quality),
        "start_stability_score": float(seg.start_stability_score),
        "end_stability_score": float(seg.end_stability_score),
        "transition_suitability_score": float(seg.transition_suitability_score),
        "tracker_risk_score": float(seg.tracker_risk_score),
        "semantic_hint": str(seg.semantic_hint),
        "semantic_confidence": float(seg.semantic_confidence),
        "planner_candidate": bool(seg.planner_candidate),
        "material_only": bool(seg.material_only),
        "source_label_hint": str(seg.source_label_hint),
        "heuristic_note": (
            "Heuristic stability/contact/velocity/pose-change/heading-change "
            "segmentation. Not a language-level semantic parse. LAFAN1 CSV has "
            "no foot-contact ground truth; contact confidence is low."
        ),
    }


def _inject_segmentation_metadata(entry_dir: Path, block: Dict[str, Any]) -> None:
    """Add a top-level ``segmentation:`` key to the saved metadata.yaml.

    load_skillmotion tolerates extra top-level keys, so this keeps schema/round
    trip validation intact while exposing the required segmentation fields.
    """
    path = entry_dir / "metadata.yaml"
    metadata = yaml.safe_load(path.read_text(encoding="utf-8"))
    metadata["segmentation"] = block
    path.write_text(yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8")


def build_semantic_library(
    csv_files: List[Path],
    output_root: Path,
    config: SegmentationConfig,
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen_hashes: Dict[str, str] = {}
    global_index = 0
    for csv_path in csv_files:
        raw = load_lafan1_g1_csv(csv_path)
        stem = _safe_stem(csv_path.stem)
        source_clip = str(csv_path)
        # Full-clip normalization for boundary detection + scoring context.
        full = make_lafan1_skillmotion_from_rows(
            name=f"_full_{stem}", raw_rows=raw, original_asset=source_clip
        )
        segments = segment_trajectory(
            full.qpos, full.qvel, 30.0, csv_path.stem, config=config
        )
        for seg in segments:
            name = (
                f"lafan1_g1_sem_{global_index:04d}_{stem}_"
                f"{seg.frame_start:06d}_{seg.frame_end:06d}"
            )
            global_index += 1
            skill_type = LABEL_TO_SKILL_TYPE.get(seg.semantic_hint, "locomotion")
            recovery_tag = "dynamic" if seg.semantic_hint in DYNAMIC_LABELS else "normal"
            role = SkillMotionRole(skill_type=skill_type, recovery_tag=recovery_tag)
            motion = make_lafan1_skillmotion_from_rows(
                name=name,
                raw_rows=raw[seg.frame_start : seg.frame_end],
                original_asset=source_clip,
                source_frame_start=seg.frame_start,
                source_frame_end=seg.frame_end,
                description=(
                    f"Semantic variable-length LAFAN1 G1 segment "
                    f"(hint={seg.semantic_hint}) from {csv_path.name} "
                    f"frames [{seg.frame_start}, {seg.frame_end})."
                ),
                role=role,
                segment_source=f"semantic_{SEGMENTATION_METHOD}",
            )
            block = _segmentation_block(seg, source_clip)
            motion.semantic_metadata["segmentation"] = block
            save_skillmotion(motion, str(output_root))
            _inject_segmentation_metadata(output_root / name, block)

            digest = q_hash(motion.qpos, motion.qvel)
            duplicate_of = seen_hashes.get(digest, "")
            if not duplicate_of:
                seen_hashes[digest] = name

            rows.append(
                {
                    "name": name,
                    "source_clip": source_clip,
                    "source_frame_start": int(seg.frame_start),
                    "source_frame_end": int(seg.frame_end),
                    "num_frames": int(seg.num_frames),
                    "duration_sec": float(seg.duration_sec),
                    "semantic_hint": str(seg.semantic_hint),
                    "semantic_confidence": float(seg.semantic_confidence),
                    "source_label_hint": str(seg.source_label_hint),
                    "boundary_quality": float(seg.boundary_quality),
                    "start_stability_score": float(seg.start_stability_score),
                    "end_stability_score": float(seg.end_stability_score),
                    "transition_suitability_score": float(
                        seg.transition_suitability_score
                    ),
                    "tracker_risk_score": float(seg.tracker_risk_score),
                    "planner_candidate": bool(seg.planner_candidate),
                    "material_only": bool(seg.material_only),
                    "avg_planar_speed_mps": float(seg.stats["avg_planar_speed_mps"]),
                    "max_planar_speed_mps": float(seg.stats["max_planar_speed_mps"]),
                    "heading_change_deg": float(seg.stats["heading_change_deg"]),
                    "duplicate_of": duplicate_of,
                }
            )
        print(f"{csv_path.name}: {len(segments)} semantic segments")
    return rows


def compute_fixed8_metrics(
    csv_files: List[Path], window_frames: int = 240
) -> Dict[str, Any]:
    """Score the fixed 8-second non-overlapping windows with the same module."""
    rows: List[Dict[str, Any]] = []
    seen_hashes: Dict[str, str] = {}
    duplicates = 0
    for csv_path in csv_files:
        raw = load_lafan1_g1_csv(csv_path)
        full = make_lafan1_skillmotion_from_rows(
            name=f"_full8_{_safe_stem(csv_path.stem)}",
            raw_rows=raw,
            original_asset=str(csv_path),
        )
        signals = compute_frame_signals(full.qpos, full.qvel, 30.0)
        ranges = non_overlapping_frame_ranges(int(raw.shape[0]), window_frames)
        for start, end in ranges:
            seg_label = label_segment(signals, start, end, csv_path.stem)
            dynamic = seg_label.label in DYNAMIC_LABELS
            scores = score_segment(
                signals, start, end, dynamic_label=dynamic, contact_available=False
            )
            seg_motion = make_lafan1_skillmotion_from_rows(
                name="_w", raw_rows=raw[start:end], original_asset=str(csv_path),
                source_frame_start=start, source_frame_end=end,
            )
            digest = q_hash(seg_motion.qpos, seg_motion.qvel)
            if digest in seen_hashes:
                duplicates += 1
            else:
                seen_hashes[digest] = f"{csv_path.stem}_{start}_{end}"
            rows.append(
                {
                    "duration_sec": round(window_frames / 30.0, 4),
                    "semantic_hint": seg_label.label,
                    "semantic_confidence": seg_label.confidence,
                    "boundary_quality": scores.boundary_quality,
                    "start_stability_score": scores.start_stability_score,
                    "end_stability_score": scores.end_stability_score,
                    "transition_suitability_score": scores.transition_suitability_score,
                    "tracker_risk_score": scores.tracker_risk_score,
                    "planner_candidate": False,  # fixed 8s windows are material-only by policy
                }
            )
    return aggregate_metrics(rows, duplicate_count=duplicates)


def aggregate_metrics(
    rows: List[Dict[str, Any]], duplicate_count: int = 0
) -> Dict[str, Any]:
    if not rows:
        return {"count": 0}
    durations = [float(r["duration_sec"]) for r in rows]
    labels = Counter(str(r["semantic_hint"]) for r in rows)
    planner = sum(1 for r in rows if r.get("planner_candidate"))

    def mean(field: str) -> float:
        return round(float(np.mean([float(r[field]) for r in rows])), 4)

    return {
        "count": len(rows),
        "duration_sec": {
            "min": round(min(durations), 4),
            "mean": round(float(np.mean(durations)), 4),
            "max": round(max(durations), 4),
            "total": round(float(np.sum(durations)), 4),
        },
        "label_distribution": dict(sorted(labels.items())),
        "mean_start_stability": mean("start_stability_score"),
        "mean_end_stability": mean("end_stability_score"),
        "mean_boundary_quality": mean("boundary_quality"),
        "mean_transition_suitability": mean("transition_suitability_score"),
        "mean_tracker_risk": mean("tracker_risk_score"),
        "duplicate_count": int(duplicate_count),
        "planner_candidate_count": int(planner),
    }


def semantic_aggregate(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    duplicates = sum(1 for r in rows if r["duplicate_of"])
    return aggregate_metrics(rows, duplicate_count=duplicates)


def validate_semantic_library(output_root: Path) -> Dict[str, Any]:
    """Schema + feature validation over the semantic library (in-process)."""
    from middle_architecture.skill_motion import load_skillmotion

    required = {
        "qvel", "root_linear_velocity_world", "root_linear_velocity_heading",
        "root_angular_velocity", "heading", "left_foot_contact",
        "right_foot_contact", "foot_contact_confidence", "entry_window",
        "exit_window",
    }
    names = sorted(
        p.name for p in output_root.iterdir()
        if p.is_dir() and (p / "metadata.yaml").exists()
    )
    passed = 0
    failures: List[str] = []
    for name in names:
        try:
            motion = load_skillmotion(str(output_root), name)
            missing = required - set(motion.features.keys())
            assert not missing, f"missing features {missing}"
            n = motion.num_frames
            assert motion.qpos.shape == (n, 30), motion.qpos.shape
            assert motion.qvel.shape == (n, 29), motion.qvel.shape
            assert np.all(np.isfinite(motion.qpos))
            assert np.all(np.isfinite(motion.qvel))
            for key in ["left_foot_contact", "right_foot_contact"]:
                v = motion.features[key]
                assert v.shape == (n,)
                assert np.all((v == 0.0) | (v == 1.0))
            passed += 1
        except Exception as exc:  # noqa: BLE001
            failures.append(f"{name}: {exc}")
    return {
        "entries": len(names),
        "passed": passed,
        "failed": len(failures),
        "pass_rate": round(passed / len(names), 4) if names else 0.0,
        "failures": failures[:20],
    }


def _is_better(semantic: Dict[str, Any], fixed: Dict[str, Any]) -> Tuple[bool, Dict[str, Any]]:
    checks = {
        "mean_boundary_quality_higher": semantic["mean_boundary_quality"]
        >= fixed["mean_boundary_quality"],
        "mean_transition_suitability_higher": semantic["mean_transition_suitability"]
        >= fixed["mean_transition_suitability"],
        "mean_start_stability_not_worse": semantic["mean_start_stability"]
        >= fixed["mean_start_stability"] - 0.02,
        "mean_end_stability_not_worse": semantic["mean_end_stability"]
        >= fixed["mean_end_stability"] - 0.02,
        "mean_tracker_risk_not_worse": semantic["mean_tracker_risk"]
        <= fixed["mean_tracker_risk"] + 0.02,
    }
    # "better on boundary/transition quality" is the headline requirement.
    better = (
        checks["mean_boundary_quality_higher"]
        and checks["mean_transition_suitability_higher"]
    )
    return better, checks


def write_csv(rows: List[Dict[str, Any]]) -> None:
    with INDEX_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csvmod.DictWriter(f, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        for row in rows:
            out = {}
            for key in CSV_COLUMNS:
                value = row.get(key, "")
                if isinstance(value, bool):
                    value = "true" if value else "false"
                out[key] = value
            writer.writerow(out)


def write_report(
    branch: str,
    config: SegmentationConfig,
    semantic_agg: Dict[str, Any],
    fixed_agg: Dict[str, Any],
    validation: Dict[str, Any],
    better: bool,
    checks: Dict[str, Any],
    num_source_clips: int,
) -> None:
    lines: List[str] = []
    a = lines.append
    a("# CHOREO Semantic Segmentation Report")
    a("")
    a(f"Last updated: {_dt.date.today().isoformat()}")
    a(f"Branch: `{branch}`")
    a("")
    a("## Executive Summary")
    a("")
    a(
        "This pass adds a heuristic semantic-level motion segmentation pipeline "
        "and a separate `skillmotion_library_semantic/` library of "
        "variable-length LAFAN1 G1 segments. Cut points are placed at "
        "low-activity / stable moments detected from stability, contact, "
        "velocity, pose-change, and heading-change signals, instead of the "
        "fixed 8-second windows used by `lafan1_g1_seg_*`."
    )
    a("")
    a(
        "This is explicitly heuristic segmentation. It does NOT claim full "
        "semantic or language understanding. Coarse labels are derived from "
        "kinematic statistics plus source-filename hints. LAFAN1 CSV clips "
        "carry no foot-contact ground truth, so contact confidence is low and "
        "velocity / pose / heading signals dominate."
    )
    a("")
    a(f"- Segmentation method: `{SEGMENTATION_METHOD}`")
    a(f"- Source LAFAN1 G1 clips processed: {num_source_clips}")
    a(
        f"- Segment length window: min {config.min_segment_sec}s, "
        f"max {config.max_segment_sec}s @ 30 FPS"
    )
    a("")
    a("## Counts And Comparison: Semantic vs Fixed 8-second")
    a("")
    a("| metric | semantic (variable) | fixed 8s windows |")
    a("| --- | --- | --- |")
    a(f"| segment count | {semantic_agg['count']} | {fixed_agg['count']} |")
    a(
        f"| duration mean (s) | {semantic_agg['duration_sec']['mean']} | "
        f"{fixed_agg['duration_sec']['mean']} |"
    )
    a(
        f"| duration min/max (s) | {semantic_agg['duration_sec']['min']} / "
        f"{semantic_agg['duration_sec']['max']} | "
        f"{fixed_agg['duration_sec']['min']} / {fixed_agg['duration_sec']['max']} |"
    )
    a(
        f"| total material (s) | {semantic_agg['duration_sec']['total']} | "
        f"{fixed_agg['duration_sec']['total']} |"
    )
    a(
        f"| mean start stability | {semantic_agg['mean_start_stability']} | "
        f"{fixed_agg['mean_start_stability']} |"
    )
    a(
        f"| mean end stability | {semantic_agg['mean_end_stability']} | "
        f"{fixed_agg['mean_end_stability']} |"
    )
    a(
        f"| mean boundary quality | {semantic_agg['mean_boundary_quality']} | "
        f"{fixed_agg['mean_boundary_quality']} |"
    )
    a(
        f"| mean transition suitability | "
        f"{semantic_agg['mean_transition_suitability']} | "
        f"{fixed_agg['mean_transition_suitability']} |"
    )
    a(
        f"| mean tracker risk | {semantic_agg['mean_tracker_risk']} | "
        f"{fixed_agg['mean_tracker_risk']} |"
    )
    a(
        f"| duplicate count | {semantic_agg['duplicate_count']} | "
        f"{fixed_agg['duplicate_count']} |"
    )
    a(
        f"| planner candidate count | {semantic_agg['planner_candidate_count']} | "
        f"{fixed_agg['planner_candidate_count']} |"
    )
    a("")
    a("## Label Distribution")
    a("")
    a("Semantic library:")
    for label, count in semantic_agg["label_distribution"].items():
        a(f"- `{label}`: {count}")
    a("")
    a("Fixed 8-second windows (same scorer):")
    for label, count in fixed_agg["label_distribution"].items():
        a(f"- `{label}`: {count}")
    a("")
    a("## Semantic Library Validation")
    a("")
    a(f"- Entries: {validation['entries']}")
    a(f"- Passed schema+feature checks: {validation['passed']}")
    a(f"- Failed: {validation['failed']}")
    a(f"- Pass rate: {validation['pass_rate']}")
    if validation["failures"]:
        a("- Sample failures:")
        for item in validation["failures"]:
            a(f"  - {item}")
    a("")
    a("## Quality Verdict")
    a("")
    a(f"- Semantic better on boundary + transition quality: **{better}**")
    for key, value in checks.items():
        a(f"  - {key}: {value}")
    a("")
    a("## Archival Decision")
    a("")
    if better and validation["pass_rate"] >= 0.999:
        a(
            "Semantic segmentation passed validation and is better on "
            "boundary/transition quality. The fixed 8-second segments "
            "`skillmotion_library/lafan1_g1_seg_*` are eligible to be archived "
            "to `archive/fixed_8s_lafan1_segments_before_semantic/`."
        )
    else:
        a(
            "Archival is NOT authorized: semantic segmentation did not both pass "
            "validation and beat the fixed 8-second windows on boundary + "
            "transition quality. The fixed segments remain in place."
        )
    a("")
    a("## Constraints And Honesty Notes")
    a("")
    a("- Heuristic segmentation only; no language-level semantic parse is claimed.")
    a("- `tracker_risk_score` is a reference-statistics heuristic, not a MuJoCo result.")
    a("- LAFAN1 CSV has no `local_body_pos`; foot-contact confidence is low/zero.")
    a("- Full LAFAN1 clips, core/RL/MDM/planner skills, raw CSV, and reports are NOT archived.")
    a("- Old fixed segments are moved (archived), never deleted permanently.")
    a(f"- {LAFAN1_LICENSE_NOTE}")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset-root",
        default="external/motion_sources/datasets/lafan1_retargeting_lvhaidong",
    )
    parser.add_argument("--glob", default="g1/*.csv")
    parser.add_argument("--output", default="skillmotion_library_semantic")
    parser.add_argument("--min-segment-sec", type=float, default=1.0)
    parser.add_argument("--max-segment-sec", type=float, default=6.0)
    parser.add_argument("--rest-quantile", type=float, default=0.40)
    parser.add_argument("--max-clips", type=int, default=None)
    args = parser.parse_args()

    dataset_root = Path(args.dataset_root)
    csv_files = sorted(dataset_root.glob(args.glob))
    if args.max_clips is not None:
        csv_files = csv_files[: args.max_clips]
    if not csv_files:
        raise SystemExit(f"no CSV files matched {dataset_root / args.glob}")

    output_root = REPO_ROOT / args.output
    output_root.mkdir(parents=True, exist_ok=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    config = SegmentationConfig(
        min_segment_sec=args.min_segment_sec,
        max_segment_sec=args.max_segment_sec,
        rest_quantile=args.rest_quantile,
    )
    branch = git_branch()

    print(f"segmenting {len(csv_files)} LAFAN1 G1 clips -> {args.output}")
    rows = build_semantic_library(csv_files, output_root, config)
    semantic_agg = semantic_aggregate(rows)

    print("scoring fixed 8-second windows for comparison")
    fixed_agg = compute_fixed8_metrics(csv_files)

    print("validating semantic library")
    validation = validate_semantic_library(output_root)
    better, checks = _is_better(semantic_agg, fixed_agg)

    write_csv(rows)
    INDEX_JSON.write_text(
        json.dumps(
            {
                "generated_at": _dt.date.today().isoformat(),
                "branch": branch,
                "method": SEGMENTATION_METHOD,
                "segments": rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    summary = {
        "generated_at": _dt.date.today().isoformat(),
        "branch": branch,
        "method": SEGMENTATION_METHOD,
        "config": {
            "min_segment_sec": config.min_segment_sec,
            "max_segment_sec": config.max_segment_sec,
            "rest_quantile": config.rest_quantile,
        },
        "source_clips": len(csv_files),
        "semantic_library": args.output,
        "semantic_metrics": semantic_agg,
        "validation": validation,
        "license_note": LAFAN1_LICENSE_NOTE,
    }
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    comparison = {
        "generated_at": _dt.date.today().isoformat(),
        "branch": branch,
        "method": SEGMENTATION_METHOD,
        "semantic": semantic_agg,
        "fixed_8s": fixed_agg,
        "semantic_better_on_boundary_and_transition": better,
        "checks": checks,
        "semantic_validation_pass_rate": validation["pass_rate"],
        "archival_authorized": bool(better and validation["pass_rate"] >= 0.999),
        "notes": (
            "Both sets scored with the same module. Fixed 8s windows are treated "
            "as material-only by policy. Heuristic comparison; not a tracking test."
        ),
    }
    COMPARISON_JSON.write_text(json.dumps(comparison, indent=2) + "\n", encoding="utf-8")
    write_report(
        branch, config, semantic_agg, fixed_agg, validation, better, checks,
        len(csv_files),
    )

    print(f"semantic segments: {semantic_agg['count']}")
    print(f"fixed 8s windows: {fixed_agg['count']}")
    print(f"semantic better on boundary+transition: {better}")
    print(f"semantic validation pass rate: {validation['pass_rate']}")
    print(f"archival authorized: {comparison['archival_authorized']}")
    print(f"wrote {INDEX_CSV.relative_to(REPO_ROOT)}")
    print(f"wrote {INDEX_JSON.relative_to(REPO_ROOT)}")
    print(f"wrote {SUMMARY_JSON.relative_to(REPO_ROOT)}")
    print(f"wrote {COMPARISON_JSON.relative_to(REPO_ROOT)}")
    print(f"wrote {REPORT_PATH.relative_to(REPO_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
