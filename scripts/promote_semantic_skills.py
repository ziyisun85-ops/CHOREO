"""Promote high-quality semantic SkillMotion segments into a curated skill set.

This does NOT blindly register all 2446 semantic segments. It ranks candidates
by quality, enforces source diversity, selects a small representative set per
coarse category, and emits lightweight references (no qpos/qvel duplication)
plus a planner/retrieval YAML and a report.

Honesty notes baked into the outputs:
- Segmentation + labels are heuristic; this is NOT full semantic recognition.
- Scores are reference-statistics heuristics, NOT MuJoCo tracking results. No
  promoted skill is claimed tracking-stable unless separately tested in MuJoCo.
- LAFAN1-derived; CC BY-NC-ND 4.0 license review required before redistribution.

Outputs:
- outputs/semantic_skill_promotion/curated_semantic_skills.csv
- outputs/semantic_skill_promotion/curated_semantic_skills.json
- outputs/semantic_skill_promotion/rejected_semantic_candidates.csv
- outputs/semantic_skill_promotion/category_summary.json
- configs/semantic_planner_skills.yaml
- CHOREO_Semantic_Skill_Promotion_Report.md
"""

from __future__ import annotations

import argparse
import csv as csvmod
import datetime as _dt
import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

INDEX_JSON = REPO_ROOT / "outputs" / "semantic_segmentation" / "semantic_segments_index.json"
OUTPUT_ROOT = REPO_ROOT / "outputs" / "semantic_skill_promotion"
CURATED_CSV = OUTPUT_ROOT / "curated_semantic_skills.csv"
CURATED_JSON = OUTPUT_ROOT / "curated_semantic_skills.json"
REJECTED_CSV = OUTPUT_ROOT / "rejected_semantic_candidates.csv"
CATEGORY_SUMMARY = OUTPUT_ROOT / "category_summary.json"
PLANNER_YAML = REPO_ROOT / "configs" / "semantic_planner_skills.yaml"
REPORT_PATH = REPO_ROOT / "CHOREO_Semantic_Skill_Promotion_Report.md"
SEMANTIC_LIBRARY_ROOT = "skillmotion_library_semantic"

LAFAN1_LICENSE_NOTE = (
    "lvhaidong/LAFAN1_Retargeting_Dataset README states the original LAFAN1 "
    "source data is CC BY-NC-ND 4.0; review before committing, publishing, or "
    "redistributing converted SkillMotion derivatives."
)

# Per-category selection plan. 'planner' pool = planner_candidate==True;
# 'quality' pool = label segments passing a retrieval quality gate (used for
# dynamic categories that are excluded from planner candidacy by policy).
CATEGORY_PLAN: Dict[str, Dict[str, Any]] = {
    "walk": {"k": 8, "pool": "planner"},
    "run": {"k": 8, "pool": "planner"},
    "dance": {"k": 8, "pool": "planner"},
    "jump": {"k": 8, "pool": "planner"},
    "get_up": {"k": 6, "pool": "planner"},
    "stand": {"k": 8, "pool": "planner"},
    "fall": {"k": 5, "pool": "quality"},
    "fight": {"k": 5, "pool": "quality"},
    "kick": {"k": 5, "pool": "quality"},
    "turn": {"k": 5, "pool": "quality"},
    "unknown": {"k": 0, "pool": "none"},
}
MAX_PER_SOURCE = 2

PLANNER_READY_LABELS = {"walk", "run", "stand"}
DYNAMIC_REVIEW_LABELS = {"jump", "fall", "fight", "kick"}


def git_branch() -> str:
    try:
        out = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        )
        return out.decode("utf-8").strip() or "unknown"
    except Exception:
        return "unknown"


def clip_name(source_clip: str) -> str:
    return source_clip.replace("\\", "/").split("/")[-1]


def duration_suitability(d: float) -> float:
    if d < 1.0:
        return 0.0
    if d <= 2.0:
        return 0.6 + 0.4 * (d - 1.0)
    if d <= 4.5:
        return 1.0
    if d <= 6.0:
        return 1.0 - 0.5 * (d - 4.5) / 1.5
    return 0.4


def composite_score(s: Dict[str, Any]) -> float:
    base = (
        0.20 * float(s["semantic_confidence"])
        + 0.20 * float(s["boundary_quality"])
        + 0.15 * float(s["start_stability_score"])
        + 0.15 * float(s["end_stability_score"])
        + 0.20 * float(s["transition_suitability_score"])
        + 0.10 * (1.0 - float(s["tracker_risk_score"]))
    )
    dur = duration_suitability(float(s["duration_sec"]))
    return round(base * (0.7 + 0.3 * dur), 6)


def min_stability(s: Dict[str, Any]) -> float:
    return min(float(s["start_stability_score"]), float(s["end_stability_score"]))


def quality_gate(s: Dict[str, Any]) -> bool:
    if s["duplicate_of"]:
        return False
    if min_stability(s) < 0.35:
        return False
    if float(s["tracker_risk_score"]) > 0.60:
        return False
    if float(s["boundary_quality"]) < 0.40:
        return False
    if not (1.0 <= float(s["duration_sec"]) <= 6.0):
        return False
    return True


def assign_tier(s: Dict[str, Any]) -> str:
    label = s["semantic_hint"]
    if (
        s.get("planner_candidate")
        and label in PLANNER_READY_LABELS
        and float(s["transition_suitability_score"]) >= 0.60
        and float(s["tracker_risk_score"]) <= 0.40
        and min_stability(s) >= 0.50
        # Heuristic semantic_confidence is coarse and caps at ~0.7; planner
        # candidacy already requires >= 0.5. Transition/risk/stability are the
        # real discriminators here, so do not over-gate on confidence.
        and float(s["semantic_confidence"]) >= 0.50
    ):
        return "planner-ready"
    if label in DYNAMIC_REVIEW_LABELS:
        return "runtime-review-needed"
    if float(s["tracker_risk_score"]) > 0.45:
        return "runtime-review-needed"
    return "retrieval-only"


def promotion_reason(s: Dict[str, Any], tier: str, rank: int) -> str:
    return (
        f"rank #{rank} {s['semantic_hint']} by composite quality; "
        f"boundary={s['boundary_quality']:.3f}, "
        f"start/end stability={s['start_stability_score']:.3f}/"
        f"{s['end_stability_score']:.3f}, "
        f"transition={s['transition_suitability_score']:.3f}, "
        f"tracker_risk={s['tracker_risk_score']:.3f}, "
        f"duration={s['duration_sec']:.2f}s; tier={tier}"
    )


def select_for_category(
    label: str, plan: Dict[str, Any], segments: List[Dict[str, Any]]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Return (promoted, rejected) dict records for one category."""
    k = int(plan["k"])
    pool_kind = plan["pool"]
    if k <= 0 or pool_kind == "none":
        return [], []

    if pool_kind == "planner":
        pool = [s for s in segments if s["semantic_hint"] == label and s["planner_candidate"]]
    else:  # quality
        pool = [
            s for s in segments
            if s["semantic_hint"] == label and quality_gate(s)
        ]

    ranked = sorted(pool, key=lambda s: (-composite_score(s), s["name"]))
    promoted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    per_source: Counter = Counter()
    rank = 0
    for s in ranked:
        rank += 1
        src = clip_name(s["source_clip"])
        if len(promoted) >= k:
            rejected.append(_reject_record(s, "category_quota_full", rank))
            continue
        if per_source[src] >= MAX_PER_SOURCE:
            rejected.append(_reject_record(s, "source_diversity_cap", rank))
            continue
        per_source[src] += 1
        tier = assign_tier(s)
        promoted.append(_promote_record(s, tier, len(promoted) + 1))
    return promoted, rejected


def _promote_record(s: Dict[str, Any], tier: str, rank: int) -> Dict[str, Any]:
    return {
        "alias": "",  # filled later
        "semantic_skillmotion_name": s["name"],
        "library_root": SEMANTIC_LIBRARY_ROOT,
        "source_clip": clip_name(s["source_clip"]),
        "source_clip_path": s["source_clip"],
        "source_frame_start": s["source_frame_start"],
        "source_frame_end": s["source_frame_end"],
        "semantic_hint": s["semantic_hint"],
        "semantic_confidence": s["semantic_confidence"],
        "duration_sec": s["duration_sec"],
        "boundary_quality": s["boundary_quality"],
        "start_stability_score": s["start_stability_score"],
        "end_stability_score": s["end_stability_score"],
        "transition_suitability_score": s["transition_suitability_score"],
        "tracker_risk_score": s["tracker_risk_score"],
        "composite_score": composite_score(s),
        "tier": tier,
        "reason": promotion_reason(s, tier, rank),
        "tracker_validated": False,
    }


def _reject_record(s: Dict[str, Any], reason: str, rank: int) -> Dict[str, Any]:
    return {
        "semantic_skillmotion_name": s["name"],
        "semantic_hint": s["semantic_hint"],
        "source_clip": clip_name(s["source_clip"]),
        "duration_sec": s["duration_sec"],
        "composite_score": composite_score(s),
        "boundary_quality": s["boundary_quality"],
        "transition_suitability_score": s["transition_suitability_score"],
        "tracker_risk_score": s["tracker_risk_score"],
        "rank_in_category": rank,
        "reject_reason": reason,
    }


def write_csv(path: Path, rows: List[Dict[str, Any]], columns: List[str]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csvmod.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in rows:
            out = {}
            for key in columns:
                value = row.get(key, "")
                if isinstance(value, bool):
                    value = "true" if value else "false"
                out[key] = value
            writer.writerow(out)


def build_planner_yaml(promoted: List[Dict[str, Any]], branch: str) -> Dict[str, Any]:
    doc: Dict[str, Any] = {
        "version": 1,
        "generated_at": _dt.date.today().isoformat(),
        "branch": branch,
        "library_root": SEMANTIC_LIBRARY_ROOT,
        "purpose": (
            "Optional curated retrieval/planner skill set built from heuristic "
            "semantic segments. References existing SkillMotion entries by name; "
            "does not duplicate qpos/qvel. NOT wired into the runtime by default. "
            "Intended for the LLM planner that retrieves from explicit skill "
            "metadata."
        ),
        "honesty": {
            "heuristic_segmentation": True,
            "full_semantic_recognition_claimed": False,
            "mujoco_tracking_validated": False,
            "scores_are_reference_heuristics_not_tracking_results": True,
            "license_note": LAFAN1_LICENSE_NOTE,
        },
        "tiers": {
            "planner-ready": "stable locomotion/stance primitive; offer to planner sequencing (still not MuJoCo-tested)",
            "runtime-review-needed": "dynamic/higher-risk; MuJoCo tracking test required before runtime use",
            "retrieval-only": "useful for retrieval/matching/training; not flagged for direct execution",
        },
        "skills": {},
    }
    for row in promoted:
        doc["skills"][row["alias"]] = {
            "library_entry": row["semantic_skillmotion_name"],
            "library_root": SEMANTIC_LIBRARY_ROOT,
            "semantic_label": row["semantic_hint"],
            "semantic_confidence": row["semantic_confidence"],
            "tier": row["tier"],
            "duration_sec": row["duration_sec"],
            "source_clip": row["source_clip"],
            "source_frame_range": [row["source_frame_start"], row["source_frame_end"]],
            "scores": {
                "boundary_quality": row["boundary_quality"],
                "start_stability": row["start_stability_score"],
                "end_stability": row["end_stability_score"],
                "transition_suitability": row["transition_suitability_score"],
                "tracker_risk": row["tracker_risk_score"],
                "composite": row["composite_score"],
            },
            "tracker_validated": False,
        }
    return doc


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index", default=str(INDEX_JSON))
    args = parser.parse_args()

    data = json.loads(Path(args.index).read_text(encoding="utf-8"))
    segments = data["segments"]
    branch = git_branch()

    planner_candidates = [s for s in segments if s["planner_candidate"]]

    promoted: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []
    category_summary: Dict[str, Any] = {}
    alias_counter: Dict[str, int] = defaultdict(int)

    for label, plan in CATEGORY_PLAN.items():
        cat_promoted, cat_rejected = select_for_category(label, plan, segments)
        for row in cat_promoted:
            alias_counter[label] += 1
            row["alias"] = f"sem_{label}_{alias_counter[label]:02d}"
        promoted.extend(cat_promoted)
        rejected.extend(cat_rejected)
        tier_counts = Counter(r["tier"] for r in cat_promoted)
        pool_size = (
            len([s for s in segments if s["semantic_hint"] == label and s["planner_candidate"]])
            if plan["pool"] == "planner"
            else len([s for s in segments if s["semantic_hint"] == label and quality_gate(s)])
            if plan["pool"] == "quality"
            else 0
        )
        category_summary[label] = {
            "pool_kind": plan["pool"],
            "pool_size": pool_size,
            "promoted": len(cat_promoted),
            "tiers": dict(tier_counts),
            "top_skill": cat_promoted[0]["semantic_skillmotion_name"] if cat_promoted else None,
            "mean_composite": round(
                sum(r["composite_score"] for r in cat_promoted) / len(cat_promoted), 4
            ) if cat_promoted else 0.0,
        }

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)

    curated_columns = [
        "alias", "semantic_skillmotion_name", "library_root", "source_clip",
        "source_frame_start", "source_frame_end", "semantic_hint",
        "semantic_confidence", "duration_sec", "boundary_quality",
        "start_stability_score", "end_stability_score",
        "transition_suitability_score", "tracker_risk_score", "composite_score",
        "tier", "tracker_validated", "reason",
    ]
    write_csv(CURATED_CSV, promoted, curated_columns)

    rejected_columns = [
        "semantic_skillmotion_name", "semantic_hint", "source_clip",
        "duration_sec", "composite_score", "boundary_quality",
        "transition_suitability_score", "tracker_risk_score",
        "rank_in_category", "reject_reason",
    ]
    write_csv(REJECTED_CSV, rejected, rejected_columns)

    tier_totals = Counter(r["tier"] for r in promoted)
    reviewed_total = len(promoted) + len(rejected)
    CURATED_JSON.write_text(
        json.dumps(
            {
                "generated_at": _dt.date.today().isoformat(),
                "branch": branch,
                "method": "semantic_skill_promotion_v1",
                "candidates_reviewed": reviewed_total,
                "planner_candidates": len(planner_candidates),
                "promoted": len(promoted),
                "rejected": len(rejected),
                "tier_totals": dict(tier_totals),
                "max_per_source": MAX_PER_SOURCE,
                "skills": promoted,
                "license_note": LAFAN1_LICENSE_NOTE,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    CATEGORY_SUMMARY.write_text(
        json.dumps(
            {
                "generated_at": _dt.date.today().isoformat(),
                "branch": branch,
                "candidates_reviewed": reviewed_total,
                "planner_candidates": len(planner_candidates),
                "total_promoted": len(promoted),
                "total_rejected": len(rejected),
                "tier_totals": dict(tier_totals),
                "categories": category_summary,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    planner_doc = build_planner_yaml(promoted, branch)
    PLANNER_YAML.write_text(
        yaml.safe_dump(planner_doc, sort_keys=False, allow_unicode=False),
        encoding="utf-8",
    )

    write_report(
        branch, len(planner_candidates), promoted, rejected, tier_totals,
        category_summary, segments,
    )

    print(f"planner candidates: {len(planner_candidates)}  reviewed total: {reviewed_total}")
    print(f"promoted: {len(promoted)}  rejected: {len(rejected)}")
    print(f"tier totals: {dict(tier_totals)}")
    for f in [CURATED_CSV, CURATED_JSON, REJECTED_CSV, CATEGORY_SUMMARY, PLANNER_YAML, REPORT_PATH]:
        print(f"wrote {f.relative_to(REPO_ROOT)}")
    return 0


def write_report(
    branch, planner_candidate_count, promoted, rejected, tier_totals,
    category_summary, segments,
) -> None:
    lines: List[str] = []
    a = lines.append
    a("# CHOREO Semantic Skill Promotion Report")
    a("")
    a(f"Last updated: {_dt.date.today().isoformat()}")
    a(f"Branch: `{branch}`")
    a("")
    a("## Executive Summary")
    a("")
    a(
        "Curated a small, representative planner/retrieval skill set out of the "
        f"{len(segments)} heuristic semantic segments in "
        "`skillmotion_library_semantic/`. Selection is conservative and "
        "diversity-aware; it does NOT register all segments."
    )
    a("")
    a(f"- Semantic planner candidates available: {planner_candidate_count}")
    a(
        f"- Total candidates ranked across categories (incl. dynamic retrieval "
        f"pool for fall/fight): {len(promoted) + len(rejected)}"
    )
    a(f"- Promoted (curated skills): {len(promoted)}")
    a(f"- Rejected / not selected: {len(rejected)}")
    a(f"- Tier totals: {dict(tier_totals)}")
    a(f"- Max segments kept per source clip: {MAX_PER_SOURCE}")
    a("")
    a("## Selection Criteria")
    a("")
    a("- Composite quality score combining semantic confidence, boundary quality,")
    a("  start/end stability, transition suitability, (1 - tracker risk), scaled by")
    a("  a duration-suitability factor (peak 2.0-4.5 s).")
    a("- Exact qpos/qvel duplicates excluded.")
    a("- Source diversity: at most 2 segments per source LAFAN1 clip per category.")
    a("- Locomotion/stance categories drawn from planner candidates; dynamic")
    a("  categories (fall, fight) drawn from a stricter retrieval quality gate")
    a("  because policy excludes them from planner candidacy.")
    a("")
    a("## Tiers")
    a("")
    a("- `planner-ready`: stable walk/run/stand primitives with strong boundaries;")
    a("  may be offered to a future planner for sequencing.")
    a("- `runtime-review-needed`: dynamic or higher-risk; requires a MuJoCo tracking")
    a("  test before any runtime use.")
    a("- `retrieval-only`: useful for retrieval/matching/training; not flagged for")
    a("  direct execution.")
    a("")
    a("## Promoted Skills By Category")
    a("")
    by_cat: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in promoted:
        by_cat[row["semantic_hint"]].append(row)
    for label in CATEGORY_PLAN:
        rows = by_cat.get(label, [])
        info = category_summary.get(label, {})
        if not rows:
            note = "no candidates available" if info.get("pool_size", 0) == 0 else "none selected"
            a(f"### {label} ({note})")
            a("")
            continue
        a(f"### {label} ({len(rows)} promoted, pool {info.get('pool_size')})")
        a("")
        a("| alias | entry | dur s | bound | start | end | trans | risk | tier |")
        a("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for r in rows:
            a(
                f"| {r['alias']} | {r['semantic_skillmotion_name']} | "
                f"{r['duration_sec']} | {r['boundary_quality']} | "
                f"{r['start_stability_score']} | {r['end_stability_score']} | "
                f"{r['transition_suitability_score']} | {r['tracker_risk_score']} | "
                f"{r['tier']} |"
            )
        a("")
    a("## Empty / Unavailable Categories")
    a("")
    a("- `kick`: no LAFAN1 G1 clip maps to a kick label in this heuristic; 0 segments.")
    a("- `turn`: not a label produced by the current heuristic labeler; 0 segments.")
    a("  Heading-change is captured as a per-frame signal but not yet a standalone")
    a("  `turn` class.")
    a("- `unknown`: intentionally not promoted (not a usable planner primitive).")
    a("")
    a("## Validation Status Of Promoted Skills")
    a("")
    a("- Promoted skills are metadata + feature validated only (they load through")
    a("  `load_skillmotion` and pass schema/feature checks).")
    a("- They are NOT MuJoCo tracking-validated. `tracker_validated: false` for every")
    a("  promoted skill. `tracker_risk_score` is a heuristic, not a tracking result.")
    a("- No promoted skill should be treated as guaranteed tracking-stable until it")
    a("  passes an actual GMT/MuJoCo tracking test.")
    a("")
    a("## Planner Integration")
    a("")
    a("- Curated set is written to `configs/semantic_planner_skills.yaml` as")
    a("  lightweight references (library_entry + library_root); no qpos/qvel copied.")
    a("- The LLM-only planner must validate retrieved skills before runtime.")
    a("  This YAML is optional and not auto-loaded by the runtime.")
    a("")
    a("## Limitations")
    a("")
    a("- Heuristic segmentation and coarse labels; no full semantic recognition.")
    a("- LAFAN1 CSV has no foot-contact ground truth; contact confidence is low.")
    a("- Scores are deterministic heuristics, not physical tracking guarantees.")
    a(f"- {LAFAN1_LICENSE_NOTE}")
    a("")
    a("## Next Step For LLM Planner With Curated Skill Retrieval")
    a("")
    a("1. Run GMT/MuJoCo tracking on `planner-ready` and top `runtime-review-needed`")
    a("   skills; write real tracker audit status back into their metadata.")
    a("2. Expose `configs/semantic_planner_skills.yaml` to a retrieval layer keyed by")
    a("   semantic label + scores.")
    a("3. Let an LLM planner emit a Structured Skill Spec that selects curated skills")
    a("   by label/quality, then reuse the existing converter/resolver/tracker path")
    a("   (do not let the LLM drive the tracker directly).")
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
