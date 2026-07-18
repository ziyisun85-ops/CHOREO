"""Merge validated skills into assets/actions/skills/ as the single active library.

Plan + execute:
- Every validated-usable skill (from
  outputs/skill_validation/validated_callable_skills.json):
    * already in assets/actions/skills/  -> keep
    * in assets/actions/candidates/semantic/ -> MOVE into assets/actions/skills/
- Any entry in assets/actions/skills/ that is NOT a validated active skill
  (the full LAFAN1 material/retrieval clips) -> MOVE to
  archive/non_callable_skills_removed_from_main_library/

Whole-directory moves preserve metadata.yaml, qpos.npy, qvel.npy, features.npz
(and tracker_audit.json / local_body_pos.npy when present). Source traceability
is preserved both inside each metadata.yaml (original LAFAN1 CSV + frame range)
and in this script's merge plan + manifest.

No raw data is deleted. Moves are reversible from the archive / from the plan.
Use --plan-only to write the plan without moving anything.
"""
import argparse
import csv
import json
from pathlib import Path
import shutil

import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
MAIN_LIB = REPO_ROOT / "assets/actions/skills"
SEM_LIB = REPO_ROOT / "assets/actions/candidates/semantic"
ARCHIVE = REPO_ROOT / "archive" / "non_callable_skills_removed_from_main_library"
OUT_DIR = REPO_ROOT / "outputs" / "skill_library_merge"
VALIDATED = REPO_ROOT / "outputs" / "skill_validation" / "validated_callable_skills.json"


def _entry_meta(entry_dir):
    """Return (source_type, original_asset, source_clip, frame_range) for trace."""
    meta_path = entry_dir / "metadata.yaml"
    try:
        data = yaml.safe_load(meta_path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return "", "", "", ""
    source = data.get("source") or {}
    semantics = data.get("semantics") or {}
    seg = semantics.get("segmentation") or {}
    src_clip = seg.get("source_csv") or source.get("original_asset") or ""
    fr = ""
    if "source_frame_start" in seg and "source_frame_end" in seg:
        fr = f"[{seg['source_frame_start']},{seg['source_frame_end']})"
    return (
        str(source.get("type", "")),
        str(source.get("original_asset", "")),
        str(src_clip),
        fr,
    )


def build_plan():
    validated = json.loads(VALIDATED.read_text(encoding="utf-8"))
    validated_entries = {(v["library_root"], v["library_entry"]): v for v in validated}
    # The set of library_entry names that should be active in the main library.
    active_entry_names = {v["library_entry"] for v in validated}

    plan = []

    # 1) validated skills: keep (already main) or move-in (semantic).
    for v in validated:
        entry = v["library_entry"]
        if v["library_root"] == "assets/actions/skills":
            src = MAIN_LIB / entry
            action = "keep_in_main"
            src_root = "assets/actions/skills"
        else:
            src = SEM_LIB / entry
            action = "move_semantic_to_main"
            src_root = v["library_root"]
        stype, oasset, sclip, fr = _entry_meta(src if src.exists() else MAIN_LIB / entry)
        plan.append(
            {
                "skill_id": v["skill_id"],
                "library_entry": entry,
                "group": v["group"],
                "tier": v.get("tier", ""),
                "semantic_label": v.get("semantic_label", ""),
                "action": action,
                "source_root": src_root,
                "dest_root": "assets/actions/skills",
                "source_type": stype,
                "original_asset": oasset,
                "source_clip": sclip,
                "source_frame_range": fr,
            }
        )

    # 2) entries currently in main library that are NOT validated active skills
    #    -> archive (full LAFAN1 material / retrieval clips).
    for entry_dir in sorted(MAIN_LIB.iterdir()):
        if not entry_dir.is_dir():
            continue
        name = entry_dir.name
        if name in active_entry_names:
            continue
        stype, oasset, sclip, fr = _entry_meta(entry_dir)
        plan.append(
            {
                "skill_id": name,
                "library_entry": name,
                "group": "material",
                "tier": "material-only",
                "semantic_label": "",
                "action": "archive_material_from_main",
                "source_root": "assets/actions/skills",
                "dest_root": "archive/non_callable_skills_removed_from_main_library",
                "source_type": stype,
                "original_asset": oasset,
                "source_clip": sclip,
                "source_frame_range": fr,
            }
        )
    return plan


def write_plan(plan):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "merge_plan.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
    fields = [
        "skill_id",
        "library_entry",
        "group",
        "tier",
        "semantic_label",
        "action",
        "source_root",
        "dest_root",
        "source_type",
        "original_asset",
        "source_clip",
        "source_frame_range",
    ]
    with (OUT_DIR / "merge_plan.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in plan:
            w.writerow(row)


def execute(plan):
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    moved_in = moved_out = kept = 0
    for row in plan:
        entry = row["library_entry"]
        if row["action"] == "keep_in_main":
            kept += 1
            continue
        if row["action"] == "move_semantic_to_main":
            src = SEM_LIB / entry
            dest = MAIN_LIB / entry
            if dest.exists():
                continue  # already merged
            if not src.exists():
                raise FileNotFoundError(f"semantic source missing: {src}")
            shutil.move(str(src), str(dest))
            moved_in += 1
        elif row["action"] == "archive_material_from_main":
            src = MAIN_LIB / entry
            dest = ARCHIVE / entry
            if dest.exists():
                continue
            if not src.exists():
                continue
            shutil.move(str(src), str(dest))
            moved_out += 1
    return moved_in, moved_out, kept


def write_archive_manifest(plan):
    archived = [r for r in plan if r["action"] == "archive_material_from_main"]
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    lines = [
        "Non-callable Skills removed from the active assets/actions/skills/",
        "Branch: 20260613",
        "",
        "These are full LAFAN1-derived material/retrieval clips. They are NOT",
        "active callable skills (not referenced by any planner/runtime config)",
        "and were moved here so assets/actions/skills/ holds only validated active",
        "skills. They are valid converted derivatives (no raw data deleted); the",
        "raw LAFAN1 CSV stays in external/ (CC BY-NC-ND 4.0). Each entry keeps",
        "its metadata.yaml with original CSV source for traceability.",
        "",
        "Restore: move <entry>/ back to assets/actions/skills/<entry>/.",
        "",
        "ARCHIVED ENTRIES (entry | source_type | original_asset)",
        "-------------------------------------------------------",
    ]
    for r in archived:
        lines.append(f"{r['library_entry']} | {r['source_type']} | {r['original_asset']}")
    (ARCHIVE / "ARCHIVE_MANIFEST.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    plan = build_plan()
    write_plan(plan)
    n_keep = len([r for r in plan if r["action"] == "keep_in_main"])
    n_movein = len([r for r in plan if r["action"] == "move_semantic_to_main"])
    n_archive = len([r for r in plan if r["action"] == "archive_material_from_main"])
    print(
        f"[plan] keep={n_keep} move_semantic_to_main={n_movein} "
        f"archive_material={n_archive}  -> {OUT_DIR/'merge_plan.csv'}"
    )
    if args.plan_only:
        return

    moved_in, moved_out, kept = execute(plan)
    write_archive_manifest(plan)
    print(f"[execute] moved_in={moved_in} archived={moved_out} kept={kept}")
    final_count = len([d for d in MAIN_LIB.iterdir() if d.is_dir()])
    print(f"[result] assets/actions/skills/ now has {final_count} entries")


if __name__ == "__main__":
    main()
