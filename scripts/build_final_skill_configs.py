"""Build the FINAL callable/planner configs + manifest after the library merge.

Inputs:
- outputs/skill_library_merge/merge_plan.json        (51 active skills now in main)
- outputs/stand_transition_validation/stand_transition_results.json

Rules:
- final_callable_skills.yaml : skills that pass single-skill GMT execution
  (single_skill_ok). These remain in skillmotion_library/.
- final_planner_skills.yaml  : skills that pass BOTH single-skill execution AND
  stand->skill->stand (status == pass). Only these are planner-facing.
- A skill that passes single-skill but fails stand-exit is DEMOTED (kept callable,
  excluded from the planner config).
- A skill that fails single-skill execution after the move is ARCHIVED out of the
  active library into archive/non_callable_skillmotions_removed_from_main_library/
  and recorded.

All final configs point only to library_root: skillmotion_library.

Outputs:
- configs/final_callable_skills.yaml
- configs/final_planner_skills.yaml
- outputs/skill_library_merge/final_skillmotion_manifest.csv / .json
"""
import csv
import json
from pathlib import Path
import shutil

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_LIB = REPO_ROOT / "skillmotion_library"
ARCHIVE = REPO_ROOT / "archive" / "non_callable_skillmotions_removed_from_main_library"
MERGE_DIR = REPO_ROOT / "outputs" / "skill_library_merge"
ST_RESULTS = REPO_ROOT / "outputs" / "stand_transition_validation" / "stand_transition_results.json"

CALLABLE_YAML = REPO_ROOT / "configs" / "final_callable_skills.yaml"
PLANNER_YAML = REPO_ROOT / "configs" / "final_planner_skills.yaml"

GENERATED_AT = "2026-06-15"
BRANCH = "20260613"

PLANNER_CORE = ["walk_forward", "rl_stabilize_stand", "diffusion_mdm_wave_right_hand",
                "stable_stand_bridge", "stand_ready"]


def _meta(entry):
    meta = MAIN_LIB / entry / "metadata.yaml"
    try:
        return yaml.safe_load(meta.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return {}


def _fps(entry):
    return float((_meta(entry).get("identity") or {}).get("fps", 30.0))


def _trace(entry):
    data = _meta(entry)
    source = data.get("source") or {}
    semantics = data.get("semantics") or {}
    seg = semantics.get("segmentation") or {}
    fr = ""
    if "source_frame_start" in seg and "source_frame_end" in seg:
        fr = f"[{seg['source_frame_start']},{seg['source_frame_end']})"
    return {
        "source_type": str(source.get("type", "")),
        "original_asset": str(source.get("original_asset", "")),
        "source_clip": str(seg.get("source_csv") or source.get("original_asset") or ""),
        "source_frame_range": fr,
    }


def main():
    plan = json.loads((MERGE_DIR / "merge_plan.json").read_text(encoding="utf-8"))
    active = {r["skill_id"]: r for r in plan if r["action"] in ("keep_in_main", "move_semantic_to_main")}
    st = {r["skill_id"]: r for r in json.loads(ST_RESULTS.read_text(encoding="utf-8"))}

    callable_skills = {}
    planner_skills = {}
    manifest = []
    archived = []

    for sid, info in active.items():
        entry = info["library_entry"]
        res = st.get(sid, {})
        single_ok = bool(res.get("single_skill_ok"))
        stand_ok = bool(res.get("stand_transition_ok"))
        trace = _trace(entry)
        row = {
            "skill_id": sid,
            "library_entry": entry,
            "library_root": "skillmotion_library",
            "group": info["group"],
            "tier": info.get("tier", ""),
            "semantic_label": info.get("semantic_label", ""),
            "single_skill_ok": single_ok,
            "stand_transition_ok": stand_ok,
            "status": res.get("status", "unknown"),
            "in_final_callable": single_ok,
            "in_final_planner": stand_ok,
            **trace,
        }

        if not single_ok:
            # Archive out of the active library.
            src = MAIN_LIB / entry
            dest = ARCHIVE / entry
            if src.exists() and not dest.exists():
                shutil.move(str(src), str(dest))
            row["in_final_callable"] = False
            row["in_final_planner"] = False
            row["archived_reason"] = res.get("failure_reason", "single_skill_fail")
            archived.append(row)
            manifest.append(row)
            continue

        manifest.append(row)
        spec = {
            "library_entry": entry,
            "library_root": "skillmotion_library",
            "fps": _fps(entry),
            "default_start_frame": 0,
            "default_end_frame": None,
            "group": info["group"],
            "single_skill_validated": True,
            "stand_transition_validated": stand_ok,
        }
        if info["group"] == "semantic":
            spec["semantic_label"] = info.get("semantic_label", "")
            spec["tier"] = info.get("tier", "")
        callable_skills[sid] = spec
        if stand_ok:
            planner_skills[sid] = dict(spec)

    # ----- final_callable_skills.yaml -----
    callable_doc = {
        "version": 1,
        "generated_at": GENERATED_AT,
        "branch": BRANCH,
        "library_root": "skillmotion_library",
        "purpose": (
            "FINAL directly-callable skills. All live in skillmotion_library/ and "
            "passed single-skill GMT/MuJoCo execution from a stand_ready reset in "
            "the merged library layout. Generated by "
            "scripts/build_final_skill_configs.py."
        ),
        "validation": {
            "single_skill": "gmt_mujoco_static_full_clip_from_stand_ready",
            "source": "outputs/stand_transition_validation/",
        },
        "skills": callable_skills,
    }
    CALLABLE_YAML.write_text(yaml.safe_dump(callable_doc, sort_keys=False), encoding="utf-8")

    # ----- final_planner_skills.yaml -----
    # Planner-facing = EVERY skill that passed stand->skill->stand.
    core = {}
    for sid, spec in planner_skills.items():
        if active[sid]["group"] != "core":
            continue
        core[sid] = {
            "library_entry": spec["library_entry"],
            "library_root": "skillmotion_library",
            "fps": spec["fps"],
            "core_planner_primitive": sid in PLANNER_CORE,
            "single_skill_validated": True,
            "stand_transition_validated": True,
        }
    # stand_ready is a logical alias of stable_stand_bridge; expose it only if
    # the bridge passed.
    if "stable_stand_bridge" in core:
        core["stand_ready"] = {
            "library_entry": "stable_stand_bridge",
            "library_root": "skillmotion_library",
            "fps": _fps("stable_stand_bridge"),
            "core_planner_primitive": True,
            "alias_of": "stable_stand_bridge",
            "single_skill_validated": True,
            "stand_transition_validated": True,
        }
    semantic = {sid: spec for sid, spec in planner_skills.items()
                if active[sid]["group"] == "semantic"}

    planner_doc = {
        "version": 1,
        "generated_at": GENERATED_AT,
        "branch": BRANCH,
        "library_root": "skillmotion_library",
        "purpose": (
            "FINAL planner-facing skills. Every entry lives in skillmotion_library/ "
            "and passed BOTH single-skill GMT execution AND stand->skill->stand "
            "(stable_stand_bridge -> skill -> stable_stand_bridge). This is the "
            "authoritative planner skill source for the LLM-only top-level "
            "planner."
        ),
        "validation": {
            "requires": "single_skill_execution AND stand_entry AND stand_exit",
            "source": "outputs/stand_transition_validation/",
        },
        "core_planner_skills": core,
        "semantic_planner_skills": semantic,
    }
    PLANNER_YAML.write_text(yaml.safe_dump(planner_doc, sort_keys=False), encoding="utf-8")

    # ----- final manifest (every entry now in skillmotion_library/) -----
    fields = [
        "skill_id", "library_entry", "library_root", "group", "tier",
        "semantic_label", "single_skill_ok", "stand_transition_ok", "status",
        "in_final_callable", "in_final_planner", "source_type", "original_asset",
        "source_clip", "source_frame_range",
    ]
    with (MERGE_DIR / "final_skillmotion_manifest.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for row in manifest:
            w.writerow(row)
    (MERGE_DIR / "final_skillmotion_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    print(f"final_callable_skills.yaml: {len(callable_skills)} skills")
    print(f"final_planner_skills.yaml: {len(core)} core + {len(semantic)} semantic")
    print(f"archived (single-skill fail post-merge): {len(archived)}")
    print(f"final library entries: {len([d for d in MAIN_LIB.iterdir() if d.is_dir()])}")


if __name__ == "__main__":
    main()
