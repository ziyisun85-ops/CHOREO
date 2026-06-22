"""Re-validate every active skill in the merged skillmotion_library/.

For each active skill it runs the REAL harness orchestrator on the sequence:

    [stand_ready stabilization] -> <skill> -> <stable_stand_bridge>

via `scripts/run_harness_sequence.py` (subprocess, per-skill timeout). This one
run covers both required checks:

- single-skill GMT/MuJoCo execution: the `skill_001_<skill>` segment must
  succeed from a stand_ready reset (no crash, no fall, segment completes);
- stand-entry / stand-exit: the initial stabilization (stand entry) and the
  trailing transition + `stable_stand_bridge` (stand exit) must succeed, i.e.
  `stable_stand_bridge -> skill -> stable_stand_bridge`.

Classification per skill:
- pass                : run_summary.success == True (all segments ok)
- single_skill_fail   : the skill segment itself failed (or stabilization failed)
- stand_exit_fail     : skill ok but the transition/bridge back to stand failed

Outputs:
- outputs/stand_transition_validation/stand_transition_results.csv / .json
- outputs/stand_transition_validation/failed_stand_transition_skills.csv
- per-run artifacts under outputs/stand_transition_validation/runs/<task_id>/
"""
import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN_LIB = REPO_ROOT / "skillmotion_library"
OUT_DIR = REPO_ROOT / "outputs" / "stand_transition_validation"
RUNS_DIR = OUT_DIR / "runs"
CFG_DIR = OUT_DIR / "configs"
MERGE_PLAN = REPO_ROOT / "outputs" / "skill_library_merge" / "merge_plan.json"
BASE_HARNESS = REPO_ROOT / "configs" / "harness.yaml"

DEFAULT_TIMEOUT = 600
BRIDGE = "stable_stand_bridge"


def _entry_fps(library_entry):
    meta = MAIN_LIB / library_entry / "metadata.yaml"
    try:
        data = yaml.safe_load(meta.read_text(encoding="utf-8"))
        return float(data["identity"]["fps"])
    except Exception:  # noqa: BLE001
        return 30.0


def active_skills():
    """Active skills now in skillmotion_library/ (keep + moved-in)."""
    plan = json.loads(MERGE_PLAN.read_text(encoding="utf-8"))
    out = []
    for r in plan:
        if r["action"] in ("keep_in_main", "move_semantic_to_main"):
            out.append(
                {
                    "skill_id": r["skill_id"],
                    "library_entry": r["library_entry"],
                    "group": r["group"],
                    "tier": r.get("tier", ""),
                    "semantic_label": r.get("semantic_label", ""),
                }
            )
    return out


def _write_base_harness():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(BASE_HARNESS.read_text(encoding="utf-8"))
    config.setdefault("runtime", {})
    config["runtime"]["output_root"] = str(RUNS_DIR.resolve())
    config.setdefault("skillmotion", {})
    config["skillmotion"]["enabled"] = True
    config["skillmotion"]["library_root"] = "skillmotion_library"
    harness_path = OUT_DIR / "harness.yaml"
    harness_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return harness_path


def _gen_configs(skill):
    sid = skill["skill_id"]
    entry = skill["library_entry"]
    fps = _entry_fps(entry)
    task_id = f"st_{sid}"
    cfg = CFG_DIR / sid
    cfg.mkdir(parents=True, exist_ok=True)

    # Same-name skill alias would collide if skill_id == BRIDGE; handle that.
    is_bridge_self = sid == BRIDGE
    skills = {
        BRIDGE: {
            "library_entry": BRIDGE,
            "default_start_frame": 0,
            "default_end_frame": None,
            "matching_mode": "static",
            "fps": _entry_fps(BRIDGE),
            "description": "stand-ready bridge (stand entry/exit)",
        }
    }
    if not is_bridge_self:
        skills[sid] = {
            "library_entry": entry,
            "default_start_frame": 0,
            "default_end_frame": None,
            "matching_mode": "static",
            "fps": fps,
            "description": f"active skill under stand-transition validation: {sid}",
        }

    skills_yaml = cfg / "skills.yaml"
    skills_yaml.write_text(yaml.safe_dump({"skills": skills}, sort_keys=False), encoding="utf-8")

    # Sequence: skill then bridge (stand exit). For the bridge itself, just run
    # it twice so the stand->skill->stand shape still holds.
    seq_first = sid if not is_bridge_self else BRIDGE
    sequence = {
        "task_id": task_id,
        "sequence": [{"skill": seq_first}, {"skill": BRIDGE}],
    }
    seq_yaml = cfg / "sequence.yaml"
    seq_yaml.write_text(yaml.safe_dump(sequence, sort_keys=False), encoding="utf-8")

    transitions = {
        "task_id": task_id,
        "transitions": [
            {
                "from_skill": seq_first,
                "to_skill": BRIDGE,
                "mode": "interpolation",
                "num_frames": 24,
                "interpolation_mode": "hermite",
                "hermite_tension": 1.0,
                "reason": "stand_exit_back_to_stable_stand_bridge",
            }
        ],
    }
    trans_yaml = cfg / "transitions.yaml"
    trans_yaml.write_text(yaml.safe_dump(transitions, sort_keys=False), encoding="utf-8")
    return task_id, skills_yaml, seq_yaml, trans_yaml


def _classify(task_id, skill_id, returncode):
    run_dir = RUNS_DIR / task_id
    summary_path = run_dir / "run_summary.json"
    skill_seg = f"skill_001_{skill_id}" if skill_id != BRIDGE else f"skill_001_{BRIDGE}"
    if not summary_path.exists():
        return {
            "status": "single_skill_fail",
            "success": False,
            "single_skill_ok": False,
            "stand_transition_ok": False,
            "failed_segments": [],
            "failure_stage": "no_summary",
            "failure_reason": f"no run_summary (returncode={returncode})",
        }
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    failed = summary.get("failed_segments", [])
    success = bool(summary.get("success"))

    stab_failed = any(s.startswith("stabilization") for s in failed)
    skill_failed = skill_seg in failed
    exit_failed = any(
        s.startswith("transition_") or s == f"skill_002_{BRIDGE}" for s in failed
    )

    single_skill_ok = not stab_failed and not skill_failed
    if success:
        status = "pass"
        stage = None
        reason = None
    elif not single_skill_ok:
        status = "single_skill_fail"
        stage = "stabilization" if stab_failed else "skill"
        reason = "stabilization_fell" if stab_failed else "skill_segment_fell"
    else:
        status = "stand_exit_fail"
        stage = "stand_exit"
        reason = "transition_or_bridge_back_to_stand_failed"

    # Pull skill-segment failed_reason if available.
    seg_reason = None
    seg_json = run_dir / skill_seg / "result.json"
    if seg_json.exists():
        try:
            seg_reason = json.loads(seg_json.read_text(encoding="utf-8")).get("failed_reason")
        except Exception:  # noqa: BLE001
            seg_reason = None

    return {
        "status": status,
        "success": success,
        "single_skill_ok": single_skill_ok,
        "stand_transition_ok": success,
        "failed_segments": failed,
        "failure_stage": stage,
        "failure_reason": reason,
        "skill_segment_failed_reason": seg_reason,
    }


def _run_one(skill, harness_path, timeout):
    sid = skill["skill_id"]
    task_id, skills_yaml, seq_yaml, trans_yaml = _gen_configs(skill)
    cmd = [
        sys.executable,
        "scripts/run_harness_sequence.py",
        "--config",
        str(harness_path),
        "--sequence",
        str(seq_yaml),
        "--skills",
        str(skills_yaml),
        "--transitions",
        str(trans_yaml),
        "--motion-source",
        "skillmotion",
    ]
    started = time.time()
    rc = None
    timed_out = False
    log_path = RUNS_DIR / task_id / "_driver.log"
    try:
        proc = subprocess.run(
            cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=timeout
        )
        rc = proc.returncode
        (RUNS_DIR / task_id).mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            (proc.stdout or "") + "\n--STDERR--\n" + (proc.stderr or ""), encoding="utf-8"
        )
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        (RUNS_DIR / task_id).mkdir(parents=True, exist_ok=True)
        log_path.write_text(
            (exc.stdout or "") + "\n--STDERR--\n" + (exc.stderr or ""), encoding="utf-8"
        )
    elapsed = round(time.time() - started, 2)

    if timed_out:
        result = {
            "status": "single_skill_fail",
            "success": False,
            "single_skill_ok": False,
            "stand_transition_ok": False,
            "failed_segments": [],
            "failure_stage": "timeout",
            "failure_reason": f"timeout_after_{timeout}s",
        }
    else:
        result = _classify(task_id, sid, rc)

    result.update(
        {
            "skill_id": sid,
            "library_entry": skill["library_entry"],
            "library_root": "skillmotion_library",
            "group": skill["group"],
            "tier": skill.get("tier", ""),
            "semantic_label": skill.get("semantic_label", ""),
            "elapsed_sec": elapsed,
            "task_id": task_id,
        }
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT)
    parser.add_argument("--only", default=None, help="comma-separated skill_ids")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    CFG_DIR.mkdir(parents=True, exist_ok=True)
    harness_path = _write_base_harness()

    skills = active_skills()
    if args.only:
        wanted = set(args.only.split(","))
        skills = [s for s in skills if s["skill_id"] in wanted]
    print(f"[stand-transition] validating {len(skills)} active skills")

    results = []
    for i, skill in enumerate(skills, start=1):
        print(f"[{i}/{len(skills)}] {skill['skill_id']} ...", flush=True)
        r = _run_one(skill, harness_path, args.timeout)
        print(
            f"    -> {r['status']} (single_skill_ok={r['single_skill_ok']} "
            f"stand_ok={r['stand_transition_ok']}) {r['elapsed_sec']}s",
            flush=True,
        )
        results.append(r)

    # Write tables.
    fields = [
        "skill_id",
        "group",
        "tier",
        "semantic_label",
        "library_entry",
        "library_root",
        "status",
        "single_skill_ok",
        "stand_transition_ok",
        "failure_stage",
        "failure_reason",
        "skill_segment_failed_reason",
        "failed_segments",
        "elapsed_sec",
        "task_id",
    ]

    def _row(r):
        row = dict(r)
        row["failed_segments"] = ";".join(r.get("failed_segments") or [])
        return row

    with (OUT_DIR / "stand_transition_results.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in results:
            w.writerow(_row(r))
    (OUT_DIR / "stand_transition_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )

    failed = [r for r in results if r["status"] != "pass"]
    with (OUT_DIR / "failed_stand_transition_skills.csv").open(
        "w", newline="", encoding="utf-8"
    ) as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in failed:
            w.writerow(_row(r))

    summary = {
        "total_active_skills": len(results),
        "passed_stand_transition": len([r for r in results if r["status"] == "pass"]),
        "single_skill_ok": len([r for r in results if r["single_skill_ok"]]),
        "single_skill_fail": len([r for r in results if r["status"] == "single_skill_fail"]),
        "stand_exit_fail": len([r for r in results if r["status"] == "stand_exit_fail"]),
        "failed_skill_ids": [r["skill_id"] for r in failed],
    }
    (OUT_DIR / "stand_transition_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print("\n=== STAND-TRANSITION SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
