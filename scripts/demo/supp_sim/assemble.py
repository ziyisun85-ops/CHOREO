"""Section 5/6 deliverables from the render facts: sim_backfill.json, DATA-H.json, ffprobe checks,
first/last-frame checks and the contact sheet.  Numbers come from logs (via the facts) only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from . import data as D
from . import video as V
from .clips import H_SEED, H_TASK, RACE, S17_SEED, S17_TASK, WALL
from .common import READABLE, assets, valrecs
from .hud import font

TRACKERS = (("SONIC", "sonic_g1"), ("MimicLite", "mimiclite_g1"), ("TWIST2", "twist2_g1"),
            ("OpenTrack", "opentrack_g1"), ("FRoM-W1", "hact_g1"), ("HoloMotion", "holomotion_g1"),
            ("ProtoMotions GTP", "protomotions_gtp_g1"), ("Humanoid-GPT", "humanoid_gpt_g1"))
EXPECTED = {"sim02_chain_fall.mp4": 12.0, "sim03_bullet_why.mp4": 13.0, "sim04_tie_second.mp4": 12.0,
            "sim04_tie_choreo.mp4": 12.0, "sim05_hermite.mp4": 10.0, "sim05_bridge.mp4": 9.4,
            "sim06_race_direct.mp4": 25.4, "sim06_race_hermite.mp4": 25.4, "sim06_race_stand.mp4": 25.4,
            "sim06_race_choreo.mp4": 25.4, "sim07_axe_kick.mp4": 3.4}
RACE_KEY = {"direct": "direct", "fixed_hermite": "hermite", "fixed_stand_bridge": "stand", "choreo": "choreo"}


def _tasks():
    return {t["task_id"]: t for t in json.loads((D.V3_RUN / "tasks.json").read_text())}


def _assignment(task):
    return json.loads((D.V3_RUN / "assignments.json").read_text())["groups"][0][task]


def data_h() -> tuple[dict, dict]:
    task = _tasks()[H_TASK]
    rows, notes = {}, {"missing_mpjpe_runs": []}
    for name, tracker in TRACKERS:
        recs = [valrecs()[f"0|{assets()[a]['asset_id']}|{tracker}"] for a in task["actions"]]
        for a, rec in zip(task["actions"], recs):
            missing = [r for r in rec["per_run"] if r["mpjpe_m"] is None]
            if missing:
                notes["missing_mpjpe_runs"].append({"tracker": name, "action": a, "runs": len(missing)})
        s = [int(r["successes"]) for r in recs]
        mpjpe_mm = 1000 * float(np.mean([r["mpjpe_m"] for r in recs]))
        rows[name] = {"s": s, "pooled": f"{100 * sum(s) / 15:.1f}%", "mpjpe": f"{mpjpe_mm:.1f}",
                      "_pooled": sum(s) / 15, "_mpjpe": mpjpe_mm}
    top = max(r["_pooled"] for r in rows.values())
    tied = [n for n, r in rows.items() if abs(r["_pooled"] - top) < 1e-12]
    most_precise = min(tied, key=lambda n: rows[n]["_mpjpe"])
    chosen = D.TRACKER_NAMES[_assignment(H_TASK)["tracker"]]
    out = {"skills": [READABLE[a] for a in task["actions"]],
           "rows": {n: {k: v for k, v in r.items() if not k.startswith("_")} for n, r in rows.items()}}
    if most_precise != chosen:   # spec: add explicit fields when the PPT's automatic reading would differ
        out["tied"], out["most_precise"] = tied, chosen
    notes.update(tied=tied, most_precise_by_rule=most_precise, choreo_choice=chosen,
                 consistent=most_precise == chosen)
    return out, notes


def backfill(facts: dict) -> dict:
    tasks = _tasks()
    h, r17 = tasks[H_TASK], tasks[S17_TASK]
    f02, f03, f04, f05a, f05b, f06 = (facts[k] for k in ("sim02", "sim03", "sim04", "sim05a", "sim05b", "sim06"))
    panels = f06["panels"]
    falling = [RACE_KEY[m] for m, _ in RACE if panels[m]["fell"]]
    wall = facts["sim01"]["wall"]
    stand_action = "stable_stand_bridge"
    if any(b not in (None, D.STAND_BRIDGE_ASSET) for b in f05b["bridge_ids"]):
        raise ValueError(f"S16b bridges are not only the stand bridge: {f05b['bridge_ids']}")
    out = {
        "H": {"task_id": H_TASK, "seed": H_SEED, "prompt": h["prompt"], "actions": h["actions"],
              "tracker": D.TRACKER_NAMES[_assignment(H_TASK)["tracker"]]},
        "s06_tracker": "HoloMotion",
        "s06_boundary_k": int(f02["boundary_k"]),
        "s14": {"task_id": H_TASK, "seed": H_SEED, "left_tracker": "HoloMotion", "right_tracker": "SONIC", "speed": "1×"},
        "s16": {"hermite_boundary": {"task_id": S17_TASK, "seed": S17_SEED, "k": int(f05a["k"])},
                "bridge_boundary": {"task_id": H_TASK, "seed": H_SEED, "k": int(f05b["k"]), "bridges": [stand_action]}},
        "s17_falling": falling,
        "s17": {"task_id": S17_TASK, "seed": S17_SEED, "prompt": r17["prompt"], "actions": r17["actions"],
                "tracker": f06["tracker"],
                "note": "S17 uses a different instruction than H (rule 5): H has no L=5 race where Direct and Fixed Hermite fail while Stand Bridge is clearly slower."},
        "sim01": [{"file": w["file"], "asset_id": w["asset_id"], "action": w["action"], "source": w["source"],
                   "tracker": w["tracker"]} for w in wall],
        "sim01_sources": [w["source"] for w in wall],
        "times": {
            "S06.t_fall": round(f02["t_fall_video"], 4),
            "S14.t_fall_left": round(f04["left"]["t_fall_video"], 4),
            "S14.t_done_right": round(f04["right"]["t_done_video"], 4),
            "S17.t_fall_direct": round(panels["direct"]["t_fall_video"], 4),
            "S17.t_fall_hermite": round(panels["fixed_hermite"]["t_fall_video"], 4),
            "S17.t_done_choreo": round(panels["choreo"]["t_done_video"], 4),
            "S17.t_done_stand": round(panels["fixed_stand_bridge"]["t_done_video"], 4),
        },
        "text": {
            "S08.entry_error": f"{f03['entry_error']['entry_error_m']:.2f}",
            "S08.root_speed": f"{f03['root_speed_mps']:.2f}",
            "S17.done_choreo": f"{panels['choreo']['t_done_sim']:.1f}",
            "S17.done_stand": f"{panels['fixed_stand_bridge']['t_done_sim']:.1f}",
        },
    }
    out["provenance"] = {
        "H": "assignments.json group 0 of outline_transition_nogmt_20261105_v3 (tracker); tasks.json (prompt/actions)",
        "s06_boundary_k": f"{f02['run_dir']}/episode.json: last reached boundary before the logged fall (fixed:holomotion_g1, CHOREO transitions)",
        "S06.t_fall": f"sim02 frame {round(f02['t_fall_video'] * 30)}: logged fall row {f02['fall_row']} "
                      f"(sim {f02['t_fall_sim']:.2f} s; 5-frame height<0.2 m / tilt>120 deg rule) in {f02['run_dir']}/telemetry/sequence_trace.npz",
        "S14.t_fall_left": f"sim04 left frame {f04['left']['fall_frame']}: same rollout as S06 (sim {f04['t_fall_sim_left']:.2f} s), clip starts at sim {f04['start_sim']:.3f} s",
        "S14.t_done_right": f"sim04 right frame {f04['right']['done_frame']}: last logged control step of {f04['right']['run_dir']} (sim {f04['t_done_sim_right']:.2f} s)",
        "S17.t_fall_direct": f"sim06 2x, frame {panels['direct']['fall_frame']}: logged fall at sim {panels['direct']['t_fall_sim']:.2f} s, {panels['direct']['run_dir']}",
        "S17.t_fall_hermite": f"sim06 2x, frame {panels['fixed_hermite']['fall_frame']}: logged fall at sim {panels['fixed_hermite']['t_fall_sim']:.2f} s, {panels['fixed_hermite']['run_dir']}",
        "S17.t_done_choreo": f"sim06 2x, frame {panels['choreo']['done_frame']}: completion at sim {panels['choreo']['t_done_sim']:.2f} s, {panels['choreo']['run_dir']}",
        "S17.t_done_stand": f"sim06 2x, frame {panels['fixed_stand_bridge']['done_frame']}: completion at sim {panels['fixed_stand_bridge']['t_done_sim']:.2f} s, {panels['fixed_stand_bridge']['run_dir']}",
        "S17.done_choreo": "executed control steps x 0.02 s of the CHOREO run (all_observed_frames x control_dt)",
        "S17.done_stand": "executed control steps x 0.02 s of the Fixed Stand Bridge run",
        "S08.entry_error": (f"root-relative body position error (transition_metrics.tracking_errors, {f03['entry_error']['bodies']} bodies, "
                            f"HoloMotion model) between the measured state (row {f03['measured_row']}, = robot_state_final of skill 4) and the "
                            f"next asset's entry frame {f03['entry_frame']} reanchored to it; value {f03['entry_error']['entry_error_m']:.4f} m. "
                            "The log has no entry_error_m for this boundary because the robot fell before entering the next skill."),
        "S08.root_speed": f"|root linear velocity| of the measured state, {f03['run_dir']} row {f03['measured_row']} ({f03['root_speed_mps']:.4f} m/s)",
        "s16.hermite_boundary": f"{f05a['run_dir']} attempt 1: {f05a['reason']}; Hermite reference {f05a['hermite_reference']}",
        "s16.bridge_boundary": f"{f05b['run_dir']} attempt 4: {f05b['reason']}, bridge_ids {f05b['bridge_ids']} ({D.STAND_BRIDGE_ASSET} = stable_stand_bridge)",
        "s17_falling": "episode.json fall flags of the four Table-4 runs (v3_table view)",
        "sim01": "best group-0 validation Tracker per asset (most successes, then lowest MPJPE); wave: single-action evidence overlay (HoloMotion)",
    }
    return out


def contact_sheet(sim_dir: Path, files: list[str], out_path: Path):
    tw, th, pad = 384, 216, 24
    cols = 3
    cells = []
    for name in files:
        info = V.probe(sim_dir / name)
        n = info["frames"]
        frames = [V.read_frame(sim_dir / name, i) for i in (0, n // 2, n - 1)]
        strip = Image.new("RGB", (3 * tw + 2 * 6, th + pad), (11, 15, 22))
        draw = ImageDraw.Draw(strip)
        draw.text((4, 3), f"{name}  {info['video_duration']:.2f}s  first / mid / last", font=font(15), fill=(233, 240, 248))
        for k, frame in enumerate(frames):
            strip.paste(Image.fromarray(frame).resize((tw, th), Image.LANCZOS), (k * (tw + 6), pad))
        cells.append(strip)
    w, h = cells[0].size
    rows = (len(cells) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (w + 12), rows * (h + 12)), (0, 0, 0))
    for i, cell in enumerate(cells):
        sheet.paste(cell, ((i % cols) * (w + 12), (i // cols) * (h + 12)))
    sheet.save(out_path)


def main(root: Path):
    sim_dir = root / "supp_video/assets/sim"
    facts = {p.stem: json.loads(p.read_text()) for p in (root / "facts").glob("*.json")}
    expected = dict(EXPECTED)
    for w in facts["sim01"]["wall"]:
        expected[w["file"]] = w["duration_s"]
    checks = {name: V.check(sim_dir / name, dur) for name, dur in sorted(expected.items())}
    bad = {k: v["errors"] for k, v in checks.items() if v["errors"]}
    # first/last frame checks
    last02 = V.read_frame(sim_dir / "sim02_chain_fall.mp4", checks["sim02_chain_fall.mp4"]["frames"] - 1).astype(int)
    inner = last02[100:960, 110:1810]   # scene only: the HUD and action bar stay in colour by design
    gray_dev = float(np.abs(inner - inner.mean(axis=2, keepdims=True)).max())
    race_last = [checks[f]["frames"] for _, f in RACE]
    frame_checks = {"sim02_last_frame_max_channel_spread": gray_dev,
                    "sim02_last_frame_is_grey": gray_dev <= 12,
                    "sim06_frame_counts": race_last, "sim06_aligned": len(set(race_last)) == 1,
                    "sim07_last_frame": f"apex row {facts['sim07']['apex_row']} (sim {facts['sim07']['apex_sim_s']:.2f} s), "
                                        f"{facts['sim07']['kick_foot']} foot at {facts['sim07']['apex_foot_height_m']:.3f} m",
                    "sim01_loops": [{"file": w["file"], "joint_rms_rad": round(w["loop_joint_rms_rad"], 3),
                                     "height_jump_m": round(w["loop_height_jump_m"], 3),
                                     "yaw_deg": round(w["loop_yaw_deg"], 1), "dissolve_frames": w["loop_dissolve_frames"]}
                                    for w in facts["sim01"]["wall"]]}
    data_h_json, data_h_notes = data_h()
    bf = backfill(facts)
    (sim_dir / "sim_backfill.json").write_text(json.dumps(bf, indent=2, ensure_ascii=False) + "\n")
    (root / "supp_video/assets/DATA-H.json").write_text(json.dumps(data_h_json, indent=2, ensure_ascii=False) + "\n")
    for path in (sim_dir / "sim_backfill.json", root / "supp_video/assets/DATA-H.json"):
        json.loads(path.read_text())
    contact_sheet(sim_dir, sorted(expected), sim_dir / "_contact_sheet.png")
    summary = {"checks": checks, "check_errors": bad, "frame_checks": frame_checks, "data_h_notes": data_h_notes}
    (root / "checks.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    print(json.dumps({"files": len(checks), "errors": bad, "frame_checks": {k: v for k, v in frame_checks.items()
                                                                            if k != "sim01_loops"},
                      "data_h": data_h_notes}, indent=1, ensure_ascii=False))
