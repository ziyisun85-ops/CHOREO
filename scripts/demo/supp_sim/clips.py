"""Section-4 clips.  Each function renders its file(s) from logged rollouts and returns measured facts."""
from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np

from execution_runtime.g1_joints import G1_29_JOINT_NAMES

from . import data as D
from . import hud as Hd
from . import scene as S
from . import video as V
from .common import (BAR_LABELS, FPS, Framing, assets, best_validation_run, ease, follow_track, heading_at,
                     motion_direction, playback, rgba, to_1080, validated_entry_pose, valrecs)

H_TASK, H_SEED = "sequence_5_007_v0", 71          # S06, S08, S12-S14, S16b
S17_TASK, S17_SEED = "sequence_5_072_v0", 23      # S17, S16a
SIM07_TASK = "sequence_5_057_v0"
S06_K, S16A_K, S16B_K = 4, 1, 4
HOLO_MODEL = S.ROOT / "external_baselines/omg/assets/holomotion/g1_29dof/scene_29dof.xml"
SONIC_MODEL = S.ROOT / "external_baselines/sonic/gear_sonic/data/robot_model/model_data/g1/scene_43dof.xml"


def _sink(path: Path, stills):
    return None if stills is not None else V.Writer(path)


def _close(writer):
    if writer is not None:
        writer.close()


def _emit(writer, stills, i, frame):
    if writer is not None:
        writer.write(frame)
    if stills is not None and i in stills:
        stills[i] = frame


def _wanted(stills, i):
    return stills is None or i in stills


# ------------------------------------------------------------------------------------------------
# SIM-02  S06: chain falls (fixed HoloMotion + CHOREO transitions)
# ------------------------------------------------------------------------------------------------
def sim02(r: S.G1Renderer, out: Path, stills=None) -> dict:
    run = D.Run(D.fixed_dir("holomotion_g1", H_TASK, H_SEED), "S06")
    t_fall = run.fall_time()
    k = max(b for b, v in run.boundaries.items() if v.get("reached"))
    if k != S06_K or not run.fell:
        raise ValueError("S06 run does not fall after boundary 4")
    asset = run.skill_segments()[k - 1]                  # the asset executed before the fall
    total = 360
    n1 = int(math.floor(FPS * (t_fall - 1.0 - asset.t0(run.dt)) + 1e-9))
    times = [t_fall - 1.0 - (n1 - i) / FPS for i in range(n1)] + [t_fall - 1.0 + j / 60 for j in range(total - n1)]
    speeds = ["1×"] * n1 + ["0.5×"] * (total - n1)
    direction = motion_direction(r, run, t_fall - 2.0, t_fall - 0.6)
    framing = Framing((1160, 570), 4.4, math.degrees(direction) + 90.0, -9.0, sigma_frames=14)
    writer = _sink(out / "sim02_chain_fall.mp4", stills)
    res = playback(r, writer, run, times, framing, label="SIM · CHOREO · HoloMotion", speeds=speeds,
                   blocks=run.action_timeline(BAR_LABELS), hud_size=34, bar_box=(110, 985, 1810, 1055),
                   bar_size=32, stills=stills)
    _close(writer)
    if res["fall_frame"] != n1 + 60:
        raise ValueError(f"fall frame {res['fall_frame']} != {n1 + 60}")
    t_fall_video = res["fall_frame"] / FPS
    if not 5.0 <= t_fall_video <= 9.0 or 12.0 - t_fall_video < 2.5:
        raise ValueError(f"S06 fall at {t_fall_video:.3f} s violates the 5-9 s / 2.5 s rule")
    return {"clip": "SIM-02", "file": "sim02_chain_fall.mp4", "run_dir": str(run.dir),
            "t_fall_sim": t_fall, "fall_row": run.fall_row(), "t_fall_video": t_fall_video,
            "slow_start_video": n1 / FPS, "start_sim": times[0], "boundary_k": k,
            "boundary_time": run.boundary_time(k), "boundary_kind": run.boundary_kind(k),
            "camera": framing.params()}


# ------------------------------------------------------------------------------------------------
# SIM-03  S08: bullet time at the boundary before the S06 fall
# ------------------------------------------------------------------------------------------------
def _fk_bodies(xml: Path, names, qpos):
    model = mujoco.MjModel.from_xml_path(str(xml))
    data = mujoco.MjData(model)
    adr = [int(model.jnt_qposadr[model.joint(n).id]) for n in G1_29_JOINT_NAMES]
    data.qpos[:] = model.qpos0
    data.qpos[:7] = qpos[:7]
    data.qpos[adr] = qpos[7:36]
    mujoco.mj_kinematics(model, data)
    return np.array([data.xpos[model.body(n).id] for n in names])


def entry_error(run: D.Run, row: int, measured, ghost_validated, model_xml: Path) -> dict:
    """Paper entry error (root-relative body position error, transition_metrics.tracking_errors)
    between the measured state and the next asset's entry frame reanchored as CHOREO would."""
    seg = next(s for s in run.segments if s.start <= row < s.stop)
    with np.load(run.dir / "telemetry" / f"segment_{run.segments.index(seg):04d}" / "trace.npz") as z:
        names = [str(n) for n in z["body_names"]]
        logged = np.asarray(z["executed_world_body_pos"][row - seg.start], float)
    act = _fk_bodies(model_xml, names, measured)
    ref = _fk_bodies(model_xml, names, D.reanchor(ghost_validated, measured))
    err = float(np.linalg.norm((act[1:] - act[:1]) - (ref[1:] - ref[:1]), axis=-1).mean())
    return {"entry_error_m": err, "fk_vs_logged_max_m": float(np.abs(act - logged).max()),
            "bodies": len(names), "model": str(model_xml)}


def _orbit_frame(r, meas, ghost, vel, cam, ghost_alpha=0.35, arrow=True, dash=True, afterimages=()):
    ps, pg = r.body_pos(meas), r.body_pos(ghost)
    ghosts = [(q, c) for q, c in afterimages]
    if ghost is not None and ghost_alpha > 0:
        ghosts.append((ghost, rgba("hermite", ghost_alpha)))
    arrows = [(ps, ps + 0.5 * vel, rgba("fail", 1.0), 0.05)] if arrow else []
    dashes = ([(a, b, rgba("text", 0.85), 0.011) for a, b in S.dashed_segments(ps, pg, 0.15, 0.10)]
              if dash and ghost is not None else [])
    return r.render(meas, cam, ghosts=ghosts, arrows=arrows, dashes=dashes, light_focus=(ps + pg) / 2)


def sim03(r: S.G1Renderer, out: Path, stills=None) -> dict:
    run = D.Run(D.fixed_dir("holomotion_g1", H_TASK, H_SEED), "S08")
    k = S06_K
    prev = run.skill_segments()[k - 1]
    row = prev.stop - 1
    meas, vel = run.qpos[row], run.qvel[row, :3]
    final = run.measured_state(prev)
    if np.abs(final["root_pos"] - meas[:3]).max() > 1e-5:
        raise ValueError("logged row differs from robot_state_final")
    entry = int(run.attempts[k]["diagnostics"]["direct_match"]["target_frame"])
    action = run.record["actions"][k]
    ghost, gmeta = validated_entry_pose(action, "holomotion_g1", entry)
    ps, pg = r.body_pos(meas), r.body_pos(ghost)
    u = (pg - ps)[:2] / np.linalg.norm((pg - ps)[:2])
    az_perp = math.degrees(math.atan2(u[0], -u[1]))     # camera right == u: solid left, ghost right
    mid = (ps + pg) / 2
    dist = 8.4
    total = 390
    writer = _sink(out / "sim03_bullet_why.mp4", stills)
    pixels = {}
    for i in range(total):
        cam = S.Cam(np.array([mid[0], mid[1], 0.60]), dist, az_perp - 60.0 + 120.0 * ease(i / (total - 1)), -8.0)
        if i in (60, total - 1):
            pixels[i] = cam.project([ps, pg]).round(1).tolist()
        if not _wanted(stills, i):
            continue
        canvas = Hd.Canvas(to_1080(_orbit_frame(r, meas, ghost, vel, cam)))
        canvas.hud_line("SIM · CHOREO · HoloMotion · time frozen", 34)
        _emit(writer, stills, i, canvas.array())
    _close(writer)
    err = entry_error(run, row, meas, ghost, HOLO_MODEL)
    return {"clip": "SIM-03", "file": "sim03_bullet_why.mp4", "run_dir": str(run.dir), "boundary_k": k,
            "freeze_sim_time": run.row_time(row), "measured_row": row, "entry_frame": entry, "action": action,
            "ghost": gmeta, "root_speed_mps": float(np.linalg.norm(vel)), "root_velocity": vel.tolist(),
            "entry_error": err, "pelvis_px_t2": pixels.get(60), "pelvis_px_t13": pixels.get(total - 1),
            "separation_m": float(np.linalg.norm((pg - ps)[:2])), "orbit_deg": [-60, 60],
            "camera": {"distance_m": dist, "elevation_deg": -8.0, "fovy_deg": 32.0,
                       "azimuth_perp_deg": az_perp}}


# ------------------------------------------------------------------------------------------------
# SIM-04L/R  S14: tie callback (same instruction and seed as S06)
# ------------------------------------------------------------------------------------------------
def sim04(r: S.G1Renderer, out: Path, stills=None) -> dict:
    left = D.Run(D.fixed_dir("holomotion_g1", H_TASK, H_SEED), "S14 left")
    right = D.Run(D.transition_dir("choreo", H_TASK, H_SEED), "S14 right")
    if right.record["tracker"] != "sonic_g1" or not right.success or not left.fell:
        raise ValueError("S14 runs do not match the selection")
    t0 = left.fall_time() - 85 / FPS
    times = [t0 + i / FPS for i in range(360)]
    direction = motion_direction(r, right, t0, t0 + 1.5)
    framing = Framing((880, 560), 3.9, math.degrees(direction) + 90.0, -8.0, sigma_frames=14)
    res = {}
    for side, run, name, fname in (("left", left, "HoloMotion", "sim04_tie_second.mp4"),
                                   ("right", right, "SONIC", "sim04_tie_choreo.mp4")):
        writer = _sink(out / fname, stills.get(side) if stills else None)
        res[side] = playback(r, writer, run, times, framing, label=f"SIM · CHOREO · {name}",
                             speeds=["1×"] * 360, blocks=run.action_timeline(BAR_LABELS), hud_size=46,
                             bar_box=(110, 990, 1560, 1060), bar_size=36,
                             stills=stills.get(side) if stills else None)
        res[side].update(run_dir=str(run.dir), file=fname)
        _close(writer)
    if res["right"]["done_frame"] is None or res["right"]["t_done_video"] >= 11.0:
        raise ValueError("S14 right panel must finish before 11.0 s")
    if res["left"]["fall_frame"] is None:
        raise ValueError("S14 left panel must fall")
    return {"clip": "SIM-04", "start_sim": t0, "left": res["left"], "right": res["right"],
            "t_fall_sim_left": left.fall_time(), "t_done_sim_right": right.done_time(),
            "camera": framing.params()}


# ------------------------------------------------------------------------------------------------
# SIM-05a  S16 first half: from the measured state (Hermite boundary of S17's CHOREO run)
# ------------------------------------------------------------------------------------------------
def _yaw_lerp_pose(a, b, w):
    out = np.array(b, float)
    out[:3] = (1 - w) * np.asarray(a[:3]) + w * np.asarray(b[:3])
    out[3:7] = D.slerp(a[3:7], b[3:7], w)
    out[7:] = (1 - w) * np.asarray(a[7:]) + w * np.asarray(b[7:])
    return out


def sim05a(r: S.G1Renderer, out: Path, stills=None) -> dict:
    run = D.Run(D.transition_dir("choreo", S17_TASK, S17_SEED), "S16a")
    k = S16A_K
    if run.boundary_kind(k) != "hermite":
        raise ValueError("S16a boundary is not a Hermite transition")
    prev, nxt = run.skill_segments()[k - 1], run.skill_segments()[k]
    tsegs = run.transition_segments(k)
    if len(tsegs) != 1:
        raise ValueError("expected one Hermite segment")
    href = run.reference(tsegs[0])
    nref = run.reference(nxt)
    meas = run.qpos[prev.stop - 1]
    t_b, t_entry = prev.t1(run.dt), nxt.t0(run.dt)
    entry = int(run.attempts[k]["diagnostics"]["direct_match"]["target_frame"])
    action = run.record["actions"][k]
    ghost_v, gmeta = validated_entry_pose(action, "holomotion_g1", entry)
    ghost_r = D.reference_qpos(nref, 0)                      # CHOREO's reanchored entry target
    end_gap = float(np.abs(D.reference_qpos(href, len(href["root_pos"]) - 1)[7:] - ghost_r[7:]).max())
    marks = [round(0.1 * m, 1) for m in range(1, int((len(href["root_pos"]) - 1) / href["fps"] / 0.1 + 1e-6) + 1)]
    marks = [m for m in marks if m < (len(href["root_pos"]) - 1) / href["fps"] - 1e-6]
    after, prev_pose = [], meas
    for m in marks:   # each afterimage shows the bodies that moved since the previous mark
        q = D.reference_at(href, m)
        after.append((m, q, prev_pose))
        prev_pose = q
    h0 = heading_at(run, t_b)
    az_front = math.degrees(h0) + 180.0
    A_end, B_end, C_start = 114, 133, 133
    # frame schedule
    sched = []
    for i in range(A_end):
        sched.append(("A", t_b, ease(i / (A_end - 1))))
    for i in range(A_end, B_end):
        sched.append(("B", t_b, ease((i - A_end + 1) / (B_end - A_end))))
    i = C_start
    while True:
        t = t_b + (i - C_start) / 60
        if t >= t_entry - 1e-9:
            sched.append(("C", t_entry, 1.0))
            break
        sched.append(("C", t, (t - t_b) / (t_entry - t_b)))
        i += 1
    coincide = len(sched) - 1
    for j in range(1, 16):
        sched.append(("D", t_entry, j / 15))
    for j in range(1, 61):
        sched.append(("E", t_entry + j / FPS, 1.0))
    while len(sched) < 300:
        sched.append(("F", t_entry + 2.0, 1.0))
    if len(sched) != 300 or abs(coincide / FPS - 6.0) > 0.2:
        raise ValueError(f"S16a schedule: {len(sched)} frames, coincide at {coincide / FPS:.3f}s")
    writer = _sink(out / "sim05_hermite.mp4", stills)
    label = {"A": "time frozen", "B": "time frozen", "C": "0.5×", "D": "time frozen", "E": "1×", "F": "time frozen"}
    pel = r.body_pos(meas)
    for i, (phase, t, w) in enumerate(sched):
        if not _wanted(stills, i):
            continue
        if phase == "A":
            az = az_front - 70.0 + 50.0 * w
        else:
            az = az_front - 20.0
        cam = S.Cam.framed([pel[0], pel[1], 0.72], (960, 545), 4.3, az, -8.0)
        q = run.state(t) if phase in ("C", "E", "F") else meas if phase in ("A", "B") else run.state(t_entry)
        ghosts = []
        if phase == "A":
            ghosts.append((ghost_v, rgba("hermite", 0.32)))
        elif phase == "B":
            ghosts.append((_yaw_lerp_pose(ghost_v, ghost_r, w), rgba("hermite", 0.32)))
        elif phase in ("C", "D"):
            fade = 1.0 - (w if phase == "D" else 0.0)
            tau = (t - t_b)
            ghosts += [(qa, rgba("hermite", 0.26 * fade), {"moved_from": qp, "min_move": 0.03, "emission": 0.35})
                       for m, qa, qp in after if m <= tau + 1e-9]
            ghosts.append((ghost_r, rgba("hermite", 0.32 * fade)))
        img = r.render(q, cam, ghosts=[g for g in ghosts if g[1][3] > 0.01])
        canvas = Hd.Canvas(to_1080(img))
        canvas.hud_line(f"SIM · CHOREO · HoloMotion · {label[phase]}", 34)
        _emit(writer, stills, i, canvas.array())
    _close(writer)
    return {"clip": "SIM-05a", "file": "sim05_hermite.mp4", "run_dir": str(run.dir), "task": S17_TASK,
            "seed": S17_SEED, "k": k, "boundary_time": t_b, "entry_time": t_entry, "entry_frame": entry,
            "action": action, "ghost": gmeta, "coincide_frame": coincide, "coincide_video_s": coincide / FPS,
            "hermite_reference": str(tsegs[0].runtime / "reference_frames.npz"),
            "hermite_frames": int(len(href["root_pos"])), "afterimage_marks_s": marks,
            "hermite_end_vs_target_max_rad": end_gap, "reason": run.attempts[k]["reason"]}


# ------------------------------------------------------------------------------------------------
# SIM-05b  S16 second half: Hermite rejected -> stand fallback (H boundary 4, CHOREO run)
# ------------------------------------------------------------------------------------------------
def sim05b(r: S.G1Renderer, out: Path, stills=None) -> dict:
    run = D.Run(D.transition_dir("choreo", H_TASK, H_SEED), "S16b")
    k = S16B_K
    if run.boundary_kind(k) != "stand":
        raise ValueError("S16b boundary is not the stand fallback")
    prev, nxt = run.skill_segments()[k - 1], run.skill_segments()[k]
    tsegs = run.transition_segments(k)
    refs = [(seg, run.reference(seg)) for seg in tsegs]
    meas, vel = run.qpos[prev.stop - 1], run.qvel[prev.stop - 1, :3]
    t_b, t_entry = prev.t1(run.dt), nxt.t0(run.dt)
    entry = int(run.attempts[k]["diagnostics"]["direct_match"]["target_frame"])
    action = run.record["actions"][k]
    ghost_v, gmeta = validated_entry_pose(action, "sonic_g1", entry)
    bridges = [seg.sid for seg in tsegs]

    def ref_pose(t):  # CHOREO-computed transition reference at absolute time t
        for seg, ref in refs:
            if seg.t0(run.dt) - 1e-9 <= t <= seg.t1(run.dt) + 1e-9:
                return D.reference_at(ref, t - seg.t0(run.dt))
        return None

    marks = [t_b + 0.1 * m for m in range(1, int((t_entry - t_b) / 0.1) + 1) if t_b + 0.1 * m < t_entry]
    kept = [(m, ref_pose(m)) for m in marks]   # CHOREO's bridge reference at every 0.1 s mark
    total, B_start, end_motion = 282, 60, 269
    times = []
    for i in range(total):
        if i < B_start:
            times.append(t_b)
        else:
            times.append(t_b + (min(i, end_motion) - B_start) / FPS)
    ps, pg = r.body_pos(meas), r.body_pos(ghost_v)
    u = (pg - ps)[:2] / np.linalg.norm((pg - ps)[:2])
    az_perp = math.degrees(math.atan2(u[0], -u[1]))
    mid = (ps + pg) / 2
    track = follow_track(r, run, times, 14)
    writer = _sink(out / "sim05_bridge.mp4", stills)
    for i, t in enumerate(times):
        if not _wanted(stills, i):
            continue
        wide = S.Cam(np.array([mid[0], mid[1], 0.60]), 8.2, az_perp - 12.0 + 8.0 * ease(i / 60), -11.0)
        close = S.Cam.framed([track[i][0], track[i][1], 0.72], (900, 585), 4.2, az_perp - 4.0, -8.0)
        w = ease((i - 45) / 45)
        cam = S.Cam(wide.lookat * (1 - w) + close.lookat * w, wide.distance * (1 - w) + close.distance * w,
                    wide.azimuth * (1 - w) + close.azimuth * w, wide.elevation * (1 - w) + close.elevation * w)
        ghost_alpha = 0.35 * (1 - ease((i - B_start) / 15))
        now = ref_pose(min(t, t_entry - 1e-6))
        ghosts = [(q, rgba("stand", 0.24 * (1 - (t - m) / 0.5)), {"moved_from": now, "min_move": 0.05, "emission": 0.35})
                  for m, q in kept if 0 <= t - m < 0.5]   # short trail: parts of the plan that moved in 0.5 s
        ghosts = [g for g in ghosts if g[1][3] > 0.01]
        if ghost_alpha > 0.01:
            ghosts.append((ghost_v, rgba("hermite", ghost_alpha)))
        dash = i < B_start
        dashes = ([(a, b, rgba("text", 0.85), 0.011) for a, b in S.dashed_segments(ps, pg, 0.15, 0.10)]
                  if dash else [])
        img = r.render(run.state(t), cam, ghosts=ghosts, dashes=dashes,
                       light_focus=(ps + pg) / 2 if i < B_start else None)
        canvas = Hd.Canvas(to_1080(img))
        canvas.hud_line("SIM · CHOREO · SONIC · " + ("time frozen" if i < B_start or i > end_motion else "1×"), 34)
        if 45 <= i < 165:
            a = min(1.0, (i - 45) / 6) * (1.0 if i < 150 else (165 - i) / 15)
            canvas.text((1380, 300), "Hermite rejected", 56, "fail", anchor="mm", bold=True, alpha=int(255 * a))
        _emit(writer, stills, i, canvas.array())
    _close(writer)
    done_video = (B_start + (t_entry - t_b) * FPS) / FPS
    return {"clip": "SIM-05b", "file": "sim05_bridge.mp4", "run_dir": str(run.dir), "task": H_TASK, "seed": H_SEED,
            "k": k, "boundary_time": t_b, "entry_time": t_entry, "reason": run.attempts[k]["reason"],
            "bridge_ids": run.boundaries[k]["bridge_ids"], "segments": bridges, "action": action,
            "ghost": gmeta, "bridge_end_video_s": done_video, "motion_end_video_s": end_motion / FPS,
            "afterimage_marks": len(marks), "afterimage_trail_s": 0.5,
            "direct_cost": run.attempts[k]["diagnostics"]["direct_match"]["total_cost"],
            "failed_thresholds": run.attempts[k]["diagnostics"]["direct_match"]["failed_thresholds"]}


# ------------------------------------------------------------------------------------------------
# SIM-06a-d  S17: four-way race at 2x (same Tracker, same seed, identical cameras)
# ------------------------------------------------------------------------------------------------
RACE = (("direct", "sim06_race_direct.mp4"), ("fixed_hermite", "sim06_race_hermite.mp4"),
        ("fixed_stand_bridge", "sim06_race_stand.mp4"), ("choreo", "sim06_race_choreo.mp4"))


def sim06(r: S.G1Renderer, out: Path, stills=None) -> dict:
    runs = {m: D.Run(D.transition_dir(m, S17_TASK, S17_SEED), m) for m, _ in RACE}
    trackers = {run.record["tracker"] for run in runs.values()}
    if len(trackers) != 1:
        raise ValueError(f"race panels use different Trackers: {trackers}")
    tracker = D.TRACKER_NAMES[trackers.pop()]
    times = [i * 2 / FPS for i in range(762)]
    choreo = runs["choreo"]
    direction = motion_direction(r, choreo, 1.0, 3.0)
    framing = Framing((960, 560), 4.0, math.degrees(direction) + 125.0, -8.0, sigma_frames=10)
    res = {}
    for m, fname in RACE:
        run = runs[m]
        writer = _sink(out / fname, stills.get(m) if stills else None)
        res[m] = playback(r, writer, run, times, framing, label=f"SIM · {D.METHOD_NAMES[m]} · {tracker}",
                          speeds=["2×"] * len(times), blocks=run.action_timeline(BAR_LABELS), hud_size=48,
                          bar_box=(110, 975, 1810, 1060), bar_size=36, stand=run.stand_intervals(),
                          stills=stills.get(m) if stills else None)
        res[m].update(file=fname, run_dir=str(run.dir), success=run.success, fell=run.fell,
                      t_fall_sim=run.fall_time(), t_done_sim=run.done_time(),
                      decisions=[run.boundary_kind(b) for b in sorted(run.attempts)],
                      stand_intervals=run.stand_intervals())
        _close(writer)
        event = res[m]["t_fall_video"] if run.fell else res[m]["t_done_video"]
        if event is None or event >= 24.0:
            raise ValueError(f"{m}: fall/done at {event} s, must be before 24.0 s")
    return {"clip": "SIM-06", "task": S17_TASK, "seed": S17_SEED, "tracker": tracker, "panels": res,
            "camera": framing.params()}


# ------------------------------------------------------------------------------------------------
# SIM-07  S19: same axe kick in simulation, last frame = kick apex, framed like the real clip
# ------------------------------------------------------------------------------------------------
REAL_BBOX = (0.364, 0.268, 0.548, 0.656)   # x0, y0, x1, y1 (normalised) of the real apex frame


def _robot_bbox(r: S.G1Renderer, qpos, cam) -> tuple[float, float, float, float]:
    r.model.vis.global_.fovy = cam.fovy
    r._write(r.model, r.data, qpos)
    mjcam = mujoco.MjvCamera()
    mjcam.type = mujoco.mjtCamera.mjCAMERA_FREE
    mjcam.lookat[:] = cam.lookat
    mjcam.distance, mjcam.azimuth, mjcam.elevation = cam.distance, cam.azimuth, cam.elevation
    r.renderer.enable_segmentation_rendering()
    r.renderer.update_scene(r.data, mjcam, r.option)
    seg = r.renderer.render()
    r.renderer.disable_segmentation_rendering()
    floor = r.model.geom("floor").id
    mask = (seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (seg[..., 0] >= 0) & (seg[..., 0] != floor)
    ys, xs = np.nonzero(mask)
    h, w = mask.shape
    return xs.min() / w, ys.min() / h, (xs.max() + 1) / w, (ys.max() + 1) / h


def sim07(r: S.G1Renderer, out: Path, stills=None) -> dict:
    best = None
    for seed in (11, 23, 37, 53, 71):
        run = D.Run(D.transition_dir("choreo", SIM07_TASK, seed), f"SIM-07 {seed}")
        if not run.success:
            continue
        seg = run.segment("skill_003_g6_")
        rows = range(seg.start, seg.stop)
        feet = np.array([[r.body_pos(run.qpos[i], n)[2] for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
                         for i in rows])
        side = int(np.argmax(feet.max(axis=0)))
        apex = seg.start + int(np.argmax(feet[:, side]))
        cand = (float(feet[:, side].max()), seed, run, apex, side)
        if best is None or cand[0] > best[0] + 1e-9:
            best = cand
    height, seed, run, apex_row, side = best
    t_apex = run.row_time(apex_row)
    q_apex = run.qpos[apex_row]
    h = heading_at(run, t_apex)
    pel = r.body_pos(q_apex)
    target_h = REAL_BBOX[3] - REAL_BBOX[1]
    target_aspect = (REAL_BBOX[2] - REAL_BBOX[0]) * 16 / ((REAL_BBOX[3] - REAL_BBOX[1]) * 9)
    trials = []
    for beta in (-35, -28, -21, -14, -7, 7, 14, 21, 28, 35):   # "in front, slightly to one side"
        cam = S.Cam(np.array([pel[0], pel[1], 0.80]), 4.5, math.degrees(h) + 180.0 + beta, -1.0)
        x0, y0, x1, y1 = _robot_bbox(r, q_apex, cam)
        trials.append((abs((x1 - x0) * 16 / ((y1 - y0) * 9) - target_aspect), beta))
    beta = min(trials)[1]
    cam = S.Cam(np.array([pel[0], pel[1], 0.80]), 4.5, math.degrees(h) + 180.0 + beta, -1.0)
    for _ in range(4):   # match size, then position, of the apex bounding box
        x0, y0, x1, y1 = _robot_bbox(r, q_apex, cam)
        cam.distance *= (y1 - y0) / target_h
        x0, y0, x1, y1 = _robot_bbox(r, q_apex, cam)
        _, _, right, up = cam.axes()
        f = 540 / math.tan(math.radians(cam.fovy) / 2)
        dx = ((x0 + x1) / 2 - (REAL_BBOX[0] + REAL_BBOX[2]) / 2) * 1920
        dy = ((y0 + y1) / 2 - (REAL_BBOX[1] + REAL_BBOX[3]) / 2) * 1080
        cam.lookat = cam.lookat + right * dx / f * cam.distance - up * dy / f * cam.distance
    final_bbox = _robot_bbox(r, q_apex, cam)
    total = 102
    writer = _sink(out / "sim07_axe_kick.mp4", stills)
    for i in range(total):
        if not _wanted(stills, i):
            continue
        t = t_apex - (total - 1 - i) / FPS
        _emit(writer, stills, i, to_1080(r.render(run.state(t), cam)))
    _close(writer)
    return {"clip": "SIM-07", "file": "sim07_axe_kick.mp4", "run_dir": str(run.dir), "task": SIM07_TASK,
            "seed": seed, "tracker": run.record["tracker"], "apex_row": apex_row, "apex_sim_s": t_apex,
            "kick_foot": ("left", "right")[side], "apex_foot_height_m": height,
            "bbox_norm": [round(v, 4) for v in final_bbox], "target_bbox_norm": list(REAL_BBOX),
            "side_offset_deg": beta, "camera": {"distance_m": cam.distance, "azimuth_deg": cam.azimuth,
                                                 "elevation_deg": cam.elevation, "lookat": cam.lookat.tolist()}}


# ------------------------------------------------------------------------------------------------
# SIM-01  skill wall: 12 single skills, each a validation rollout of its best Tracker
# ------------------------------------------------------------------------------------------------
TRACKERS_8 = ("sonic_g1", "mimiclite_g1", "twist2_g1", "opentrack_g1", "hact_g1", "holomotion_g1",
              "protomotions_gtp_g1", "humanoid_gpt_g1")
WALL = (("g6_-_axe_kick_stageii", "motion"), ("g10-_roundhouse_leading_left_stageii", "motion"),
        ("0028_jumping1_stageii", "motion"), ("dance_waltz", "motion"), ("crouch_down", "motion"),
        ("a5_-_pick_up_box_stageii", "motion"), ("0023_throwing_hard2_stageii", "motion"),
        ("general_a3_-_swing_arms_while_stand_stageii", "motion"), ("rl_horse_squat", "rl"),
        ("rl_walk_forward", "rl"), ("diffusion_wave_right_hand", "gen"), ("g4_-spinning_back_kick_stageii", "motion"))
GEN_RUNS = D.GEN_EVIDENCE / "holomotion_g1/episodes/generate/sm_ed99b7c46f84"


def wall_source(action: str):
    """Best validated Tracker (most successes, then lowest MPJPE) and its best rollout."""
    if action == "diffusion_wave_right_hand":   # single-action evidence overlay (HoloMotion 5/5, best error)
        runs = []
        for seed_dir in sorted(GEN_RUNS.iterdir()):
            rec = D.NativeClip(seed_dir, action)
            runs.append((rec.record["metrics"]["mpjpe_m"], seed_dir, rec))
        mpjpe, seed_dir, clip = min(runs, key=lambda x: x[0])
        return {"tracker": "holomotion_g1", "dir": seed_dir, "seed": int(seed_dir.name), "mpjpe_m": mpjpe,
                "successes": "5/5 (single-action evidence)", "clip": clip}
    aid = assets()[action]["asset_id"]
    ranked = []
    for tracker in TRACKERS_8:
        rec = valrecs().get(f"0|{aid}|{tracker}")
        if rec and rec["mpjpe_m"] is not None:
            ranked.append((-rec["successes"], rec["mpjpe_m"], tracker))
    _, _, tracker = min(ranked)
    best = best_validation_run(action, tracker)
    return {"tracker": tracker, "dir": best["dir"], "seed": best["seed"], "mpjpe_m": best["mpjpe_m"],
            "successes": f"{best['successes']}/3", "clip": D.Run(best["dir"], action)}


def _peak_time(clip, action) -> float:
    """Lowest pelvis for squat/crouch/pick-up skills, otherwise the peak of smoothed joint speed."""
    if isinstance(clip, D.Run):
        seg = clip.skill_segments()[0]
        rows = np.arange(seg.start, seg.stop)
    else:
        rows = np.arange(clip.n)
    q = clip.qpos[rows]
    if any(word in action for word in ("crouch", "squat", "pick_up")):
        return float((rows[int(np.argmin(q[:, 2]))] + 1) * clip.dt)
    speed = np.linalg.norm(np.diff(q[:, 7:], axis=0), axis=1) / clip.dt
    k = max(1, int(round(0.3 / clip.dt)))
    smooth = np.convolve(speed, np.ones(k) / k, mode="same")
    return float((rows[int(np.argmax(smooth))] + 1) * clip.dt)


LOOP_K = 9   # loop dissolve: the last 0.3 s fade into the source frames just before the clip start


def _loop_window(clip, length, need=None):
    """Start s of the shown window [s, s + length] whose loop point (s vs s + length) matches best."""
    best = None
    for s in np.arange(clip.dt, clip.t_end - length + 1e-9, 1 / FPS):
        if need is not None and not (s + need[1] <= need[0] <= s + need[2]):
            continue
        a, b = clip.state(s), clip.state(s + length)
        cost = float(np.sqrt(np.mean((a[7:] - b[7:]) ** 2))) + 2 * abs(a[2] - b[2])
        cost += 0.5 * abs(math.remainder(D.yaw_of_wxyz(a[3:7]) - D.yaw_of_wxyz(b[3:7]), 2 * math.pi))
        if best is None or cost < best[0]:
            best = (cost, float(s))
    return best


def sim01(r: S.G1Renderer, out: Path, stills=None, only=None) -> dict:
    facts = []
    for index, (action, source) in enumerate(WALL, start=1):
        if only and index not in only:
            continue
        src = wall_source(action)
        clip = src["clip"]
        apex = peak = None
        if index == 1:   # hero: kick apex inside 0-2.4 s of the output (S04 plays only that part)
            seg = clip.skill_segments()[0]
            rows = list(range(seg.start, seg.stop))
            z = np.array([max(r.body_pos(clip.qpos[i], n)[2] for n in ("left_ankle_roll_link", "right_ankle_roll_link"))
                          for i in rows])
            apex = clip.row_time(rows[int(np.argmax(z))])
        else:            # the window must contain the skill's most characteristic moment
            peak = _peak_time(clip, action)
        for length in (5.0, 4.5, 4.0):   # longest loopable window that satisfies the constraints
            if clip.t_end < length + clip.dt:
                continue
            if index == 1:
                need = (apex, 1.3, 2.1)
            elif clip.t_end < length + 0.2:   # whole rollout: nothing to choose
                need = None
            else:
                need = (peak, 0.5, length - 0.3)
            found = _loop_window(clip, length, need)
            if found is not None:
                cost, start = found
                break
        else:
            raise ValueError(f"{action}: no 4-5 s window satisfies the loop constraints")
        n_frames, span = int(round(length * FPS)), length
        p_start = r.body_pos(clip.state(start))[:2]
        p_end = r.body_pos(clip.state(start + span))[:2]
        heading = D.yaw_of_wxyz(clip.state(start)[3:7])
        if action == "rl_walk_forward":
            heading = math.atan2(*(p_end - p_start)[::-1])
        az = math.degrees(heading) + 180.0 - 30.0     # front view, 30 degrees to the side

        def view(t):
            xy = p_start + (p_end - p_start) * float(np.clip((t - start) / span, 0, 1))
            return S.Cam(np.array([xy[0], xy[1], 0.64]), 3.3, az, -4.0)

        name = f"sim01_wall_{index:02d}.mp4"
        sink = stills.get(index) if stills else None
        writer = _sink(out / name, sink)
        for j in range(n_frames):
            if not _wanted(sink, j):
                continue
            t = start + j / FPS
            frame = to_1080(r.render(clip.state(t), view(t)))
            m = j - (n_frames - LOOP_K)
            if m >= 0:   # dissolve into the frames just before the clip start -> seamless wrap
                tb = max(clip.dt, start - (LOOP_K - m) / FPS)
                w = (m + 1) / (LOOP_K + 1)
                other = to_1080(r.render(clip.state(tb), view(tb)))
                frame = (frame.astype(np.float32) * (1 - w) + other.astype(np.float32) * w).round().astype(np.uint8)
            _emit(writer, sink, j, frame)
        _close(writer)
        q0, q1 = clip.state(start), clip.state(start + length)
        facts.append({"file": name, "index": index, "action": action, "asset_id": assets()[action]["asset_id"],
                      "source": source, "tracker": D.TRACKER_NAMES[src["tracker"]], "tracker_id": src["tracker"],
                      "run_dir": str(src["dir"]), "rollout_seed": src["seed"], "rollout_mpjpe_m": src["mpjpe_m"],
                      "validation_successes": src["successes"], "shown_s": [start, start + length],
                      "dissolve_source_s": [max(clip.dt, start - LOOP_K / FPS), start], "duration_s": length,
                      "loop_dissolve_frames": LOOP_K, "loop_joint_rms_rad": float(np.sqrt(np.mean((q0[7:] - q1[7:]) ** 2))),
                      "loop_yaw_deg": math.degrees(abs(math.remainder(D.yaw_of_wxyz(q1[3:7]) - D.yaw_of_wxyz(q0[3:7]), 2 * math.pi))),
                      "loop_height_jump_m": float(abs(q1[2] - q0[2])),
                      "camera": {"azimuth_deg": az, "distance_m": 3.3, "elevation_deg": -4.0, "fovy_deg": 32.0,
                                 "follow": "linear pelvis pan over the window"},
                      "hero_apex_in_clip_s": None if apex is None else apex - start,
                      "peak_in_clip_s": None if peak is None else peak - start})
    return {"clip": "SIM-01", "wall": facts}
