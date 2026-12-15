"""Shared clip machinery: playback of logged runs, validated entry poses, framing helpers."""
from __future__ import annotations

import json
import math
from functools import lru_cache
from pathlib import Path
import os as _os
_CHOREO_OUTPUTS = Path(_os.environ.get("CHOREO_OUTPUTS") or Path(__file__).resolve().parents[3] / "outputs")

import cv2
import numpy as np

cv2.setNumThreads(2)
from scipy.ndimage import gaussian_filter1d

from execution_runtime.g1_joints import G1_23_JOINT_NAMES, G1_29_JOINT_NAMES, convert_g1_joints

from . import data as D
from . import hud as Hd
from . import scene as S

FPS = 30
FREEZE_FRAMES = 18          # 0.6 s colour freeze before the grey hold
VALRECS = (_CHOREO_OUTPUTS / "supp_video_sim_20261120_v1/selection/valrecs.json")
V3_ASSETS = D.V3_RUN / "assets.json"

# Short labels for the on-screen action bar, full names for DATA-H (Fig. 3 style).
BAR_LABELS = {
    "stand_up": "Stand Up", "c16_-_run_turn_right_135_stageii": "Run+Turn",
    "g5_-_back_kick_stageii": "Back Kick", "c10_-_run_backwards_stop_run_forward_stageii": "Back→Fwd",
    "fighting_ready_stance": "Stance", "stand_idle": "Stand", "g15-_roundhouse_body_right_stageii": "Roundhouse",
    "c4_-_run_to_walk1_stageii": "Run→Walk", "crouch_down": "Crouch", "put_down_raised_hands": "Lower Hands",
}
READABLE = {
    "stand_up": "Stand Up", "c16_-_run_turn_right_135_stageii": "Run and Turn Right 135°",
    "g5_-_back_kick_stageii": "Back Kick", "c10_-_run_backwards_stop_run_forward_stageii": "Run Backward, Stop, Run Forward",
    "fighting_ready_stance": "Fighting-Ready Stance", "stand_idle": "Stand Still",
    "g15-_roundhouse_body_right_stageii": "Right Roundhouse Kick", "c4_-_run_to_walk1_stageii": "Run to Walk",
    "crouch_down": "Crouch Down", "put_down_raised_hands": "Lower Raised Hands",
    "step_forward_once": "Step Forward Once", "g6_-_axe_kick_stageii": "Axe Kick",
    "b2_-_walk_to_stand_stageii": "Walk to Stand", "stand_ready": "Ready Stance",
}


def rgba(color: str, alpha: float) -> np.ndarray:
    return np.array([*S.hex_rgb(S.PALETTE[color]), alpha], np.float32)


def ease(x: float) -> float:
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3 - 2 * x)


def to_1080(img: np.ndarray, vignette=True) -> np.ndarray:
    small = cv2.resize(img, (1920, 1080), interpolation=cv2.INTER_AREA)
    return Hd.vignette(small) if vignette else small


@lru_cache(maxsize=1)
def assets() -> dict:
    return json.loads(V3_ASSETS.read_text())


@lru_cache(maxsize=1)
def valrecs() -> dict:
    return json.loads(VALRECS.read_text())


def best_validation_run(action: str, tracker: str) -> dict:
    """Group-0 validation rollout of this asset/Tracker with the lowest MPJPE among successes."""
    rec = valrecs()[f"0|{assets()[action]['asset_id']}|{tracker}"]
    runs = [r for r in rec["per_run"] if r["success"]]
    best = min(runs, key=lambda r: r["mpjpe_m"])
    return {"dir": Path(best["path"]).parent, "seed": best["seed"], "mpjpe_m": best["mpjpe_m"],
            "successes": rec["successes"]}


def asset_frame_offset(action: str, ref: dict) -> int:
    """Asset frame shown at reference row 0 of a validation run: slide the whole validated
    reference along the asset (a single pose is ambiguous when a clip starts static)."""
    raw = np.load(Path(assets()[action]["directory"]) / "qpos.npy")[:, 7:]
    dof = ref["dof_pos"]
    if raw.shape[1] == 23:
        dof = dof[:, [G1_29_JOINT_NAMES.index(n) for n in G1_23_JOINT_NAMES]]
    n = min(len(dof), len(raw))
    costs = [float(np.abs(raw[o:o + n] - dof[:len(raw[o:o + n])]).mean()) for o in range(0, len(raw) - n + 1)]
    frame = int(np.argmin(costs))
    if costs[frame] > 1e-3:
        raise ValueError(f"{action}: validation reference does not match the asset ({costs[frame]:.4f})")
    return frame


def validated_entry_pose(action: str, tracker: str, entry_frame: int) -> tuple[np.ndarray, dict]:
    """Asset frame ``entry_frame`` at the position/heading it was validated from (no reanchor).

    Validation placed the whole asset with one rigid XY+yaw transform (reanchor of its start
    frame onto the robot after the stand stabilisation).  That transform is recovered from the
    logged validation reference, checked against every logged row, and applied to the entry frame.
    """
    best = best_validation_run(action, tracker)
    run = D.Run(best["dir"], f"validation {action} {tracker}")
    seg = run.skill_segments()[0]
    ref = run.reference(seg)
    start = asset_frame_offset(action, ref)
    raw = np.load(Path(assets()[action]["directory"]) / "qpos.npy").astype(np.float64)   # root quat xyzw
    yaw0 = D.yaw_of_wxyz(D.wxyz_from_xyzw(raw[start, 3:7]))
    delta = D.yaw_of_wxyz(D.wxyz_from_xyzw(ref["root_rot"][0])) - yaw0
    rot = np.array([[np.cos(delta), -np.sin(delta)], [np.sin(delta), np.cos(delta)]])
    joint_order = "gmt_g1_23" if raw.shape[1] == 7 + 23 else "g1_29"

    def place(frame: int) -> np.ndarray:
        q = np.zeros(36)
        rel = raw[frame, :3] - raw[start, :3]
        q[:2] = rot @ rel[:2] + ref["root_pos"][0][:2]
        q[2] = rel[2] + ref["root_pos"][0][2]
        q[3:7] = D.quat_mul(D.quat_yaw(delta), D.wxyz_from_xyzw(raw[frame, 3:7]))
        q[7:] = convert_g1_joints(raw[frame, 7:], joint_order, "g1_29")
        return q

    rows = min(len(ref["root_pos"]), len(raw) - start)
    pos_err = max(float(np.abs(place(start + j)[:3] - ref["root_pos"][j]).max()) for j in range(rows))
    dof_err = max(float(np.abs(place(start + j)[7:] - ref["dof_pos"][j]).max()) for j in range(rows))
    if pos_err > 2e-3 or dof_err > 2e-3:
        raise ValueError(f"{action}: validation placement not rigid (pos {pos_err:.4f} m, dof {dof_err:.4f} rad)")
    return place(entry_frame), {"validation_dir": str(best["dir"]), "seed": best["seed"],
                                "validated_start_frame": start, "entry_frame": entry_frame,
                                "placement_yaw_deg": float(np.degrees(delta)),
                                "placement_check_max_pos_m": pos_err, "placement_check_max_dof_rad": dof_err,
                                "reference_file": str(seg.runtime / "reference_frames.npz")}


def follow_track(renderer: S.G1Renderer, run, times, sigma_frames: float) -> np.ndarray:
    xy = np.array([renderer.body_pos(run.state(t))[:2] for t in times])
    return gaussian_filter1d(xy, sigma_frames, axis=0, mode="nearest") if sigma_frames > 0 else xy


def clamp_times(run, times):
    """Displayed sim time per frame: hold at the logged fall or at completion."""
    t_fall, t_done = run.fall_time(), run.done_time()
    disp, fall_i, done_i = [], None, None
    for i, t in enumerate(times):
        if t_fall is not None and t >= t_fall - 1e-9:
            fall_i = i if fall_i is None else fall_i
            disp.append(t_fall)
        elif t_done is not None and t >= t_done - 1e-9:
            done_i = i if done_i is None else done_i
            disp.append(t_done)
        else:
            disp.append(float(t))
    return disp, fall_i, done_i


class Framing:
    """Follow camera with fixed parameters; identical instances give identical cameras."""

    def __init__(self, screen_xy, distance, azimuth, elevation, fovy=32.0, anchor_z=0.72, sigma_frames=12.0):
        self.screen_xy, self.distance, self.azimuth = screen_xy, distance, azimuth
        self.elevation, self.fovy, self.anchor_z, self.sigma_frames = elevation, fovy, anchor_z, sigma_frames

    def cam(self, xy) -> S.Cam:
        return S.Cam.framed([xy[0], xy[1], self.anchor_z], self.screen_xy, self.distance, self.azimuth,
                            self.elevation, self.fovy)

    def params(self) -> dict:
        return {"screen_xy": list(self.screen_xy), "distance_m": self.distance, "azimuth_deg": self.azimuth,
                "elevation_deg": self.elevation, "fovy_deg": self.fovy, "anchor_z_m": self.anchor_z,
                "smoothing_sigma_frames": self.sigma_frames}


def playback(renderer, writer, run, times, framing: Framing, *, label, speeds, blocks, hud_size,
             bar_box, bar_size, stand=(), timer=True, stills=None) -> dict:
    """Render a logged run along per-frame sim times: colour freeze then grey + fail outline after a
    fall, timer held in action colour after completion."""
    disp, fall_i, done_i = clamp_times(run, times)
    track = follow_track(renderer, run, disp, framing.sigma_frames)
    if fall_i is not None:
        track[fall_i:] = track[fall_i]
    if done_i is not None:
        track[done_i:] = track[done_i]
    held = None
    for i, t in enumerate(disp):
        if writer is None and stills is not None and i not in stills:
            continue   # preview: only the requested frames
        frozen = (fall_i is not None and i >= fall_i) or (done_i is not None and i >= done_i)
        if frozen:
            if held is None:
                held = to_1080(renderer.render(run.state(t), framing.cam(track[i])))
            frame = held
            if fall_i is not None and i >= fall_i + FREEZE_FRAMES:
                frame = Hd.grayscale(held)
        else:
            frame = to_1080(renderer.render(run.state(t), framing.cam(track[i])))
        canvas = Hd.Canvas(frame)
        if fall_i is not None and i >= fall_i + FREEZE_FRAMES:
            canvas.border("fail", 8)
        canvas.hud_line(f"{label} · {speeds[i]}", hud_size)
        if timer:
            canvas.timer(t, hud_size, done=done_i is not None and i >= done_i)
        if blocks is not None:
            canvas.action_bar(blocks, t, bar_box, bar_size)
        if not frozen and any(a <= t < b for a, b in stand):
            canvas.stand_flash(i / FPS)
        out = canvas.array()
        if writer is not None:
            writer.write(out)
        if stills is not None and i in stills:
            stills[i] = out
    return {"fall_frame": fall_i, "done_frame": done_i,
            "t_fall_video": None if fall_i is None else fall_i / FPS,
            "t_done_video": None if done_i is None else done_i / FPS,
            "frames": len(disp), "first_xy": track[0].tolist()}


def heading_at(run, t) -> float:
    return D.yaw_of_wxyz(run.state(t)[3:7])


def motion_direction(renderer, run, t0, t1) -> float:
    a, b = renderer.body_pos(run.state(t0))[:2], renderer.body_pos(run.state(t1))[:2]
    d = b - a
    return float(math.atan2(d[1], d[0])) if np.linalg.norm(d) > 0.05 else heading_at(run, t1)
