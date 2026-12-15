#!/usr/bin/env python
"""Alone vs chained: one Tracker runs two actions as separate rollouts and as one sequence.

Left panel: the single-action validation rollouts of action 1 and action 2, played back to back
(a short dip marks the cut between the two rollouts).  Right panel: the fixed-Tracker test
rollout of the sequence.  Both panels share one clock; after the cut the left clock is shifted
so that action 2 starts on the same video frame in both panels.  Every pose is a logged control
step of outputs/outline_prepared_20261102_v4 (no re-simulation).

  render_alone_vs_chained.py                 # sequence_3_033_v0, SONIC, test seed 11
  render_alone_vs_chained.py --preview       # key-frame PNGs and facts only

Use the choreo conda env; EGL picks the GPU from MUJOCO_EGL_DEVICE_ID.
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import sys
from pathlib import Path
import os as _os
_CHOREO_OUTPUTS = Path(_os.environ.get("CHOREO_OUTPUTS") or Path(__file__).resolve().parents[2] / "outputs")

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # shared host: stay small
    os.environ.setdefault(_var, "2")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter1d  # noqa: E402

from supp_sim import data as D  # noqa: E402
from supp_sim import hud as Hd  # noqa: E402
from supp_sim import scene as S  # noqa: E402
from supp_sim import video as V  # noqa: E402
from supp_sim.common import READABLE, asset_frame_offset, assets, valrecs  # noqa: E402

DEFAULT_OUT = (_CHOREO_OUTPUTS / "alone_vs_chained_20261121_v1")
FPS = 30
PW, PH = 960, 1080          # one panel of the 1920x1080 frame
SUPERSAMPLE = 2
FREEZE = 18                 # colour hold before the grey fall frame (as in the supp clips)
DIP = 4                     # half-width in frames of the dip that marks the cut between rollouts
HOLD_END = 1.5              # seconds held after the last event
FAST_UNTIL = 1.0            # play 2x until this many seconds before action 1 ends
CAMERA = {"screen_xy": (480, 600), "distance_m": 4.2, "azimuth_rel_deg": 210.0, "elevation_deg": -10.0,
          "fovy_deg": 32.0, "anchor_z_m": 0.72, "smoothing_sigma_frames": 10.0}
LABELS = {**READABLE, "g19-_reverse_spin_cresent_left_stageii": "Spin Kick",
          "g15-_roundhouse_body_right_stageii": "Roundhouse Kick", "0012_sitting2_stageii": "Sit Down"}


def label(action: str) -> str:
    return LABELS.get(action, action)


def median_validation_run(action: str, tracker: str) -> tuple[D.Run, dict]:
    """Group-0 validation rollout with the median MPJPE among successes (not the best-looking one)."""
    rec = valrecs()[f"0|{assets()[action]['asset_id']}|{tracker}"]
    runs = sorted((r for r in rec["per_run"] if r["success"]), key=lambda r: (r["mpjpe_m"], r["seed"]))
    if not runs:
        raise ValueError(f"no successful group-0 validation rollout for {action} / {tracker}")
    pick = runs[(len(runs) - 1) // 2]
    return D.Run(Path(pick["path"]).parent, f"alone {action}"), pick


def validation_counts(asset_ids, tracker: str) -> dict:
    """[runs, successes] over all ten validation groups of the v4 run."""
    out = {a: [0, 0] for a in asset_ids}
    for path in glob.glob(str(D.V4_RUN / "episodes/validation/*/episode.json")):
        rec = json.loads(Path(path).read_text())
        if rec["tracker"] == tracker and rec["asset_id"] in out:
            out[rec["asset_id"]][0] += 1
            out[rec["asset_id"]][1] += bool(rec["success"])
    return out


def chained_outcomes(task: str, tracker: str, action2: str) -> list[dict]:
    seeds = json.loads((D.V4_RUN / "manifest.json").read_text())["test_seeds"]
    rows = []
    for seed in seeds:
        rec = json.loads((D.fixed_dir(tracker, task, seed) / "episode.json").read_text())
        failed = next((s for s in rec.get("segments", []) if not s["success"]), None)
        rows.append({"seed": seed, "fall": bool(rec["fall"]),
                     "fall_in_action2": bool(rec["fall"] and failed and failed["kind"] == "skill"
                                             and failed["action"] == action2 and failed["id"].startswith("skill_002"))})
    return rows


def entry_frame(run: D.Run, seg: D.Segment, action: str) -> dict:
    ref = run.reference(seg)
    start = asset_frame_offset(action, ref)
    return {"asset_entry_frame": start, "reference_rows": len(ref["root_pos"]),
            "asset_frames": int(assets()[action]["frames"])}


def heading_deg(run: D.Run, t: float) -> float:
    return math.degrees(D.yaw_of_wxyz(run.state(t)[3:7]))


def first_index(times, threshold) -> int | None:
    return next((i for i, t in enumerate(times) if t >= threshold - 1e-9), None)


def follow(renderer: S.G1Renderer, picks, sigma: float) -> np.ndarray:
    """Smoothed pelvis XY per frame; smoothing never crosses a change of rollout."""
    xy = np.array([renderer.body_pos(run.state(t))[:2] for run, t in picks])
    out = xy.copy()
    start = 0
    for i in range(1, len(picks) + 1):
        if i == len(picks) or picks[i][0] is not picks[start][0]:
            out[start:i] = gaussian_filter1d(xy[start:i], sigma, axis=0, mode="nearest")
            start = i
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", default="sequence_3_033_v0")
    parser.add_argument("--tracker", default="sonic_g1")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--preview", action="store_true", help="write key-frame PNGs instead of the video")
    args = parser.parse_args()

    chained = D.Run(D.fixed_dir(args.tracker, args.task, args.seed), "chained")
    a1, a2 = chained.record["actions"][:2]
    skills = chained.skill_segments()
    if not chained.fell or len(skills) < 2 or chained.fall_row() < skills[1].start:
        raise ValueError("the chained rollout must fall inside action 2")
    alone1, pick1 = median_validation_run(a1, args.tracker)
    alone2, pick2 = median_validation_run(a2, args.tracker)
    if not (alone1.success and alone2.success):
        raise ValueError("selected alone rollouts did not succeed")

    # One clock (the chained rollout's).  Left: rollout 1 until it ends, then rollout 2 shifted so that
    # action 2 starts on the same frame as in the chained rollout.
    kick_c = skills[1].t0(chained.dt)
    offset = kick_c - alone2.skill_segments()[0].t0(alone2.dt)
    cut = alone1.t_end
    if not (0.0 <= cut - offset and cut <= kick_c + 1e-9):
        raise ValueError(f"cannot align: cut {cut:.2f} s, offset {offset:.2f} s, action 2 at {kick_c:.2f} s")
    t_fall = chained.fall_time()
    t_done2 = alone2.t_end + offset
    t_end = max(t_fall, t_done2) + HOLD_END
    n_fast = int(round((cut - FAST_UNTIL) * FPS / 2))
    taus = [2 * i / FPS for i in range(n_fast)]
    t0 = 2 * n_fast / FPS
    taus += [t0 + j / FPS for j in range(int(math.ceil((t_end - t0) * FPS)))]
    speeds = ["2×"] * n_fast + ["1×"] * (len(taus) - n_fast)
    i_cut, i_kick = first_index(taus, cut), first_index(taus, kick_c)
    i_fall, i_done = first_index(taus, t_fall), first_index(taus, t_done2)

    left = [(alone1, min(t, alone1.t_end)) if t < cut else (alone2, min(t - offset, alone2.t_end)) for t in taus]
    right = [(chained, min(t, t_fall)) for t in taus]

    tracker_name = D.TRACKER_NAMES.get(args.tracker, args.tracker)
    asset_ids = [assets()[a1]["asset_id"], assets()[a2]["asset_id"]]
    counts = validation_counts(asset_ids, args.tracker)
    outcomes = chained_outcomes(args.task, args.tracker, a2)
    n_fall2 = sum(o["fall_in_action2"] for o in outcomes)
    # Camera azimuth relative to each rollout's heading when its shown action starts.
    yaw = {id(alone1): heading_deg(alone1, 0.0), id(alone2): heading_deg(alone2, kick_c - offset),
           id(chained): heading_deg(chained, kick_c)}

    renderer = S.G1Renderer(width=PW * SUPERSAMPLE, height=PH * SUPERSAMPLE)
    track_l = follow(renderer, left, CAMERA["smoothing_sigma_frames"])
    track_r = follow(renderer, right, CAMERA["smoothing_sigma_frames"])
    track_r[i_fall:] = track_r[i_fall]
    if i_done is not None:
        track_l[i_done:] = track_l[i_done]

    def panel(run, t, xy, cache):
        key = (id(run), round(t, 6), round(float(xy[0]), 6), round(float(xy[1]), 6))
        if cache.get("key") != key:
            cam = S.Cam.framed([xy[0], xy[1], CAMERA["anchor_z_m"]], CAMERA["screen_xy"], CAMERA["distance_m"],
                               yaw[id(run)] + CAMERA["azimuth_rel_deg"], CAMERA["elevation_deg"],
                               CAMERA["fovy_deg"], width=PW, height=PH)
            img = renderer.render(run.state(t), cam)
            cache["key"], cache["img"] = key, cv2.resize(img, (PW, PH), interpolation=cv2.INTER_AREA)
        return cache["img"]

    bg = np.array(Hd.rgb("bg"), np.float32)
    blocks_l = [{"kind": "action", "label": label(a1), "t0": alone1.skill_segments()[0].t0(alone1.dt), "t1": cut},
                {"kind": "cut", "label": "", "t0": None, "t1": None},
                {"kind": "action", "label": label(a2), "t0": kick_c, "t1": t_done2}]
    blocks_r = chained.action_timeline({a: label(a) for a in chained.record["actions"]})[:3]

    def compose(i, cache_l, cache_r) -> np.ndarray:
        img_l = panel(*left[i], track_l[i], cache_l).astype(np.float32)
        if i_cut is not None and abs(i - i_cut) <= DIP:
            w = 0.9 * (1 - abs(i - i_cut) / (DIP + 1))
            img_l = img_l * (1 - w) + bg * w
        img_r = panel(*right[i], track_r[i], cache_r)
        grey = i >= i_fall + FREEZE
        if grey:
            img_r = Hd.grayscale(img_r)
        frame = np.concatenate([img_l.clip(0, 255).astype(np.uint8), img_r], axis=1)
        c = Hd.Canvas(frame)
        c.draw.line([(PW, 0), (PW, PH)], fill=(*Hd.rgb("dim"), 140), width=2)
        rollout = 1 if i_cut is None or i < i_cut else 2
        n1, s1 = counts[asset_ids[0]]
        n2, s2 = counts[asset_ids[1]]
        for x0, title, sub, line3, line4 in (
                (40, "ALONE", f"{tracker_name} · two separate rollouts",
                 f"rollout {rollout}/2: {label(a1) if rollout == 1 else label(a2)}",
                 f"{label(a1)} {s1}/{n1} · {label(a2)} {s2}/{n2} succeed alone"),
                (PW + 40, "CHAINED", f"{tracker_name} · one rollout · test seed {args.seed}",
                 f"{label(a1)} → {label(a2)}",
                 f"{n_fall2}/{len(outcomes)} test seeds fall in {label(a2)}")):
            c.text((x0, 56), title, 44, "text", anchor="lm", bold=True)
            c.text((x0, 102), sub, 24, "dim", anchor="lm")
            c.text((x0, 138), line3, 26, "action", anchor="lm")
            c.text((x0, 174), line4, 24, "text", anchor="lm")
        c.action_bar(blocks_l, taus[i], (40, 985, PW - 40, 1045), 26)
        c.action_bar(blocks_r, taus[i], (PW + 40, 985, 2 * PW - 40, 1045), 26)
        if i_done is not None and i >= i_done:
            c.text((PW / 2, 260), "DONE", 56, "action", anchor="mm", bold=True)
        if grey:
            c.draw.rectangle([PW + 2, 2, 2 * PW - 3, PH - 3], outline=(*Hd.rgb("fail"), 255), width=8)
            c.text((PW * 1.5, 260), "FALL", 56, "fail", anchor="mm", bold=True)
        c.draw.rounded_rectangle([PW - 46, 30, PW + 46, 82], radius=10, fill=(*Hd.rgb("bg"), 255))
        c.text((PW, 56), speeds[i], 30, "text", anchor="mm", bold=True)
        return c.array()

    facts = {
        "task": args.task, "tracker": args.tracker, "test_seed": args.seed, "actions": [a1, a2],
        "chained_run": str(chained.dir),
        "alone_runs": [{"action": a1, "dir": str(alone1.dir), "seed": pick1["seed"], "mpjpe_m": pick1["mpjpe_m"],
                        "rule": "group-0 validation, median MPJPE among successes"},
                       {"action": a2, "dir": str(alone2.dir), "seed": pick2["seed"], "mpjpe_m": pick2["mpjpe_m"],
                        "rule": "group-0 validation, median MPJPE among successes"}],
        "validation_counts_all_groups": {a: {"asset_id": aid, "runs": counts[aid][0], "successes": counts[aid][1]}
                                         for a, aid in zip((a1, a2), asset_ids)},
        "chained_outcomes_all_test_seeds": outcomes,
        "entry_frames": {"alone_action1": entry_frame(alone1, alone1.skill_segments()[0], a1),
                         "alone_action2": entry_frame(alone2, alone2.skill_segments()[0], a2),
                         "chained_action1": entry_frame(chained, skills[0], a1),
                         "chained_action2": entry_frame(chained, skills[1], a2)},
        "chained_boundary_1": chained.boundary_kind(1),
        "sim_times_s": {"cut": cut, "action2_start": kick_c, "left_offset_after_cut": offset,
                        "chained_fall": t_fall, "alone_action2_done": t_done2},
        "video_frames": {"total": len(taus), "fast_2x_frames": n_fast, "cut": i_cut, "action2_start": i_kick,
                         "fall": i_fall, "grey": i_fall + FREEZE, "alone_action2_done": i_done},
        "duration_s": len(taus) / FPS, "camera": CAMERA, "render": f"{PW * SUPERSAMPLE}x{PH * SUPERSAMPLE} per panel",
    }
    args.out.mkdir(parents=True, exist_ok=True)
    stem = f"alone_vs_chained_{args.task}_{args.tracker}_s{args.seed}"
    try:
        cache_l, cache_r = {}, {}
        if args.preview:
            prev = args.out / "previews"
            prev.mkdir(exist_ok=True)
            keys = sorted({0, n_fast - 1, i_cut - DIP - 2, i_cut, i_kick, (i_kick + i_fall) // 2, i_fall,
                           i_fall + FREEZE + 2, i_done, len(taus) - 1} - {None})
            for i in keys:
                cv2.imwrite(str(prev / f"{stem}_f{i:03d}.png"), cv2.cvtColor(compose(i, {}, {}), cv2.COLOR_RGB2BGR))
            (prev / f"{stem}_facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False))
            print("preview frames:", keys)
        else:
            path = args.out / f"{stem}.mp4"
            writer = V.Writer(path)
            for i in range(len(taus)):
                writer.write(compose(i, cache_l, cache_r))
            writer.close()
            facts["file"] = str(path)
            facts["ffprobe"] = V.check(path, len(taus) / FPS)
            (args.out / f"{stem}_facts.json").write_text(json.dumps(facts, indent=1, ensure_ascii=False))
            print(json.dumps(facts["ffprobe"], indent=1))
    finally:
        renderer.close()
    print(json.dumps({k: facts[k] for k in ("sim_times_s", "video_frames", "duration_s")}, indent=1))


if __name__ == "__main__":
    main()
