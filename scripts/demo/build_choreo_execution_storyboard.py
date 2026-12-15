#!/usr/bin/env python3
"""Build a provenance-preserving CHOREO instruction-to-execution video.

The script does not run planning, simulation, or tracking. It makes a
presentation video from a completed recorded CHOREO execution and its manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import textwrap
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "experiments/transition/video_sequence_8_013_final_v1/table3_transition_comparison_compat_v2.mp4"
DEFAULT_MANIFEST = ROOT / "experiments/transition/video_sequence_8_013_final_v1/video_manifest.json"

WIDTH, HEIGHT, FPS = 1280, 720, 30.0
INTRO_SECONDS, PLAN_SECONDS, OUTRO_SECONDS, PLAYBACK_SPEED = 4.0, 8.0, 4.0, 2.0
BG, PANEL = (16, 22, 33), (25, 34, 49)
CYAN, GREEN, MUTED, WHITE = (236, 186, 82), (94, 205, 126), (183, 194, 208), (244, 247, 251)

PLAN = [
    ("Walk backward", "b4 stand-to-walk-back"),
    ("Run, hop, then walk", "c19 run-hop-walk"),
    ("Sit down", "0012 sitting"),
    ("Conversational gestures", "d3 gestures"),
    ("Dance freely", "dance"),
    ("Raise right hand", "raise_right_hand_fast"),
    ("Walk to run", "c5 walk-to-run"),
    ("Squat backward", "squat_back"),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def draw_text(frame, value, x, y, *, scale=0.6, color=WHITE, thickness=1, width=None, gap=None):
    lines = [str(value)] if width is None else (
        textwrap.wrap(str(value), width=max(10, int(width / max(8, 19 * scale)))) or [""]
    )
    gap = int(30 * scale + 10) if gap is None else gap
    for line in lines:
        cv2.putText(frame, line, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX,
                    scale, color, thickness, cv2.LINE_AA)
        y += gap
    return y


def rounded(frame, x0, y0, x1, y1, fill, radius=16, border=None):
    cv2.rectangle(frame, (x0 + radius, y0), (x1 - radius, y1), fill, -1)
    cv2.rectangle(frame, (x0, y0 + radius), (x1, y1 - radius), fill, -1)
    for x, y in ((x0 + radius, y0 + radius), (x1 - radius, y0 + radius),
                 (x0 + radius, y1 - radius), (x1 - radius, y1 - radius)):
        cv2.circle(frame, (x, y), radius, fill, -1)
    if border:
        cv2.rectangle(frame, (x0, y0), (x1, y1), border, 1)


def header(frame, section, right):
    cv2.putText(frame, "CHOREO", (32, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.92, CYAN, 2, cv2.LINE_AA)
    cv2.putText(frame, section, (187, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.61, WHITE, 1, cv2.LINE_AA)
    draw_text(frame, right, WIDTH - 355, 37, scale=0.37, color=MUTED)
    cv2.line(frame, (32, 62), (WIDTH - 32, 62), (67, 82, 103), 1)


def plan_card(frame, index, title, detail, x, y, *, active=False, complete=False, compact=False):
    card_w, card_h = (440, 50) if compact else (560, 56)
    fill = (48, 73, 69) if complete else ((53, 66, 87) if active else PANEL)
    border = GREEN if complete else (CYAN if active else (62, 78, 100))
    rounded(frame, x, y, x + card_w, y + card_h, fill, 10, border)
    bubble = GREEN if complete else (CYAN if active else (83, 102, 128))
    cv2.circle(frame, (x + 24, y + card_h // 2), 14, bubble, -1)
    mark = "OK" if complete else str(index)
    cv2.putText(frame, mark, (x + 14 if complete else x + 20, y + card_h // 2 + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34 if complete else 0.45, BG, 1, cv2.LINE_AA)
    cv2.putText(frame, title, (x + 50, y + 24), cv2.FONT_HERSHEY_SIMPLEX,
                0.44 if compact else 0.51, WHITE, 1, cv2.LINE_AA)
    if not compact:
        cv2.putText(frame, detail, (x + 50, y + 46), cv2.FONT_HERSHEY_SIMPLEX,
                    0.34, MUTED, 1, cv2.LINE_AA)


def intro_frame(prompt):
    frame = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
    for radius, color in ((360, (20, 46, 63)), (250, (25, 57, 73)), (130, (34, 69, 83))):
        cv2.circle(frame, (1000, 120), radius, color, -1)
    cv2.putText(frame, "CHOREO", (70, 144), cv2.FONT_HERSHEY_SIMPLEX, 1.85, CYAN, 4, cv2.LINE_AA)
    draw_text(frame, "Language instruction to continuous humanoid execution", 74, 207,
              scale=0.8, color=WHITE, thickness=2, width=900)
    draw_text(frame, "A recorded Unitree G1 MuJoCo sequence", 74, 264, scale=0.54, color=MUTED)
    rounded(frame, 74, 324, 1206, 455, PANEL, 18, (62, 78, 100))
    draw_text(frame, "INPUT INSTRUCTION", 100, 360, scale=0.42, color=CYAN)
    draw_text(frame, prompt, 100, 397, scale=0.57, color=WHITE, width=1040, gap=31)
    draw_text(frame, "Frozen ontology prompt plan | Frozen GMT tracker | No test-time updates",
              76, 600, scale=0.48, color=MUTED)
    draw_text(frame, "This recorded visualizer does not issue a live LLM call.",
              76, 635, scale=0.39, color=(146, 162, 181))
    return frame


def planner_frame(prompt, elapsed):
    frame = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
    header(frame, "INSTRUCTION -> ACTION DECOMPOSITION", "FROZEN PROMPT PLAN")
    rounded(frame, 34, 91, 1246, 190, PANEL, 16, (62, 78, 100))
    draw_text(frame, "INPUT", 58, 124, scale=0.40, color=CYAN)
    draw_text(frame, prompt, 58, 158, scale=0.49, color=WHITE, width=1140, gap=26)
    draw_text(frame, "TaskPlanAgent output: 8 ordered action IDs; gold labels are evaluator-only.",
              38, 232, scale=0.43, color=MUTED)
    visible = min(8, int(elapsed / 0.78) + 1)
    for index, (title, detail) in enumerate(PLAN, 1):
        plan_card(frame, index, title, detail, 46 + (0 if index <= 4 else 600),
                  267 + ((index - 1) % 4) * 92, active=index == visible, complete=index < visible)
    rounded(frame, 38, 650, 1242, 692, (35, 54, 69), 12)
    draw_text(frame, "Runtime: resolve immutable SkillMotion assets -> plan adaptive transitions -> execute with frozen GMT.",
              58, 678, scale=0.42, color=MUTED)
    return frame


def execution_frame(source_frame):
    frame = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
    header(frame, "PLAN -> REAL G1 EXECUTION", "2X PLAYBACK | ORIGINAL FRAMES")
    # Bottom-right CHOREO cell of the source 3x2 comparison video.
    crop = source_frame[395:720, 852:1280]
    if crop.size == 0:
        crop = np.full((325, 428, 3), 0, dtype=np.uint8)
    live = cv2.resize(crop, (740, 562), interpolation=cv2.INTER_CUBIC)
    rounded(frame, 30, 89, 790, 683, (9, 13, 20), 16, (65, 91, 113))
    frame[104:666, 40:780] = live
    cv2.rectangle(frame, (40, 104), (272, 136), (28, 47, 61), -1)
    draw_text(frame, "REAL CHOREO EXECUTION", 52, 127, scale=0.39, color=WHITE)
    draw_text(frame, "Unitree G1 MuJoCo | frozen GMT", 52, 660, scale=0.38, color=MUTED)
    cv2.putText(frame, "ACTION PLAN", (824, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.59, CYAN, 1, cv2.LINE_AA)
    draw_text(frame, "Logged result: 8/8 actions | 7/7 transitions | no fall",
              824, 145, scale=0.36, color=GREEN, width=414, gap=20)
    for index, (title, detail) in enumerate(PLAN, 1):
        plan_card(frame, index, title, detail, 814, 177 + (index - 1) * 57, complete=True, compact=True)
    draw_text(frame, "Sequence status: PASS", 824, 666, scale=0.42, color=GREEN)
    return frame


def outro_frame():
    frame = np.full((HEIGHT, WIDTH, 3), BG, dtype=np.uint8)
    header(frame, "EXECUTION COMPLETE", "RECORDED SINGLE-SEQUENCE VISUALIZATION")
    for x, number, label in ((86, "8 / 8", "requested actions completed"),
                             (488, "7 / 7", "adaptive transitions completed"),
                             (970, "0", "persistent falls")):
        cv2.putText(frame, number, (x, 198), cv2.FONT_HERSHEY_SIMPLEX, 2.0, GREEN, 4, cv2.LINE_AA)
        draw_text(frame, label, x, 240, scale=0.6, color=WHITE)
    rounded(frame, 80, 320, 1200, 500, PANEL, 18, (62, 78, 100))
    draw_text(frame, "Evidence chain", 112, 366, scale=0.57, color=CYAN)
    draw_text(frame, "input instruction -> frozen action plan -> resolved SkillMotion assets",
              112, 410, scale=0.55, color=WHITE)
    draw_text(frame, "-> adaptive transitions -> frozen GMT tracker -> Unitree G1 MuJoCo",
              112, 451, scale=0.55, color=WHITE)
    draw_text(frame, "Source sequence: sequence_8_013_v0 | Tracker: gmt_g1 | test-time gradient updates: 0",
              84, 610, scale=0.42, color=MUTED)
    draw_text(frame, "Presentation video only; not a new experiment or a claim of live-LLM evaluation.",
              84, 647, scale=0.38, color=(146, 162, 181))
    return frame


def build(source: Path, manifest_path: Path, output: Path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    record = manifest["methods"]["choreo"]["record"]
    assert record["sequence_success"] and not record["fall"]
    assert len(record["executed_action_ids"]) == 8
    assert len(record["boundaries"]) == 7 and all(item["switch_success"] for item in record["boundaries"])
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = output.with_name(f"{output.stem}.staging.mp4")
    provenance = output.with_name(f"{output.stem}.provenance.json")
    for path in (staging, output, provenance):
        path.unlink(missing_ok=True)

    capture = cv2.VideoCapture(str(source))
    if not capture.isOpened():
        raise RuntimeError(f"cannot decode source video: {source}")
    source_fps = capture.get(cv2.CAP_PROP_FPS) or 30.0
    source_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    execution_frames = int(np.ceil((source_frames / source_fps) / PLAYBACK_SPEED * FPS))
    writer = cv2.VideoWriter(str(staging), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():
        raise RuntimeError(f"cannot create staging video: {staging}")
    try:
        intro = intro_frame(record["prompt"])
        for _ in range(round(INTRO_SECONDS * FPS)):
            writer.write(intro)
        for index in range(round(PLAN_SECONDS * FPS)):
            writer.write(planner_frame(record["prompt"], index / FPS))
        next_source_index, last_source = -1, None
        for index in range(execution_frames):
            target = min(source_frames - 1, int(index * PLAYBACK_SPEED * source_fps / FPS))
            while next_source_index < target:
                ok, decoded = capture.read()
                if not ok:
                    break
                last_source, next_source_index = decoded, next_source_index + 1
            if last_source is None:
                last_source = np.full((720, 1280, 3), 0, dtype=np.uint8)
            writer.write(execution_frame(last_source))
        outro = outro_frame()
        for _ in range(round(OUTRO_SECONDS * FPS)):
            writer.write(outro)
    finally:
        writer.release()
        capture.release()

    subprocess.run([
        "ffmpeg", "-y", "-v", "error", "-i", str(staging), "-f", "lavfi",
        "-i", "anullsrc=channel_layout=stereo:sample_rate=48000", "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-profile:v", "high", "-level:v", "4.0", "-preset", "medium", "-crf", "20",
        "-pix_fmt", "yuv420p", "-tag:v", "avc1", "-c:a", "aac", "-b:a", "96k", "-shortest",
        "-movflags", "+faststart", str(output),
    ], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(output), "-f", "null", "-"], check=True)
    staging.unlink(missing_ok=True)
    probe = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration,size:stream=codec_name,profile,width,height,r_frame_rate,pix_fmt", "-of", "json", str(output),
    ], text=True))
    provenance.write_text(json.dumps({
        "deliverable": str(output), "sha256": sha256(output),
        "source_video": str(source), "source_sha256": sha256(source),
        "source_manifest": str(manifest_path), "source_manifest_sha256": sha256(manifest_path),
        "source_task_id": record["task_id"], "source_prompt": record["prompt"], "source_trial_key": record["trial_key"],
        "source_sequence_success": record["sequence_success"], "source_action_count": len(record["executed_action_ids"]),
        "source_switch_count": len(record["boundaries"]), "source_fall": record["fall"],
        "source_tracker_ids": record["selected_tracker_ids"], "source_live_planner_calls": record["live_planner_calls"],
        "source_test_time_gradient_updates": record["test_time_gradient_updates"],
        "presentation": {
            "uses_new_rollout": False,
            "execution_footage": "crop of the CHOREO panel in the original recorded comparison video",
            "playback_speed": PLAYBACK_SPEED,
            "note": "The video identifies the plan as frozen; it makes no live-LLM claim.",
        },
        "ffprobe": probe,
    }, indent=2) + "\n", encoding="utf-8")
    return output, provenance, probe


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    video, provenance, probe = build(args.source, args.manifest, args.output)
    print(json.dumps({"video": str(video), "provenance": str(provenance), "ffprobe": probe}, indent=2))


if __name__ == "__main__":
    main()
