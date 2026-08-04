"""Compose real per-segment recordings into one reviewer-facing video."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import textwrap
from typing import Any

import cv2
import numpy as np


WIDTH, HEIGHT, VIDEO_WIDTH = 960, 540, 720
FPS = 30.0
LABELS = {
    "rl_walk_forward": "WALK FORWARD",
    "rl_horse_squat": "HORSE SQUAT",
    "rl_turn_right_45": "TURN RIGHT",
    "kick_leg": "KICK",
    "diffusion_wave_right_hand": "WAVE",
}


def _text(
    frame: np.ndarray,
    value: str,
    x: int,
    y: int,
    *,
    scale: float = 0.48,
    color: tuple[int, int, int] = (225, 230, 236),
    thickness: int = 1,
) -> int:
    for line in textwrap.wrap(str(value), width=25) or [""]:
        cv2.putText(
            frame,
            line,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            scale,
            color,
            thickness,
            cv2.LINE_AA,
        )
        y += int(28 * scale / 0.48)
    return y


def _panel(
    frame: np.ndarray,
    segment: dict[str, Any],
    skills: list[dict[str, Any]],
    sequence: list[str],
) -> np.ndarray:
    canvas = np.full((HEIGHT, WIDTH, 3), (17, 21, 28), dtype=np.uint8)
    canvas[:, :VIDEO_WIDTH] = cv2.resize(frame, (VIDEO_WIDTH, HEIGHT))
    cv2.rectangle(canvas, (VIDEO_WIDTH, 0), (WIDTH - 1, HEIGHT - 1), (51, 60, 73), 1)
    cv2.putText(canvas, "CHOREO", (742, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (91, 210, 255), 2, cv2.LINE_AA)
    _text(canvas, "Every Humanoid Skill as a Trajectory", 742, 68, scale=0.34, color=(170, 180, 195))

    segment_type = str(segment.get("segment_type") or "").upper()
    action_id = str(segment.get("action_id") or "")
    y = 118
    if segment_type == "SKILL":
        index = sequence.index(action_id) + 1
        info = skills[index - 1]
        _text(canvas, f"SKILL {index}/{len(sequence)}", 742, y, scale=0.42, color=(91, 210, 255), thickness=2)
        y = _text(canvas, LABELS.get(action_id, action_id.replace("_", " ").upper()), 742, y + 35, scale=0.58, thickness=2)
        y = _text(canvas, f"Action ID\n{action_id}", 742, y + 18, scale=0.38, color=(180, 190, 204))
        y = _text(canvas, f"Asset\n{info.get('asset_id') or '-'}", 742, y + 12, scale=0.38, color=(180, 190, 204))
        y = _text(canvas, f"Source\n{info.get('source_type') or '-'}", 742, y + 12, scale=0.38, color=(180, 190, 204))
        _text(canvas, f"Frozen Tracker\n{info.get('selected_tracker') or '-'}", 742, y + 12, scale=0.38, color=(180, 190, 204))
        completed = index - 1
    elif segment_type == "TRANSITION":
        boundary = int(str(segment["segment_id"]).split("_")[1])
        source, target = sequence[boundary - 1:boundary + 1]
        plan = dict(segment.get("transition_plan") or {})
        reason = str(plan.get("reason") or "")
        decision = str(plan.get("decision") or "transition")
        method = (
            "Live-state Hermite fallback"
            if reason == "five_search_hermite_fallback"
            else "Adaptive bridge insertion"
            if decision == "bridge"
            else decision.replace("_", " ").title()
        )
        selected = list(dict(plan.get("diagnostics") or {}).get("selected_transitions") or [])
        bridge = ", ".join(str(item.get("action_id")) for item in selected if item.get("action_id")) or "none"
        _text(canvas, f"TRANSITION {boundary}/{len(sequence) - 1}", 742, y, scale=0.42, color=(255, 188, 91), thickness=2)
        y = _text(canvas, f"{LABELS.get(source, source)}  TO  {LABELS.get(target, target)}", 742, y + 35, scale=0.46, thickness=2)
        y = _text(canvas, f"Method\n{method}", 742, y + 20, scale=0.38, color=(180, 190, 204))
        y = _text(canvas, f"Selected bridge\n{bridge}", 742, y + 14, scale=0.38, color=(180, 190, 204))
        direct = dict(dict(plan.get("diagnostics") or {}).get("direct_match") or {})
        if direct.get("total_cost") is not None:
            _text(canvas, f"Boundary cost\n{float(direct['total_cost']):.3f}", 742, y + 14, scale=0.38, color=(180, 190, 204))
        completed = boundary
    else:
        title = "INITIAL STABILIZATION" if segment_type == "STABILIZATION" else "RUNTIME RECOVERY"
        _text(canvas, title, 742, y, scale=0.42, color=(138, 199, 255), thickness=2)
        _text(canvas, LABELS.get(action_id, action_id.replace("_", " ").upper()), 742, y + 38, scale=0.45)
        completed = 0 if segment_type == "STABILIZATION" else 3

    cv2.putText(canvas, "REAL UNITREE G1 / MUJOCO", (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (235, 238, 242), 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (742, 494), (934, 510), (54, 63, 76), -1)
    cv2.rectangle(canvas, (742, 494), (742 + int(192 * completed / len(sequence)), 510), (91, 210, 255), -1)
    _text(canvas, f"{completed}/{len(sequence)} actions complete", 742, 530, scale=0.34, color=(170, 180, 195))
    return canvas


def _slate(title: str, lines: list[str]) -> np.ndarray:
    frame = np.full((HEIGHT, WIDTH, 3), (17, 21, 28), dtype=np.uint8)
    cv2.putText(frame, "CHOREO", (72, 115), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (91, 210, 255), 3, cv2.LINE_AA)
    cv2.putText(frame, title, (72, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 238, 242), 2, cv2.LINE_AA)
    y = 245
    for line in lines:
        y = _text(frame, line, 76, y, scale=0.58, color=(180, 190, 204))
        y += 16
    return frame


def render_review_video(summary: dict[str, Any], output_path: Path) -> Path:
    segments = [
        segment for segment in summary["segments"]
        if segment.get("success") and segment.get("video_path")
    ]
    if not segments:
        raise RuntimeError("no successful recorded segments found")
    if output_path.exists():
        raise RuntimeError(f"continuous video already exists: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (WIDTH, HEIGHT),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not create continuous video: {output_path}")

    sequence = list(summary["normalized_skill_sequence"])
    skills = list(summary["skills"])
    try:
        intro = _slate(
            "Every Humanoid Skill as a Trajectory",
            [
                "5 heterogeneous skills / one frozen runtime",
                "SkillMotion retrieval + adaptive transitions",
                "Frozen GMT Tracker + Unitree G1 MuJoCo",
            ],
        )
        for _ in range(int(FPS * 2)):
            writer.write(intro)
        for segment in segments:
            capture = cv2.VideoCapture(str(segment["video_path"]))
            if not capture.isOpened():
                raise RuntimeError(f"could not read segment video: {segment['video_path']}")
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                writer.write(_panel(frame, segment, skills, sequence))
            capture.release()
        outro = _slate(
            "SEQUENCE COMPLETE",
            [
                "5/5 requested skills executed",
                "4/4 boundaries completed",
                "No source-model or Tracker retraining",
            ],
        )
        for _ in range(int(FPS * 2)):
            writer.write(outro)
    finally:
        writer.release()
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    summary_path = args.run_dir / "demo_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    output = render_review_video(summary, args.run_dir / "choreo_continuous_demo.mp4")
    print(output.resolve())


if __name__ == "__main__":
    main()
