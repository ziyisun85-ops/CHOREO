"""Render a 3-panel video: left info column | reference trajectory | tracker.

Layout (1520 x 480):
  [ left 320px : instruction + decomposed action list ]
  [ middle 600px : reference trajectory (SkillMotion) ]
  [ right 600px : tracker execution (GMT) ]

The left column highlights the action currently being executed. Segments
are concatenated in execution order. Requires runs with
``runtime.save_reference_frames: true`` and ``--record``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
FPS = 30.0
LEFT_W, PANEL_W, HEIGHT = 320, 600, 480
TOTAL_W = LEFT_W + PANEL_W * 2
FONT = cv2.FONT_HERSHEY_SIMPLEX

ACTION_LABELS = {
    "raise_right_hand_fast": "WAVE",
    "diffusion_wave_right_hand": "WAVE",
    "diffusion_mdm_wave_right_hand": "WAVE",
    "rl_horse_squat": "HORSE SQUAT",
    "rl_turn_right_45": "TURN RIGHT",
    "rl_turn_right": "TURN RIGHT",
    "rl_turn_left": "TURN LEFT",
    "turn_left_crouched": "TURN LEFT",
    "kick_leg": "KICK",
    "kick_walk": "KICK WALK",
    "dance": "DANCE",
    "dance_waltz": "WALTZ",
    "rl_walk_forward": "WALK FORWARD",
    "walk_forward": "WALK FORWARD",
    "walk_forward_short": "WALK FORWARD",
    "rl_walk_backward": "WALK BACKWARD",
    "stand_ready": "STAND",
    "stand_idle": "STAND",
    "stable_stand_bridge": "WALK FORWARD",
    "rl_stabilize_stand": "STABILIZE",
    "crouch_down": "CROUCH",
    "jolt_then_stand_tall": "JOLT",
    "bend_forward_hands_between_legs": "BEND FORWARD",
    "raise_arms_then_lean_forward": "BOW",
    "d7_-_walk_to_bow_stageii": "BOW",
    "d8_-_bow_to_ready_stageii": "BOW",
    "raise_both_arms": "RAISE ARMS",
    "spread_both_arms": "SPREAD ARMS",
    "step_forward_once": "STEP",
    "0028_jumping1_stageii": "JUMP",
    "0025_jumping2_stageii": "JUMP",
    "0021_jumping2_stageii": "JUMP",
    "0027_jumping1_stageii": "JUMP",
    "lafan1_g1_sem_1000_jumps1_subject1_000044_000155": "JUMP",
}


def _label(action_id: str) -> str:
    return ACTION_LABELS.get(action_id, action_id.replace("_", " ").upper())


class _ReferenceRenderer:
    def __init__(self, model_path: Path) -> None:
        import mujoco

        self._mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.renderer = mujoco.Renderer(self.model, height=HEIGHT, width=PANEL_W)
        self.camera = mujoco.MjvCamera()
        self.camera.distance = 3.5
        self.camera.elevation = -15
        self.camera.azimuth = 90

    def render(self, root_pos, root_rot_xyzw, dof_pos) -> np.ndarray:
        x, y, z, w = (float(v) for v in root_rot_xyzw)
        self.data.qpos[:3] = root_pos
        self.data.qpos[3:7] = [w, x, y, z]
        n = int(dof_pos.shape[0])
        self.data.qpos[7:7 + n] = dof_pos
        self._mujoco.mj_kinematics(self.model, self.data)
        self.camera.lookat[:] = self.data.qpos[:3]
        self.renderer.update_scene(self.data, self.camera)
        return self.renderer.render().copy()

    def close(self) -> None:
        self.renderer.close()


def _video_frames(path: Path) -> Iterator[np.ndarray]:
    capture = cv2.VideoCapture(str(path))
    if capture.isOpened():
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
        capture.release()


def _frame_count(path: Path) -> int:
    return sum(1 for _ in _video_frames(path))


def _model_path(run_dir: Path) -> Path:
    import yaml

    resolved = yaml.safe_load((run_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    raw = Path(str(resolved["gmt"]["model_path"]))
    return raw if raw.is_absolute() else REPO_ROOT / raw


def _wrap(text: str, max_chars: int) -> list[str]:
    words = str(text).split()
    lines, current = [], ""
    for word in words:
        if len(current) + len(word) + 1 > max_chars:
            if current:
                lines.append(current)
            current = word
        else:
            current = (current + " " + word).strip()
    if current:
        lines.append(current)
    return lines or [""]


def _draw_left_column(instruction: str, actions: list[str], current_index: int) -> np.ndarray:
    canvas = np.full((HEIGHT, LEFT_W, 3), (15, 20, 32), dtype=np.uint8)
    cv2.rectangle(canvas, (0, 0), (LEFT_W, 4), (91, 210, 255), -1)
    y = 28
    cv2.putText(canvas, "CHOREO", (20, y), FONT, 0.7, (91, 210, 255), 2, cv2.LINE_AA)
    y += 22
    cv2.putText(canvas, "Language -> Action", (20, y), FONT, 0.35, (138, 148, 168), 1, cv2.LINE_AA)
    y += 26
    cv2.putText(canvas, "INSTRUCTION", (20, y), FONT, 0.4, (91, 210, 255), 1, cv2.LINE_AA)
    y += 22
    for line in _wrap(instruction, 34):
        cv2.putText(canvas, line, (20, y), FONT, 0.42, (214, 219, 229), 1, cv2.LINE_AA)
        y += 20
    y += 12
    cv2.line(canvas, (20, y), (LEFT_W - 20, y), (42, 51, 76), 1)
    y += 18
    cv2.putText(canvas, "DECOMPOSED ACTIONS", (20, y), FONT, 0.4, (91, 210, 255), 1, cv2.LINE_AA)
    y += 26
    for i, action_id in enumerate(actions):
        label = f"{i + 1}. {_label(action_id)}"
        active = i == current_index
        if active:
            cv2.rectangle(canvas, (16, y - 16), (LEFT_W - 16, y + 6), (40, 60, 90), -1)
            cv2.rectangle(canvas, (16, y - 16), (20, y + 6), (91, 210, 255), -1)
            color = (255, 255, 255)
        else:
            color = (170, 180, 200)
        cv2.putText(canvas, label, (28, y), FONT, 0.48, color, 1, cv2.LINE_AA)
        y += 30
    return canvas


def _panel_label(frame: np.ndarray, text: str, x: int) -> None:
    cv2.putText(frame, text, (x + 12, 28), FONT, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.rectangle(frame, (x, 0), (x + 4, HEIGHT), (60, 70, 90), -1)


def render_three_panel(
    run_dir: Path,
    instruction: str,
    actions: list[str],
    output_path: Path | None = None,
) -> Path:
    run_dir = Path(run_dir)
    summary = json.loads((run_dir / "demo_summary.json").read_text(encoding="utf-8"))

    segments = []
    for segment in summary.get("segments", []):
        video = segment.get("video_path")
        if not video:
            continue
        npz = Path(video).parent / "reference_frames.npz"
        if npz.is_file() and Path(video).is_file():
            segments.append((segment, Path(video), npz))
    if not segments:
        raise RuntimeError(
            "no recorded segments with reference_frames.npz found; "
            "rerun with runtime.save_reference_frames: true and --record"
        )

    output_path = Path(output_path) if output_path else run_dir / "three_panel.mp4"
    if output_path.exists():
        output_path.unlink()
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (TOTAL_W, HEIGHT),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not create video: {output_path}")

    renderer = _ReferenceRenderer(_model_path(run_dir))
    # occurrence-aware highlight: duplicate action_ids (e.g. walk ... walk)
    # advance a cursor per skill segment so the second walk highlights item 3.
    occurrence_cursor: dict[str, int] = {}
    try:
        for segment, video_path, npz_path in segments:
            reference = np.load(npz_path)
            root_pos = reference["root_pos"]
            root_rot = reference["root_rot"]
            dof_pos = reference["dof_pos"]
            n_video = _frame_count(video_path)
            if n_video == 0:
                continue
            indices = np.linspace(0, len(root_pos) - 1, n_video).round().astype(int)
            action_id = str(segment.get("action_id") or "")
            if action_id and action_id in actions:
                start = occurrence_cursor.get(action_id, 0)
                current_index = (
                    actions.index(action_id, start)
                    if action_id in actions[start:]
                    else actions.index(action_id)
                )
                if segment.get("segment_type") == "skill":
                    occurrence_cursor[action_id] = current_index + 1
            else:
                current_index = -1
            for frame, ref_index in zip(_video_frames(video_path), indices):
                if frame.shape[:2] != (HEIGHT, PANEL_W):
                    frame = cv2.resize(frame, (PANEL_W, HEIGHT))
                left = _draw_left_column(instruction, actions, current_index)
                middle = renderer.render(
                    root_pos[ref_index], root_rot[ref_index], dof_pos[ref_index]
                )
                combined = np.concatenate([left, middle[:, :, ::-1], frame], axis=1)
                _panel_label(combined, "REFERENCE", LEFT_W)
                _panel_label(combined, "TRACKER", LEFT_W + PANEL_W)
                writer.write(combined)
    finally:
        renderer.close()
        writer.release()
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--instruction", required=True, help="original natural-language instruction")
    parser.add_argument("--actions", nargs="+", required=True, help="decomposed action_id sequence")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    out = render_three_panel(args.run_dir, args.instruction, args.actions, args.output)
    print(out.resolve())


if __name__ == "__main__":
    main()
