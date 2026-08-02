"""Compose a side-by-side Reference | Tracker video from a recorded run.

Reads each segment's ``reference_frames.npz`` (requires
``runtime.save_reference_frames: true``) and its recorded ``execution.mp4``,
re-renders the reference trajectory offscreen, resampled to the tracker
frame count so both views stay in sync.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterator

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
FPS = 30.0
WIDTH, HEIGHT = 640, 480
FONT = cv2.FONT_HERSHEY_SIMPLEX


class _ReferenceRenderer:
    def __init__(self, model_path: Path) -> None:
        import mujoco

        self._mujoco = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        if self.model.nkey > 0:
            mujoco.mj_resetDataKeyframe(self.model, self.data, 0)
        self.renderer = mujoco.Renderer(self.model, height=HEIGHT, width=WIDTH)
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


def _segment_label(segment: dict[str, Any]) -> str:
    segment_type = str(segment.get("segment_type") or "segment").upper()
    action_id = str(segment.get("action_id") or "").replace("_", " ").upper()
    return f"{segment_type}  {action_id}".strip()


def _model_path(run_dir: Path) -> Path:
    import yaml

    resolved = yaml.safe_load((run_dir / "resolved_config.yaml").read_text(encoding="utf-8"))
    raw = Path(str(resolved["gmt"]["model_path"]))
    return raw if raw.is_absolute() else REPO_ROOT / raw


def render_split_screen(run_dir: Path, output_path: Path | None = None) -> Path:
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

    output_path = Path(output_path) or run_dir / "split_screen.mp4"
    if output_path.exists():
        output_path.unlink()
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (WIDTH * 2, HEIGHT),
    )
    if not writer.isOpened():
        raise RuntimeError(f"could not create split-screen video: {output_path}")

    renderer = _ReferenceRenderer(_model_path(run_dir))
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
            label = _segment_label(segment)
            for frame, ref_index in zip(_video_frames(video_path), indices):
                if frame.shape[:2] != (HEIGHT, WIDTH):
                    frame = cv2.resize(frame, (WIDTH, HEIGHT))
                left = renderer.render(root_pos[ref_index], root_rot[ref_index], dof_pos[ref_index])
                combined = np.concatenate([left[:, :, ::-1], frame], axis=1)
                cv2.putText(combined, "Reference", (10, 30), FONT, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(combined, "Tracker", (WIDTH + 10, 30), FONT, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                cv2.putText(combined, label, (10, HEIGHT - 15), FONT, 0.7, (255, 255, 0), 2, cv2.LINE_AA)
                writer.write(combined)
    finally:
        renderer.close()
        writer.release()
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args()
    output = render_split_screen(args.run_dir)
    print(output.resolve())


if __name__ == "__main__":
    main()
