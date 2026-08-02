"""Render the tracker comparison matrix video.

Composes one 1920x1080 MP4 with:
  - Left narrow column (22%): instruction + LLM decomposition with highlight
  - Right area (78%): matrix of Reference + per-tracker tracking results

All cells are synchronized by resampling to the longest duration.
GMT uses its recorded execution.mp4; external trackers are rendered
offscreen from trajectory.npz; the reference is rendered from
reference_frames.npz.

Usage:
  python scripts/demo/render_tracker_matrix.py
"""
from __future__ import annotations

import json
import gc
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

MATRIX_DIR = Path("outputs/tracker_matrix")
OUTPUT_VIDEO = MATRIX_DIR / "tracker_comparison_matrix.mp4"

# 23-DOF G1 model — same as GMT runner, unifies floor/scene across all cells
ROBOT_MODEL = "assets/robots/g1/g1.xml"

WIDTH, HEIGHT = 1920, 1080
FPS = 30
LEFT_W = int(WIDTH * 0.22)
RIGHT_W = WIDTH - LEFT_W

# Colors
BG = (245, 246, 248)
TEXT_DARK = (30, 34, 42)
TEXT_DIM = (140, 148, 160)
TEXT_GRAY = (190, 196, 206)
ACCENT = (0, 158, 184)
PANEL_BG = (255, 255, 255)
FAIL_RED = (200, 60, 60)

# Slimmed comparison: only the two failed trackers are shown as cells
# (Reference Trajectory + these + CHOREO SELECTED TRACKER -> 2x2 layout).
TRACKER_INCLUDE = ["opentrack_g1", "hact_g1"]

ACTION_LABELS = [
    "Walk Forward", "Horse Squat", "Turn Right", "Wave",
    "Turn Left", "Kick", "Bow", "Stand",
]
INSTRUCTION = (
    "Walk forward, perform a horse squat, turn to the right, wave your hand, "
    "turn to the left, perform a kick, bow, and then return to a standing pose."
)


class TrajectoryRenderer:
    # g1.xml offscreen framebuffer is 640x480; render within that and
    # resize up to the requested cell size.
    MAX_W, MAX_H = 640, 480

    def __init__(self, model_path: str, width: int, height: int):
        import mujoco
        self.model = mujoco.MjModel.from_xml_path(str(REPO_ROOT / model_path))
        self.data = mujoco.MjData(self.model)
        self.render_w = min(width, self.MAX_W)
        self.render_h = min(height, self.MAX_H)
        self.renderer = mujoco.Renderer(self.model, self.render_h, self.render_w)
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.model, self.cam)
        self.cam.distance = 3.5
        self.cam.elevation = -15
        self.cam.azimuth = 90
        self.cam.lookat = [0.0, 0.0, 0.8]
        self.width = width
        self.height = height
        import numpy as np
        self._np = np

    def render_frame(self, qpos):
        import mujoco
        np = self._np
        qpos = np.asarray(qpos, dtype=np.float64)
        nq = self.model.nq
        if len(qpos) < nq:
            full = np.zeros(nq, dtype=np.float64)
            full[:len(qpos)] = qpos
            qpos = full
        self.data.qpos[:nq] = qpos[:nq]
        mujoco.mj_forward(self.model, self.data)
        self.cam.lookat[:] = self.data.qpos[:3]
        self.renderer.update_scene(self.data, self.cam)
        frame = self.renderer.render().copy()
        if (self.render_w, self.render_h) != (self.width, self.height):
            import cv2
            frame = cv2.resize(frame, (self.width, self.height))
        return frame

    def render_trajectory(self, qpos_array, target_frames):
        import numpy as np
        n = len(qpos_array)
        if n == 0:
            return [self._blank() for _ in range(target_frames)]
        if n == 1:
            return [self.render_frame(qpos_array[0])] * target_frames
        frames = []
        for i in range(target_frames):
            t = i / (target_frames - 1) * (n - 1)
            lo = int(t)
            hi = min(lo + 1, n - 1)
            frac = t - lo
            interp = qpos_array[lo] * (1 - frac) + qpos_array[hi] * frac
            frames.append(self.render_frame(interp))
        return frames

    def _blank(self):
        import numpy as np
        return np.full((self.height, self.width, 3), 200, dtype=np.uint8)

    def close(self):
        self.renderer.close()


def _load_reference_qpos(npz_path: Path):
    import numpy as np
    with np.load(npz_path) as data:
        root_pos = data["root_pos"]
        root_rot = data["root_rot"]
        dof_pos = data["dof_pos"]
    frames = []
    for i in range(len(root_pos)):
        xyzw = root_rot[i]
        wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float32)
        qpos = np.concatenate([root_pos[i], wxyz, dof_pos[i]]).astype(np.float32)
        frames.append(qpos)
    return np.array(frames, dtype=np.float32)


def _load_trajectory_qpos(npz_path: Path):
    import numpy as np
    from execution_runtime.tracker.external import collapse_g1_29_to_23
    with np.load(npz_path) as data:
        raw = data["qpos"].astype(np.float32)
    frames = []
    for i in range(len(raw)):
        root_pos = raw[i, :3]
        wxyz = raw[i, 3:7].copy()  # MuJoCo native: already wxyz
        dof29 = raw[i, 7:36]
        dof23 = collapse_g1_29_to_23(dof29)
        qpos = np.concatenate([root_pos, wxyz, dof23]).astype(np.float32)
        frames.append(qpos)
    return np.array(frames, dtype=np.float32)


def _read_video_frames(video_path: Path):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def _read_video_frames_resized(video_path: Path, w: int, h: int):
    import cv2
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if frame.shape[:2] != (h, w):
            frame = cv2.resize(frame, (w, h))
        frames.append(frame)
    cap.release()
    return frames


def _interp_qpos(qpos_array, target_frames):
    import numpy as np
    n = len(qpos_array)
    if n == 0:
        return np.zeros((target_frames, qpos_array.shape[-1] if qpos_array.ndim > 1 else 1), dtype=np.float32)
    if n == 1:
        return np.tile(qpos_array[0], (target_frames, 1)).astype(np.float32)
    # Ensure quaternion continuity (indices 3:7 are wxyz)
    q = qpos_array.copy()
    for i in range(1, n):
        if np.dot(q[i, 3:7], q[i - 1, 3:7]) < 0:
            q[i, 3:7] = -q[i, 3:7]
    indices = np.linspace(0, n - 1, target_frames)
    lo = np.floor(indices).astype(int)
    hi = np.minimum(lo + 1, n - 1)
    frac = (indices - lo).astype(np.float32)[:, None]
    return (q[lo] * (1 - frac) + q[hi] * frac).astype(np.float32)


def _resample_video_frames(frames, target_frames):
    import numpy as np
    n = len(frames)
    if n == 0:
        return [np.zeros_like(frames) if isinstance(frames, np.ndarray) else None]
    if n == target_frames:
        return frames
    indices = np.linspace(0, n - 1, target_frames).astype(int)
    return [frames[i] for i in indices]


def _draw_text_on_np(canvas, text, x, y, color, font_size=22):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    img = Image.fromarray(canvas)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arialbd.ttf", font_size)
    except Exception:
        font = ImageFont.load_default()
    draw.text((x, y), text, fill=tuple(color), font=font)
    np.copyto(canvas, np.array(img))


def _draw_all_titles(right_area, cell_titles, cell_w, cell_h, cols):
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    img = Image.fromarray(right_area)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arialbd.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    for title, failed, cell_idx in cell_titles:
        row = cell_idx // cols
        col = cell_idx % cols
        x0 = col * cell_w
        y0 = row * cell_h
        draw.text((x0 + 12, y0 + 7), title, fill=TEXT_DARK, font=font)
    np.copyto(right_area, np.array(img))


def _wrap_text(text, font, max_width, draw):
    words = text.split()
    lines = []
    current = ""
    for word in words:
        test = (current + " " + word).strip()
        w = draw.textlength(test, font=font)
        if w > max_width and current:
            lines.append(current)
            current = word
        else:
            current = test
    if current:
        lines.append(current)
    return lines


def _draw_left_column(current_action: int, n_actions: int):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (LEFT_W, HEIGHT), PANEL_BG)
    draw = ImageDraw.Draw(img)
    try:
        font_title = ImageFont.truetype("arialbd.ttf", 26)
        font_body = ImageFont.truetype("arial.ttf", 18)
        font_action = ImageFont.truetype("arial.ttf", 20)
        font_action_bold = ImageFont.truetype("arialbd.ttf", 22)
    except Exception:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()
        font_action = ImageFont.load_default()
        font_action_bold = ImageFont.load_default()

    margin = 28
    y = 30

    draw.text((margin, y), "Instruction", fill=ACCENT, font=font_title)
    y += 40
    inst_lines = _wrap_text(INSTRUCTION, font_body, LEFT_W - 2 * margin, draw)
    for line in inst_lines:
        draw.text((margin, y), line, fill=TEXT_DARK, font=font_body)
        y += 26
    y += 20

    draw.text((margin, y), "LLM Decomposition", fill=ACCENT, font=font_title)
    y += 42

    for i in range(n_actions):
        label = ACTION_LABELS[i]
        num = f"{i + 1}."
        if i < current_action:
            color = TEXT_DIM
            font = font_action
        elif i == current_action:
            color = ACCENT
            font = font_action_bold
        else:
            color = TEXT_GRAY
            font = font_action
        draw.text((margin, y), num, fill=color, font=font)
        draw.text((margin + 36, y), label, fill=color, font=font)
        y += 34
        if i == current_action:
            draw.rectangle(
                [margin - 8, y - 30, LEFT_W - margin + 8, y - 4],
                outline=ACCENT, width=2,
            )

    return img


def _add_cell_title(rgb_frame, title, width, failed=False):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.fromarray(rgb_frame)
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arialbd.ttf", 22)
    except Exception:
        font = ImageFont.load_default()
    bar_h = 38
    draw.rectangle([0, 0, width, bar_h], fill=(250, 251, 253))
    draw.text((12, 7), title, fill=TEXT_DARK, font=font)
    return img


def _collect_tracker_data(summary):
    trackers = summary.get("trackers", [])
    result = []
    for t in trackers:
        tid = t["tracker_id"]
        display = t["tracker_display"]
        segs = {}
        for s in t["segments"]:
            segs[s["index"]] = {
                "label": s["label"],
                "success": s["success"],
                "segment_dir": s["segment_dir"],
                "video_path": s["video_path"],
            }
        result.append({"id": tid, "display": display, "segments": segs})
    return result


def main():
    import cv2
    import numpy as np
    from PIL import Image

    summary_path = MATRIX_DIR / "matrix_summary.json"
    if not summary_path.exists():
        print("matrix_summary.json not found. Run scripts/demo/run_tracker_matrix.py first.")
        sys.exit(1)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    trackers = _collect_tracker_data(summary)
    # CHOREO reuses the GMT tracker footage regardless of the cell filter.
    choreo_tracker = next((t for t in trackers if t["id"] == "gmt_g1"), None)
    if TRACKER_INCLUDE:
        trackers = [t for t in trackers if t["id"] in TRACKER_INCLUDE]
        missing = [tid for tid in TRACKER_INCLUDE if tid not in {t["id"] for t in trackers}]
        if missing:
            print(f"WARNING: tracker(s) not in summary: {missing}")

    n_trackers = len(trackers)
    # Add CHOREO selection cell (CHOREO uses GMT as its tracker)
    n_cells = 1 + n_trackers + (1 if choreo_tracker else 0)  # reference + trackers + CHOREO
    if n_cells <= 2:
        cols, rows = n_cells, 1
    elif n_cells <= 4:
        cols, rows = 2, 2
    elif n_cells <= 6:
        cols, rows = 3, 2
    else:
        cols, rows = 3, (n_cells + 2) // 3

    cell_w = RIGHT_W // cols
    cell_h = HEIGHT // rows
    cell_img_w = cell_w
    cell_img_h = cell_h - 38  # title bar

    print(f"Layout: {rows}x{cols} = {n_cells} cells, cell size {cell_img_w}x{cell_img_h}", flush=True)

    renderer = TrajectoryRenderer(ROBOT_MODEL, cell_img_w, cell_img_h)

    n_skills = len(ACTION_LABELS)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, FPS, (WIDTH, HEIGHT))

    # Pre-render left columns for each skill (avoids redrawing 3000+ times)
    left_columns = [_draw_left_column(i, n_skills) for i in range(n_skills)]
    left_np = [np.array(img) for img in left_columns]

    # Pre-render title bars as numpy strips
    from PIL import Image as PILImage
    title_strips = {}
    for label in ["Reference Trajectory"] + [f"Tracker: {t['display']}" for t in trackers] + (["CHOREO SELECTED TRACKER"] if choreo_tracker else []):
        strip = np.full((38, cell_w, 3), np.array([250, 251, 253]), dtype=np.uint8)
        title_strips[label] = strip

    total_frames = 0
    for skill_idx in range(n_skills):
        print(f"Processing skill {skill_idx}: {ACTION_LABELS[skill_idx]}", flush=True)

        ref_dir = Path(trackers[0]["segments"][skill_idx]["segment_dir"])
        ref_npz = ref_dir / "reference_frames.npz"
        ref_qpos = _load_reference_qpos(ref_npz) if ref_npz.exists() else None

        # Determine target frame count from reference duration at 30fps
        if ref_qpos is not None and len(ref_qpos) > 1:
            target_frames = max(2, int(len(ref_qpos)))
        else:
            target_frames = 300

        # Build list of (title, qpos_array_or_video_frames, failed) for each cell
        cells = []
        # Reference cell
        if ref_qpos is not None and len(ref_qpos) > 0:
            cells.append(("Reference Trajectory", ("qpos", _interp_qpos(ref_qpos, target_frames)), False))
        else:
            cells.append(("Reference Trajectory", ("blank", None), True))

        # GMT video frames (cached for CHOREO reuse); GMT may be filtered out
        # of the comparison cells, so load it from the CHOREO tracker entry.
        gmt_frames = None
        if choreo_tracker is not None:
            seg = choreo_tracker["segments"].get(skill_idx, {})
            vp = Path(seg.get("video_path", "") or Path(seg.get("segment_dir", "")) / "execution.mp4")
            if vp.exists():
                gmt_frames = _read_video_frames_resized(vp, cell_img_w, cell_img_h)
        for tracker in trackers:
            seg = tracker["segments"].get(skill_idx, {})
            seg_dir = Path(seg.get("segment_dir", ""))
            traj_npz = seg_dir / "trajectory.npz"
            exec_mp4 = seg_dir / "execution.mp4"
            video_path = seg.get("video_path", "")
            failed = not seg.get("success", False)

            if tracker["id"] == "gmt_g1":
                vp = Path(video_path) if video_path else exec_mp4
                if vp.exists():
                    gmt_frames = _read_video_frames_resized(vp, cell_img_w, cell_img_h)
                    rs = _resample_video_frames(gmt_frames, target_frames)
                    cells.append((f"Tracker: {tracker['display']}", ("video", rs), failed))
                elif traj_npz.exists():
                    tq = _load_trajectory_qpos(traj_npz)
                    if len(tq) > 0:
                        cells.append((f"Tracker: {tracker['display']}", ("qpos", _interp_qpos(tq, target_frames)), failed))
                    else:
                        cells.append((f"Tracker: {tracker['display']}", ("blank", None), True))
                else:
                    cells.append((f"Tracker: {tracker['display']}", ("blank", None), True))
            elif traj_npz.exists():
                tq = _load_trajectory_qpos(traj_npz)
                if len(tq) > 0:
                    cells.append((f"Tracker: {tracker['display']}", ("qpos", _interp_qpos(tq, target_frames)), failed))
                else:
                    cells.append((f"Tracker: {tracker['display']}", ("blank", None), True))
            else:
                cells.append((f"Tracker: {tracker['display']}", ("blank", None), True))

        # CHOREO selection cell (reuses GMT frames)
        if choreo_tracker:
            seg = choreo_tracker["segments"].get(skill_idx, {})
            failed = not seg.get("success", False)
            if gmt_frames is not None:
                rs = _resample_video_frames(gmt_frames, target_frames)
                cells.append(("CHOREO SELECTED TRACKER", ("video", rs), failed))
            elif ref_qpos is not None:
                cells.append(("CHOREO SELECTED TRACKER", ("qpos", _interp_qpos(ref_qpos, target_frames)), failed))
            else:
                cells.append(("CHOREO SELECTED TRACKER", ("blank", None), True))

        # Render frame-by-frame and write directly (low memory)
        left = left_np[skill_idx]
        cell_titles = [(c[0], c[2], c_idx) for c_idx, c in enumerate(cells)]
        for frame_idx in range(target_frames):
            right = np.full((HEIGHT, RIGHT_W, 3), np.array(BG), dtype=np.uint8)
            for cell_idx, (title, data, failed) in enumerate(cells):
                row = cell_idx // cols
                col = cell_idx % cols
                y0 = row * cell_h
                x0 = col * cell_w
                kind, payload = data
                if kind == "qpos":
                    frame = renderer.render_frame(payload[frame_idx])
                elif kind == "video":
                    frame = payload[frame_idx]
                else:
                    frame = renderer._blank()
                right[y0:y0+38, x0:x0+cell_w] = title_strips[title]
                right[y0+38:y0+cell_h, x0:x0+cell_w] = frame

            # Draw all title texts in one PIL round-trip
            _draw_all_titles(right, cell_titles, cell_w, cell_h, cols)

            # Combine left + right
            bgr = np.full((HEIGHT, WIDTH, 3), np.array(BG), dtype=np.uint8)
            bgr[:, :LEFT_W] = left
            bgr[:, LEFT_W:] = right
            writer.write(bgr)

        total_frames += target_frames
        del cells, gmt_frames
        gc.collect()
        print(f"  {target_frames} frames composed (total: {total_frames})", flush=True)

    renderer.close()
    writer.release()

    print(f"Video written to {OUTPUT_VIDEO} ({total_frames} frames)", flush=True)

    tmp = OUTPUT_VIDEO.with_suffix(".tmp.mp4")
    try:
        import imageio_ffmpeg
        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        ffmpeg_bin = "ffmpeg"
    subprocess.run([
        ffmpeg_bin, "-y", "-i", str(OUTPUT_VIDEO),
        "-c:v", "libx264", "-preset", "fast", "-crf", "20",
        "-vf", "scale=1920:1080,fps=30",
        "-pix_fmt", "yuv420p", str(tmp),
    ], check=True, capture_output=True)
    tmp.replace(OUTPUT_VIDEO)
    print(f"Re-encoded with H.264: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
