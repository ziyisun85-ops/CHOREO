"""Render the Transition Comparison matrix video.

Composes a single MP4 comparing 5 transition methods side-by-side:
  Direct, Fixed Hermite, Fixed Stand Bridge, Motion Matching, CHOREO.

Layout:
  Left ~22%: Instruction + LLM Decomposition (with current-action highlight)
  Right ~78%: 2x3 matrix of method videos (+ 1 title cell)

Output: outputs/transition_matrix/transition_comparison_matrix.mp4
  1920x1080, 30fps, H.264
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUTPUT_DIR = Path("outputs/transition_matrix")
SUMMARY_PATH = OUTPUT_DIR / "transition_summary.json"
OUTPUT_VIDEO = OUTPUT_DIR / "transition_comparison_matrix.mp4"

WIDTH, HEIGHT = 1920, 1080
FPS = 30
LEFT_W = int(WIDTH * 0.22)
RIGHT_W = WIDTH - LEFT_W

BG = (248, 250, 252)
TEXT_DARK = (30, 41, 59)
TEXT_MUTED = (100, 116, 139)
TEXT_GRAY = (160, 170, 180)
ACCENT = (6, 148, 162)
ACCENT_LIGHT = (204, 234, 237)
HIGHLIGHT = (255, 247, 205)
HIGHLIGHT_BORDER = (202, 138, 4)
FAIL_RED = (185, 28, 28)

METHOD_ORDER = ["direct", "fixed_hermite", "fixed_stand_bridge", "motion_matching", "choreo"]
METHOD_LABELS = {
    "direct": "Direct",
    "fixed_hermite": "Fixed Hermite",
    "fixed_stand_bridge": "Fixed Stand Bridge",
    "motion_matching": "Motion Matching",
    "choreo": "CHOREO",
}

ACTION_LABELS = ["Bend Forward", "Run To Walk"]
INSTRUCTION = "Bend forward with your hands between your legs, then change from running to walking."

FOOTER_TEXT = (
    "Same SkillMotion sequence  |  Same initial state  |  Same camera view  |  "
    "Same playback speed  |  Same Tracker assignment  |  Same bridge candidates  |  Same random seed"
)


def _load_summary():
    return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))


def _read_video_frames(path):
    import cv2
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    return frames


def _resample(frames, target):
    import numpy as np
    n = len(frames)
    if n == 0:
        return []
    if n == target:
        return frames
    indices = [int(i * (n - 1) / max(1, target - 1)) for i in range(target)]
    return [frames[min(i, n - 1)] for i in indices]


def _draw_left_column(current_action_idx, n_actions):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (LEFT_W, HEIGHT), BG)
    draw = ImageDraw.Draw(img)
    try:
        font_title = ImageFont.truetype("arial.ttf", 28)
        font_body = ImageFont.truetype("arial.ttf", 18)
        font_small = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font_title = ImageFont.load_default()
        font_body = ImageFont.load_default()
        font_small = ImageFont.load_default()

    x = 30
    y = 50

    # Instruction title
    draw.text((x, y), "Instruction", fill=ACCENT, font=font_title)
    y += 42
    # Wrap instruction text
    words = INSTRUCTION.split()
    line = ""
    max_w = LEFT_W - 60
    for word in words:
        test = (line + " " + word).strip()
        bbox = draw.textbbox((0, 0), test, font=font_body)
        if bbox[2] - bbox[0] > max_w and line:
            draw.text((x, y), line, fill=TEXT_DARK, font=font_body)
            y += 26
            line = word
        else:
            line = test
    if line:
        draw.text((x, y), line, fill=TEXT_DARK, font=font_body)
        y += 26

    y += 40

    # LLM Decomposition title
    draw.text((x, y), "LLM Decomposition", fill=ACCENT, font=font_title)
    y += 42

    for i, label in enumerate(ACTION_LABELS):
        box_y = y
        box_h = 40
        if i == current_action_idx:
            draw.rectangle([x - 8, box_y - 4, LEFT_W - 30, box_y + box_h - 4],
                          fill=HIGHLIGHT, outline=HIGHLIGHT_BORDER, width=2)
            color = TEXT_DARK
        elif i < current_action_idx:
            color = TEXT_MUTED
        else:
            color = TEXT_GRAY
        draw.text((x, box_y + 8), f"{i + 1}. {label}", fill=color, font=font_body)
        y += box_h + 8

    return img


def _draw_cell_title(img, title, x0, y0, w):
    from PIL import Image, ImageDraw, ImageFont
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("arial.ttf", 20)
    except Exception:
        font = ImageFont.load_default()
    draw.rectangle([x0, y0, x0 + w, y0 + 36], fill=(250, 251, 253))
    draw.text((x0 + 12, y0 + 6), title, fill=TEXT_DARK, font=font)


def _resize_frame(frame, w, h):
    import cv2
    return cv2.resize(frame, (w, h))


# ── Reference trajectory rendering ──────────────────────────────────────────
ROBOT_MODEL = "assets/robots/g1/g1.xml"


class _RefRenderer:
    def __init__(self, w, h):
        import mujoco
        self.model = mujoco.MjModel.from_xml_path(str(REPO_ROOT / ROBOT_MODEL))
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, h, w)
        self.cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(self.model, self.cam)
        self.cam.distance = 3.5
        self.cam.elevation = -15
        self.cam.azimuth = 90
        self.cam.lookat = [0.0, 0.0, 0.8]

    def render(self, qpos):
        import mujoco, numpy as np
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
        return self.renderer.render().copy()

    def close(self):
        self.renderer.close()


def _ref_qpos_from_npz(npz_path):
    """Load reference_frames.npz → list of 30-dim qpos (23-DOF g1.xml)."""
    import numpy as np
    with np.load(npz_path) as data:
        root_pos = data["root_pos"]
        root_rot = data["root_rot"]  # xyzw
        dof_pos = data["dof_pos"]     # 23-DOF
    frames = []
    for i in range(len(root_pos)):
        xyzw = root_rot[i]
        wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float32)
        qpos = np.concatenate([root_pos[i], wxyz, dof_pos[i]]).astype(np.float32)
        frames.append(qpos)
    return frames


def _render_reference_video(task_dir, w, h, fps=30):
    """Concatenate reference frames from all segments in order → list of RGB frames."""
    import numpy as np, cv2
    seg_dirs = sorted(task_dir.iterdir(), key=lambda p: p.name)
    all_qpos = []
    for seg in seg_dirs:
        ref = seg / "reference_frames.npz"
        if ref.exists():
            all_qpos.extend(_ref_qpos_from_npz(ref))
    if not all_qpos:
        return []
    # MuJoCo framebuffer max height is 480 for g1.xml; render at 480 then resize
    render_h = min(h, 480)
    render_w = w
    r = _RefRenderer(render_w, render_h)
    frames = []
    for q in all_qpos:
        frame = r.render(q)
        if (render_h, render_w) != (h, w):
            frame = cv2.resize(frame, (w, h))
        frames.append(frame)
    r.close()
    return frames


def main():
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    summary = _load_summary()
    methods = summary["methods"]

    # Load all method videos
    method_videos = {}
    for mid in METHOD_ORDER:
        info = methods.get(mid, {})
        vp = info.get("video", "")
        if vp and Path(vp).exists():
            method_videos[mid] = _read_video_frames(vp)
            print(f"  {METHOD_LABELS[mid]}: {len(method_videos[mid])} frames")
        else:
            method_videos[mid] = []
            print(f"  {METHOD_LABELS[mid]}: NO VIDEO")

    # Render reference trajectory from CHOREO runtime output
    task_id = summary.get("task_id", "")
    ref_task_dir = OUTPUT_DIR / "runtime" / "choreo" / f"choreo_{task_id}"
    print(f"  Reference: rendering from {ref_task_dir}")
    ref_frames = _render_reference_video(ref_task_dir, 499, 504, FPS) if ref_task_dir.exists() else []
    print(f"  Reference: {len(ref_frames)} frames")

    # Build cell list: Reference + 5 methods = 6 cells
    cell_list = [("Reference Trajectory", ref_frames)]
    for mid in METHOD_ORDER:
        cell_list.append((METHOD_LABELS[mid], method_videos.get(mid, [])))

    # Target frame count = longest video (play every video at its NATIVE 30fps
    # real-time speed; shorter videos hold their last frame once finished).
    max_frames = max((len(v) for _, v in cell_list if v), default=300)
    print(f"Target frames: {max_frames}")

    # Layout: 2 rows x 3 cols = 6 cells
    rows, cols = 2, 3
    cell_w = RIGHT_W // cols
    cell_h = HEIGHT // rows
    cell_img_w = cell_w
    cell_img_h = cell_h - 36  # title bar
    print(f"Layout: {rows}x{cols}, cell {cell_img_w}x{cell_img_h}")

    # Keep native frames (NO resampling) so every motion plays at real speed.
    resampled = [(title, frames) for title, frames in cell_list]

    # Pre-render left columns for each action
    n_actions = len(ACTION_LABELS)
    left_columns = []
    for i in range(n_actions + 1):  # +1 for after last action
        img = _draw_left_column(i, n_actions)
        left_columns.append(np.array(img))

    # Pre-render title bars
    title_bar = np.full((36, cell_w, 3), np.array([250, 251, 253]), dtype=np.uint8)

    # Font for footer
    try:
        font_footer = ImageFont.truetype("arial.ttf", 14)
    except Exception:
        font_footer = ImageFont.load_default()

    # Video writer
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_VIDEO), fourcc, FPS, (WIDTH, HEIGHT))

    # Action highlight follows the REFERENCE trajectory timeline (the canonical
    # planned motion). After the reference finishes, all actions are complete.
    ref_n = len(ref_frames)

    for frame_idx in range(max_frames):
        # Determine current action from reference timeline
        if ref_n > 0 and frame_idx < ref_n:
            seg_len = ref_n / n_actions
            current_action = min(int(frame_idx // seg_len), n_actions - 1)
        else:
            current_action = n_actions  # after last action (all done)
        left = left_columns[current_action]

        # Build right area
        right = np.full((HEIGHT, RIGHT_W, 3), np.array(BG), dtype=np.uint8)

        for cell_idx, (title, frames) in enumerate(resampled):
            row = cell_idx // cols
            col = cell_idx % cols
            x0 = col * cell_w
            y0 = row * cell_h

            if frames and frame_idx < len(frames):
                frame = _resize_frame(frames[frame_idx], cell_img_w, cell_img_h)
            elif frames:
                # Hold last frame (method finished/failed; keep real-time sync)
                frame = _resize_frame(frames[-1], cell_img_w, cell_img_h)
            else:
                frame = np.full((cell_img_h, cell_img_w, 3), np.array([200, 200, 200]), dtype=np.uint8)

            # Place title bar
            right[y0:y0 + 36, x0:x0 + cell_w] = title_bar
            # Place video frame
            right[y0 + 36:y0 + cell_h, x0:x0 + cell_w] = frame

        # Draw all cell titles
        img_right = Image.fromarray(right)
        draw = ImageDraw.Draw(img_right)
        try:
            font_cell = ImageFont.truetype("arial.ttf", 20)
        except Exception:
            font_cell = ImageFont.load_default()

        for cell_idx, (title, _) in enumerate(resampled):
            row = cell_idx // cols
            col = cell_idx % cols
            x0 = col * cell_w
            y0 = row * cell_h
            draw.text((x0 + 12, y0 + 6), title, fill=TEXT_DARK, font=font_cell)

        # Footer
        draw.text((30, HEIGHT - 25), FOOTER_TEXT, fill=TEXT_MUTED, font=font_footer)

        right = np.array(img_right)

        # Combine left + right
        bgr = np.full((HEIGHT, WIDTH, 3), np.array(BG), dtype=np.uint8)
        bgr[:, :LEFT_W] = left
        bgr[:, LEFT_W:] = right
        writer.write(cv2.cvtColor(bgr, cv2.COLOR_RGB2BGR))

        if frame_idx % 100 == 0:
            print(f"  frame {frame_idx}/{max_frames}", flush=True)

    writer.release()
    print(f"Video written to {OUTPUT_VIDEO} ({max_frames} frames)")

    # Re-encode to H.264
    import imageio_ffmpeg
    tmp = str(OUTPUT_VIDEO.with_suffix(".tmp.mp4"))
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    import subprocess
    subprocess.run(
        [ffmpeg, "-y", "-i", str(OUTPUT_VIDEO), "-c:v", "libx264", "-preset", "fast",
         "-crf", "23", "-pix_fmt", "yuv420p", "-r", str(FPS), tmp],
        check=True, capture_output=True,
    )
    Path(tmp).replace(OUTPUT_VIDEO)
    print(f"Re-encoded to H.264: {OUTPUT_VIDEO}")


if __name__ == "__main__":
    main()
