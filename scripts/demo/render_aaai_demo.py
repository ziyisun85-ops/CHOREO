"""Render the CHOREO AAAI'27 supplementary demo video (v2, with narration).

Structure: cover -> teaser -> motivation -> overview -> SkillMotion ->
tracker-aware execution -> adaptive transition -> long-horizon execution ->
conclusion. Narration (edge-tts) is muxed at the end; subtitles are burned in.

Figure-driven sections use the paper's teaser / pipeline figures with
sentence-synced highlight regions instead of hand-drawn diagrams.

Usage:
  python scripts/demo/render_aaai_demo.py                # render everything
  python scripts/demo/render_aaai_demo.py --only seg03   # re-render one segment + re-assemble
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

OUT_DIR = Path("outputs/aaai_demo")
SEG_DIR = OUT_DIR / "segments"
NARR_DIR = OUT_DIR / "narration"
FINAL_VIDEO = OUT_DIR / "CHOREO_AAAI27_demo.mp4"

W, H = 1920, 1080
FPS = 30

# ── Style ────────────────────────────────────────────────────────────────────
BG = (248, 250, 252)
PANEL = (255, 255, 255)
TEXT = (30, 41, 59)
MUTED = (100, 116, 139)
FAINT = (148, 163, 184)
ACCENT = (6, 148, 162)
ACCENT_DARK = (8, 110, 122)
ACCENT_SOFT = (204, 234, 237)
CARD_BORDER = (226, 232, 240)
CHIP_BG = (236, 245, 246)

FONT_DIR = "C:/Windows/Fonts"
FONT = {
    "hero": ("arialbd.ttf", 64),
    "h1": ("arialbd.ttf", 44),
    "h2": ("arialbd.ttf", 30),
    "title": ("arialbd.ttf", 26),
    "body": ("arial.ttf", 22),
    "bodyb": ("arialbd.ttf", 22),
    "small": ("arial.ttf", 18),
    "smallb": ("arialbd.ttf", 18),
    "tiny": ("arial.ttf", 15),
    "tinyb": ("arialbd.ttf", 15),
}


def _load_fonts():
    fonts = {}
    for key, (name, size) in FONT.items():
        try:
            fonts[key] = ImageFont.truetype(str(Path(FONT_DIR) / name), size)
        except Exception:
            try:
                fonts[key] = ImageFont.truetype("arial.ttf", size)
            except Exception:
                fonts[key] = ImageFont.load_default()
    return fonts


FONTS = _load_fonts()


# ── Drawing helpers ──────────────────────────────────────────────────────────
def new_canvas(color=BG):
    return Image.new("RGB", (W, H), color)


def wrap_text(draw, text, font, max_w):
    words = text.split()
    lines, line = [], ""
    for word in words:
        test = (line + " " + word).strip()
        if draw.textlength(test, font=font) > max_w and line:
            lines.append(line)
            line = word
        else:
            line = test
    if line:
        lines.append(line)
    return lines


def draw_wrapped(draw, xy, text, font, fill, max_w, line_h):
    x, y = xy
    for ln in wrap_text(draw, text, font, max_w):
        draw.text((x, y), ln, fill=fill, font=font)
        y += line_h
    return y


def rounded(draw, box, radius=14, fill=None, outline=None, width=1):
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def arrow(draw, x0, y0, x1, y1, color, width=4, head=14):
    import math
    draw.line([x0, y0, x1, y1], fill=color, width=width)
    ang = math.atan2(y1 - y0, x1 - x0)
    for da in (2.6, -2.6):
        draw.line([x1, y1, x1 + head * math.cos(ang + da), y1 + head * math.sin(ang + da)],
                  fill=color, width=width)


def pil_to_np(img):
    return np.array(img)


def rgba_overlay(np_img):
    rgb = np_img[..., :3].astype(np.float32)
    a = (np_img[..., 3:4].astype(np.float32)) / 255.0
    return rgb, a


def apply_overlay(base, overlay):
    rgb, a = overlay
    return (base.astype(np.float32) * (1 - a) + rgb * a).astype(np.uint8)


def overlay_from_pil(img):
    return rgba_overlay(np.array(img.convert("RGBA")))


def paste_rgba(base_np, rgba_np, x, y):
    h, w = rgba_np.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(base_np.shape[1], x + w), min(base_np.shape[0], y + h)
    if x1 <= x0 or y1 <= y0:
        return
    sub = rgba_np[y0 - y:y1 - y, x0 - x:x1 - x]
    rgb, a = rgba_overlay(sub)
    region = base_np[y0:y1, x0:x1]
    if base_np.shape[2] == 4:
        blended = region[..., :3].astype(np.float32) * (1 - a) + rgb * a
        region[..., :3] = blended.astype(np.uint8)
        region[..., 3:4] = np.maximum(region[..., 3:4], (a * 255).astype(np.uint8))
    else:
        base_np[y0:y1, x0:x1] = (region.astype(np.float32) * (1 - a) + rgb * a).astype(np.uint8)


# ── Video helpers ────────────────────────────────────────────────────────────
def open_writer(path):
    """H.264 CFR writer (imageio-ffmpeg): clean timestamps for later concat."""
    import imageio_ffmpeg
    w = imageio_ffmpeg.write_frames(
        str(path), (W, H), pix_fmt_in="rgb24", pix_fmt_out="yuv420p",
        codec="libx264", fps=FPS, quality=8, macro_block_size=1,
        output_params=["-preset", "fast"])
    w.send(None)  # prime the generator
    return w


def write_frame(writer, rgb):
    writer.send(np.ascontiguousarray(rgb))


def read_frames(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        yield cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    cap.release()


def count_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = 0
    while True:
        ret = cap.grab()
        if not ret:
            break
        n += 1
    cap.release()
    return n


def probe_duration(path):
    import imageio_ffmpeg
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    r = subprocess.run([ff, "-i", str(path)], capture_output=True, text=True)
    for line in r.stderr.splitlines():
        if "Duration" in line:
            t = line.split("Duration:")[1].split(",")[0].strip()
            h, m, s = t.split(":")
            return int(h) * 3600 + int(m) * 60 + float(s)
    return 0.0


# ── Shared overlays ──────────────────────────────────────────────────────────
def make_chip(text, font_key="tiny", fg=ACCENT_DARK, bg=(255, 255, 255, 208), pad=10):
    img = Image.new("RGBA", (10, 10), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    font = FONTS[font_key]
    tw = d.textlength(text, font=font)
    th = font.size + 6
    img = Image.new("RGBA", (int(tw) + pad * 2, th + pad * 2), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([0, 0, img.width - 1, img.height - 1], radius=9, fill=bg)
    d.text((pad, pad + 2), text, fill=fg, font=font)
    return np.array(img)


_sub_cache = {}


def subtitle_bar(text):
    """Bottom subtitle strip (full width, semi-transparent white)."""
    if text in _sub_cache:
        return _sub_cache[text]
    font = FONTS["small"]
    img = Image.new("RGBA", (W, 62), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, W - 1, 61], fill=(255, 255, 255, 222))
    d.line([0, 0, W - 1, 0], fill=CARD_BORDER + (255,), width=2)
    tw = d.textlength(text, font=font)
    if tw <= W - 120:
        d.text(((W - tw) / 2, 18), text, fill=TEXT, font=font)
    else:
        lines = wrap_text(d, text, font, W - 200)
        y = 8 if len(lines) > 1 else 18
        for ln in lines[:2]:
            lw = d.textlength(ln, font=font)
            d.text(((W - lw) / 2, y), ln, fill=TEXT, font=font)
            y += 24
    arr = np.array(img)
    _sub_cache[text] = arr
    return arr


def apply_subtitles(base_np, t_sec, subs):
    """Composite the active subtitle (if any) at the bottom."""
    for t0, t1, text in subs:
        if t0 <= t_sec < t1:
            ov = np.zeros((H, W, 4), dtype=np.uint8)
            paste_rgba(ov, subtitle_bar(text), 0, H - 62)
            return apply_overlay(base_np, rgba_overlay(ov))
    return base_np


def sim_tag_np():
    return make_chip("Unitree G1  ·  MuJoCo Simulation", "tiny", MUTED, (255, 255, 255, 200))


def write_static(writer, img_np, seconds):
    for _ in range(int(round(seconds * FPS))):
        write_frame(writer, img_np)


def fade_to(writer, src, dst, seconds=0.4):
    n = int(seconds * FPS)
    for k in range(n):
        a = (k + 1) / (n + 1)
        write_frame(writer, cv2.addWeighted(src, 1 - a, dst, a, 0))


def render_staged(writer, stages, stage_frames, fade=0.4, subs=None, t_offset=0.0):
    """Render stage images with crossfades. stage_frames in frames."""
    fade_n = int(fade * FPS)
    prev = None
    t = t_offset
    for img, n in zip(stages, stage_frames):
        if prev is None:
            for _ in range(n):
                fr = apply_subtitles(img, t, subs) if subs else img
                write_frame(writer, fr)
                t += 1.0 / FPS
        else:
            for k in range(fade_n):
                a = (k + 1) / (fade_n + 1)
                fr = cv2.addWeighted(prev, 1 - a, img, a, 0)
                fr = apply_subtitles(fr, t, subs) if subs else fr
                write_frame(writer, fr)
                t += 1.0 / FPS
            for _ in range(n - fade_n):
                fr = apply_subtitles(img, t, subs) if subs else img
                write_frame(writer, fr)
                t += 1.0 / FPS
        prev = img
    return t


# ════════════════════════════════════════════════════════════════════════════
# Assets
# ════════════════════════════════════════════════════════════════════════════
ASSET = Path("external_assets/demo_assets/aaai27")
FIVE = Path("outputs/demo_five_action_recorded_20260730/execution")
TRACKER_MATRIX = ASSET / "tracker_comparison_matrix.mp4"
TRANSITION_MATRIX = ASSET / "transition_comparison_matrix.mp4"
PIPELINE_FIG = ASSET / "figures/pipline_01.jpg"
TEASER_FIG = ASSET / "figures/teaser_01.jpg"

SKILL_NAMES = ["Walk Forward", "Horse Squat", "Turn Right 45°", "Kick", "Wave Right Hand"]
SKILL_SOURCES = ["RL Policy", "RL Policy", "RL Policy", "MoCap Clip", "Diffusion Model"]
INSTRUCTION = "Walk forward, perform a horse squat, turn right, kick, and then wave your right hand."

FIVE_SEGMENTS = [
    ("skill", "skill_001_rl_walk_forward", 0),
    ("trans", "transition_001_rl_walk_forward_to_rl_horse_squat_seam_01", 0),
    ("trans", "transition_001_rl_walk_forward_to_rl_horse_squat_bridge_01_rl_stabilize_stand", 0),
    ("trans", "transition_001_rl_walk_forward_to_rl_horse_squat_post", 0),
    ("skill", "skill_002_rl_horse_squat", 1),
    ("trans", "transition_002_rl_horse_squat_to_rl_turn_right_45_seam_01", 1),
    ("trans", "transition_002_rl_horse_squat_to_rl_turn_right_45_bridge_01_at_ease_then_step_back", 1),
    ("trans", "transition_002_rl_horse_squat_to_rl_turn_right_45_post", 1),
    ("skill", "skill_003_rl_turn_right_45", 2),
    ("trans", "transition_003_rl_turn_right_45_to_kick_leg", 2),
    ("rec", "recovery_001_rl_stabilize_stand", 2),
    ("skill", "skill_004_kick_leg", 3),
    ("trans", "transition_004_kick_leg_to_diffusion_wave_right_hand", 3),
    ("skill", "skill_005_diffusion_wave_right_hand", 4),
]

# Narration timings are loaded after argument parsing so ``--help`` works even
# when the local presentation inputs are not installed.
NARR = {}


def load_narration():
    global NARR
    timings = json.loads((NARR_DIR / "timings.json").read_text(encoding="utf-8"))
    NARR = {row["section"]: row for row in timings}


def subs_for(section, delay=0.0, gap=0.25):
    """Subtitle cues (t0, t1, text) for a section, shifted by delay."""
    out = []
    for c in NARR[section]["cues"]:
        t0 = c["offset"] + delay
        t1 = c["offset"] + c["duration"] + delay + gap
        out.append((t0, t1, c["text"]))
    return out


def narr_end(section, delay=0.0):
    cues = NARR[section]["cues"]
    return max(c["offset"] + c["duration"] for c in cues) + delay


# ── Figure helpers ───────────────────────────────────────────────────────────
def fit_fig(path, target_w=None, target_h=None):
    fig = Image.open(path).convert("RGB")
    if target_w:
        fw = target_w
        fh = int(fig.height * fw / fig.width)
    else:
        fh = target_h
        fw = int(fig.width * fh / fig.height)
    return pil_to_np(fig.resize((fw, fh), Image.LANCZOS)), fw, fh


def fig_frame(fig_np, fig_x, fig_y, title, region=None, dim_alpha=190):
    """Full figure on canvas; optional highlight region (fx0,fx1,fy0,fy1 fractions)."""
    canvas = np.full((H, W, 3), BG, dtype=np.uint8)
    fh, fw = fig_np.shape[:2]
    canvas[fig_y:fig_y + fh, fig_x:fig_x + fw] = fig_np
    img = Image.fromarray(canvas).convert("RGBA")
    d = ImageDraw.Draw(img, "RGBA")
    if title:
        d.text((90, 52), title, fill=ACCENT + (255,), font=FONTS["h2"])
    if region is not None:
        fx0, fx1, fy0, fy1 = region
        rx0 = fig_x + int(fw * fx0) - 12
        rx1 = fig_x + int(fw * fx1) + 12
        ry0 = fig_y + int(fh * fy0) - 10
        ry1 = fig_y + int(fh * fy1) + 10
        dim = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        dd = ImageDraw.Draw(dim)
        dd.rectangle([0, 0, W, max(0, ry0)], fill=(248, 250, 252, dim_alpha))
        dd.rectangle([0, min(H, ry1), W, H], fill=(248, 250, 252, dim_alpha))
        dd.rectangle([0, ry0, max(0, rx0), ry1], fill=(248, 250, 252, dim_alpha))
        dd.rectangle([min(W, rx1), ry0, W, ry1], fill=(248, 250, 252, dim_alpha))
        img = Image.alpha_composite(img, dim)
        d = ImageDraw.Draw(img, "RGBA")
        d.rounded_rectangle([rx0, ry0, rx1, ry1], radius=16, outline=ACCENT + (255,), width=5)
    return pil_to_np(img.convert("RGB"))


# ════════════════════════════════════════════════════════════════════════════
# HUD panel (teaser + long horizon)
# ════════════════════════════════════════════════════════════════════════════
def build_hud_panel(current_idx):
    PANEL_W = 430
    img = Image.new("RGB", (PANEL_W, H), PANEL)
    d = ImageDraw.Draw(img)
    d.rectangle([PANEL_W - 2, 0, PANEL_W - 1, H], fill=CARD_BORDER)
    x = 28
    y = 56
    d.text((x, y), "Instruction", fill=ACCENT, font=FONTS["h2"])
    y += 44
    y = draw_wrapped(d, (x, y), INSTRUCTION, FONTS["body"], TEXT, PANEL_W - 56, 30)
    y += 38

    d.text((x, y), "Skill Sequence", fill=ACCENT, font=FONTS["h2"])
    y += 46
    for i, (name, src) in enumerate(zip(SKILL_NAMES, SKILL_SOURCES)):
        box = [x - 10, y - 6, PANEL_W - 24, y + 62]
        if i == current_idx:
            rounded(d, box, 10, fill=ACCENT_SOFT, outline=ACCENT, width=2)
            name_c, src_c = TEXT, ACCENT_DARK
        elif i < current_idx:
            name_c, src_c = MUTED, FAINT
        else:
            name_c, src_c = FAINT, FAINT
        d.text((x, y), f"{i + 1}. {name}", fill=name_c, font=FONTS["bodyb"])
        d.text((x, y + 32), src, fill=src_c, font=FONTS["tiny"])
        y += 76
    y += 16

    if 0 <= current_idx < len(SKILL_NAMES):
        d.text((x, y), "Current Skill", fill=ACCENT, font=FONTS["h2"])
        y += 42
        d.text((x, y), SKILL_NAMES[current_idx], fill=TEXT, font=FONTS["bodyb"])
        y += 54
    else:
        y += 40

    d.text((x, y), "Tracker", fill=ACCENT, font=FONTS["h2"])
    y += 42
    d.text((x, y), "GMT  (selected per SkillMotion)", fill=TEXT, font=FONTS["small"])
    return pil_to_np(img)


# ════════════════════════════════════════════════════════════════════════════
# Seg 0 — Cover (0:00–0:03)
# ════════════════════════════════════════════════════════════════════════════
def seg00_cover(path):
    img = new_canvas()
    d = ImageDraw.Draw(img)
    tw = d.textlength("CHOREO", font=FONTS["hero"])
    d.text(((W - tw) / 2, 380), "CHOREO", fill=TEXT, font=FONTS["hero"])
    d.rectangle([W // 2 - 90, 488, W // 2 + 90, 496], fill=ACCENT)
    sub = "Every Humanoid Skill as a Trajectory"
    tw = d.textlength(sub, font=FONTS["h2"])
    d.text(((W - tw) / 2, 540), sub, fill=ACCENT_DARK, font=FONTS["h2"])
    note = "Supplementary Video"
    tw = d.textlength(note, font=FONTS["small"])
    d.text(((W - tw) / 2, 620), note, fill=MUTED, font=FONTS["small"])
    frame = pil_to_np(img)

    writer = open_writer(path)
    blank = np.full((H, W, 3), BG, dtype=np.uint8)
    fade_to(writer, blank, frame, 0.5)
    write_static(writer, frame, 2.5)
    writer.close()


# ════════════════════════════════════════════════════════════════════════════
# Seg 1 — Teaser (0:03–0:23)
# ════════════════════════════════════════════════════════════════════════════
def seg01_teaser(path):
    n_frames = 20 * FPS
    video_x, video_w = 460, 1440
    frames_needed = n_frames
    collected = []
    for kind, seg_id, sidx in FIVE_SEGMENTS:
        if frames_needed <= 0:
            break
        for fr in read_frames(FIVE / seg_id / "execution.mp4"):
            if frames_needed <= 0:
                break
            collected.append((fr, sidx))
            frames_needed -= 1
    print(f"    teaser source frames: {len(collected)}")

    hud_states = {0: build_hud_panel(0), 1: build_hud_panel(1)}
    sim_chip = sim_tag_np()
    subs = subs_for("teaser", delay=0.6)

    writer = open_writer(path)
    for i, (fr, sidx) in enumerate(collected):
        canvas = np.full((H, W, 3), BG, dtype=np.uint8)
        canvas[:, :430] = hud_states[min(sidx, 1)]
        vframe = cv2.resize(fr, (video_w, H), interpolation=cv2.INTER_CUBIC)
        canvas[:, video_x:video_x + video_w] = vframe
        ov = np.zeros((H, W, 4), dtype=np.uint8)
        paste_rgba(ov, sim_chip, 1450, 16)
        canvas = apply_overlay(canvas, rgba_overlay(ov))
        canvas = apply_subtitles(canvas, i / FPS, subs)
        write_frame(writer, canvas)
        if i % 200 == 0:
            print(f"    frame {i}/{len(collected)}", flush=True)
    writer.close()


# ════════════════════════════════════════════════════════════════════════════
# Seg 2 — Motivation (teaser figure, sentence-synced highlights)
# ════════════════════════════════════════════════════════════════════════════
def seg02_motivation(path):
    fig_np, fw, fh = fit_fig(TEASER_FIG, target_w=1780)
    fig_x = (W - fw) // 2
    fig_y = (H - fh) // 2 + 10
    regions = [
        (0.015, 0.255, 0.095, 0.27),   # Motion Data / RL Policies / Generative Models
        (0.015, 0.255, 0.68, 1.00),    # Heterogeneous Skill Sources
        (0.655, 1.00, 0.04, 0.56),     # Why CHOREO + benefits
    ]
    cues = NARR["motivation"]["cues"]
    # stage frames driven by sentence offsets
    starts = [c["offset"] + 0.3 for c in cues]
    ends = [c["offset"] + c["duration"] + 0.3 for c in cues]
    frames_per_stage = []
    for k in range(3):
        s = starts[k] if k == 0 else ends[k - 1] + 0.05
        e = ends[k] + (0.7 if k == 2 else 0.05)
        frames_per_stage.append(max(1, int(round((e - (starts[k] if k == 0 else ends[k - 1] + 0.05)) * FPS))))
    stages = [fig_frame(fig_np, fig_x, fig_y, None, regions[k]) for k in range(3)]
    subs = subs_for("motivation", delay=0.3)

    writer = open_writer(path)
    render_staged(writer, stages, frames_per_stage, fade=0.45, subs=subs)
    writer.close()


# ════════════════════════════════════════════════════════════════════════════
# Seg 3 — CHOREO overview (pipeline figure, corrected regions)
# ════════════════════════════════════════════════════════════════════════════
def seg03_overview(path):
    fig_np, fw, fh = fit_fig(PIPELINE_FIG, target_w=1780)
    fig_x = (W - fw) // 2
    fig_y = 130
    title = "CHOREO Overview"

    # (region, duration) — sentence-driven; sentence 4 splits into tracker + bridge
    cues = NARR["overview"]["cues"]
    durs = [c["duration"] for c in cues]
    phases = [
        (None, durs[0] + 0.35),                                        # full view
        ((0.00, 0.245, 0.05, 0.72), durs[1] + 0.15),                   # instruction + LLM planner
        ((0.47, 0.885, 0.48, 0.97), durs[2] + 0.15),                   # sources -> adapter -> SkillMotion library
        ((0.225, 0.555, 0.04, 0.62), durs[3] * 0.5),                   # task plan + tracker selection
        ((0.685, 0.965, 0.03, 0.47), durs[3] * 0.5 + 0.15),            # motion matching + bridge
        ((0.845, 1.00, 0.05, 0.98), durs[4] + 0.8),                    # execution on G1
    ]
    stages = [fig_frame(fig_np, fig_x, fig_y, title, r) for r, _ in phases]
    frames_per_stage = [max(1, int(round(d * FPS))) for _, d in phases]
    subs = subs_for("overview", delay=0.3)

    writer = open_writer(path)
    render_staged(writer, stages, frames_per_stage, fade=0.45, subs=subs)
    writer.close()


# ════════════════════════════════════════════════════════════════════════════
# Seg 4 — SkillMotion (teaser-figure highlight + aspect-correct skill grid)
# ════════════════════════════════════════════════════════════════════════════
def seg04_skillmotion(path):
    fig_np, fw, fh = fit_fig(TEASER_FIG, target_w=1780)
    fig_x = (W - fw) // 2
    fig_y = (H - fh) // 2 + 10
    title = "SkillMotion Representation"
    cues = NARR["skillmotion"]["cues"]
    s1_end = cues[0]["offset"] + cues[0]["duration"]
    regions = [
        (0.035, 0.255, 0.265, 0.44),   # Source Adapter
        (0.025, 0.265, 0.42, 0.71),    # SkillMotion Asset fields
    ]
    d0 = 4.6
    d1 = s1_end + 0.3 - d0 + 0.45      # adapter 4.6s, then asset card
    stages = [fig_frame(fig_np, fig_x, fig_y, None, regions[0]),
              fig_frame(fig_np, fig_x, fig_y, None, regions[1])]
    subs = subs_for("skillmotion", delay=0.3)

    writer = open_writer(path)
    t = render_staged(writer, stages, [int(d0 * FPS), int(d1 * FPS)], fade=0.45, subs=subs)

    # Part B: 2x2 grid, aspect preserved (4:3 source)
    clip_specs = [
        (FIVE / "skill_005_diffusion_wave_right_hand/execution.mp4", "Wave  ·  Diffusion model"),
        (FIVE / "skill_002_rl_horse_squat/execution.mp4", "Horse Squat  ·  RL policy"),
        (FIVE / "skill_004_kick_leg/execution.mp4", "Kick  ·  MoCap clip"),
        (ASSET / "sequence_in_paper/wave_dance_turnleft/execution/skill_002_dance/execution.mp4", "Dance  ·  MoCap clip"),
    ]
    clips, labels = [], []
    for p, lab in clip_specs:
        fr = list(read_frames(p))
        clips.append(fr)
        labels.append(lab)
        print(f"    clip {lab}: {len(fr)} frames")

    n = 10 * FPS
    for i in range(n):
        canvas = np.full((H, W, 3), BG, dtype=np.uint8)
        img = Image.fromarray(canvas)
        d = ImageDraw.Draw(img)
        d.text((90, 52), "SkillMotion Representation", fill=ACCENT, font=FONTS["h2"])
        d.text((90, 98), "Different skills — one unified representation", fill=TEXT, font=FONTS["h1"])
        canvas = pil_to_np(img)

        img_h = 380
        img_w = int(img_h * 4 / 3)   # 4:3 preserved
        label_h = 42
        gx, gy = 60, 46
        x0 = (W - (img_w * 2 + gx)) // 2
        y0 = 178
        for k, (frames, label) in enumerate(zip(clips, labels)):
            r, c = divmod(k, 2)
            x = x0 + c * (img_w + gx)
            y = y0 + r * (img_h + label_h + gy)
            fr = frames[i % len(frames)]
            fr = cv2.resize(fr, (img_w, img_h), interpolation=cv2.INTER_CUBIC)
            canvas[y:y + img_h, x:x + img_w] = fr
            canvas[y + img_h:y + img_h + label_h, x:x + img_w] = (255, 255, 255)
            limg = Image.fromarray(canvas[y + img_h:y + img_h + label_h, x:x + img_w])
            ld = ImageDraw.Draw(limg)
            ld.text((14, 9), label, fill=TEXT, font=FONTS["smallb"])
            canvas[y + img_h:y + img_h + label_h, x:x + img_w] = pil_to_np(limg)
        canvas = apply_subtitles(canvas, t, subs)
        write_frame(writer, canvas)
        t += 1.0 / FPS
        if i % 150 == 0:
            print(f"    grid frame {i}/{n}", flush=True)
    writer.close()


# ════════════════════════════════════════════════════════════════════════════
# Section card (kept minimal; carries the key statistic)
# ════════════════════════════════════════════════════════════════════════════
def section_card(title, subtitle, stat=None):
    img = new_canvas()
    d = ImageDraw.Draw(img)
    tw = d.textlength(title, font=FONTS["hero"])
    d.text(((W - tw) / 2, 400), title, fill=TEXT, font=FONTS["hero"])
    d.rectangle([W // 2 - 90, 498, W // 2 + 90, 506], fill=ACCENT)
    if subtitle:
        tw = d.textlength(subtitle, font=FONTS["body"])
        d.text(((W - tw) / 2, 548), subtitle, fill=MUTED, font=FONTS["body"])
    if stat:
        sw = d.textlength(stat, font=FONTS["smallb"])
        rounded(d, [W // 2 - sw / 2 - 24, 640, W // 2 + sw / 2 + 24, 692], 12,
                fill=CHIP_BG, outline=ACCENT, width=2)
        d.text((W // 2 - sw / 2, 654), stat, fill=ACCENT_DARK, font=FONTS["smallb"])
    return pil_to_np(img)


# ════════════════════════════════════════════════════════════════════════════
# Matrix playback helper (speed-sampled, chips, subtitles)
# ════════════════════════════════════════════════════════════════════════════
def play_matrix(writer, matrix_path, speed, chip_text, subs, t0):
    chip = make_chip(chip_text, "smallb", ACCENT_DARK, (255, 255, 255, 215), 14)
    spd = make_chip(f"{speed:g}× playback speed", "tinyb", TEXT, (255, 255, 255, 215), 10)
    total = count_frames(matrix_path)
    out_n = int(total / speed)
    print(f"    matrix {Path(matrix_path).name}: {total} -> {out_n} @ {speed}x")
    cap = cv2.VideoCapture(str(matrix_path))
    src_idx = -1
    out_idx = 0
    written = 0
    t = t0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        src_idx += 1
        if src_idx < int(out_idx * speed):
            continue
        out_idx += 1
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (W, H))
        ov = np.zeros((H, W, 4), dtype=np.uint8)
        paste_rgba(ov, chip, 28, 20)
        paste_rgba(ov, spd, W - spd.shape[1] - 28, 20)
        rgb = apply_overlay(rgb, rgba_overlay(ov))
        rgb = apply_subtitles(rgb, t, subs)
        write_frame(writer, rgb)
        written += 1
        t += 1.0 / FPS
        if written % 300 == 0:
            print(f"    frame {written}/{out_n}", flush=True)
    cap.release()
    print(f"    written {written} frames")
    return t


# ════════════════════════════════════════════════════════════════════════════
# Seg 5 — Tracker-aware execution
# ════════════════════════════════════════════════════════════════════════════
def seg05_tracker(path):
    card = section_card(
        "Tracker-aware Execution",
        "Different Trackers have complementary capabilities.",
        "8-Action SR:  CHOREO 57.9%   ·   best fixed Tracker 33.3%")
    subs = subs_for("tracker", delay=1.9)
    writer = open_writer(path)
    write_static(writer, card, 1.6)
    play_matrix(writer, TRACKER_MATRIX, 1.4, "Tracker-aware Execution", subs, 1.6)
    writer.close()


# ════════════════════════════════════════════════════════════════════════════
# Seg 6 — Adaptive transition (pipeline-figure bridge region + matrix)
# ════════════════════════════════════════════════════════════════════════════
def seg06_transition(path):
    writer = open_writer(path)
    card = section_card(
        "Adaptive Skill Transition",
        "Blend compatible boundaries; retrieve a bridge motion when the gap is large.",
        "8-Action SR:  CHOREO 57.9%   ·   best baseline 36.8%")
    write_static(writer, card, 1.6)

    # Figure part: crop pipeline figure (Motion Matching + Bridge / Bridge Motion Library)
    fig = Image.open(PIPELINE_FIG).convert("RGB")
    box = (int(fig.width * 0.685), int(fig.height * 0.0),
           int(fig.width * 0.995), int(fig.height * 0.54))
    crop = fig.crop(box)
    fh_target = 900
    fw_target = int(crop.width * fh_target / crop.height)
    crop_np = pil_to_np(crop.resize((fw_target, fh_target), Image.LANCZOS))
    fig_x = (W - fw_target) // 2
    fig_y = (H - fh_target) // 2 + 20

    cues = NARR["transition"]["cues"]
    s1_end = cues[0]["offset"] + cues[0]["duration"]          # Hermite sentence end
    fig_dur = 10.0
    d0 = s1_end + 0.4                                          # stage0: MM+Bridge (Hermite)
    d1 = fig_dur - d0                                          # stage1: bridge library
    regions = [
        (0.10, 0.70, 0.06, 0.58),    # Motion Matching + Bridge box (within crop)
        (0.20, 0.74, 0.50, 0.80),    # Bridge Motion Library (within crop)
    ]
    stages = [fig_frame(crop_np, fig_x, fig_y, "Adaptive Skill Transition", regions[0]),
              fig_frame(crop_np, fig_x, fig_y, "Adaptive Skill Transition", regions[1])]
    subs = subs_for("transition", delay=1.9)
    render_staged(writer, stages, [int(d0 * FPS), max(1, int(d1 * FPS))],
                  fade=0.45, subs=subs, t_offset=1.6)

    play_matrix(writer, TRANSITION_MATRIX, 1.75, "Adaptive Skill Transition", subs, 1.6 + fig_dur)
    writer.close()


# ════════════════════════════════════════════════════════════════════════════
# Seg 7 — Long-horizon language execution
# ════════════════════════════════════════════════════════════════════════════
def seg07_longhorizon(path, speed=2.0):
    writer = open_writer(path)
    card = section_card(
        "Long-Horizon Language Execution",
        "One instruction. Multiple heterogeneous skills. Continuous execution.",
        None)
    write_static(writer, card, 1.5)

    hud = [build_hud_panel(i) for i in range(5)]
    sim_chip = sim_tag_np()
    spd_chip = make_chip(f"{speed:g}× playback speed", "tinyb", TEXT, (255, 255, 255, 215), 10)
    subs = subs_for("longhorizon", delay=1.8)
    video_x, video_w = 460, 1440

    first = True
    written = 0
    src_idx = -1
    out_idx = 0
    t = 1.5
    for kind, seg_id, sidx in FIVE_SEGMENTS:
        for fr in read_frames(FIVE / seg_id / "execution.mp4"):
            src_idx += 1
            if src_idx < int(out_idx * speed):
                continue
            out_idx += 1
            canvas = np.full((H, W, 3), BG, dtype=np.uint8)
            canvas[:, :430] = hud[sidx]
            vframe = cv2.resize(fr, (video_w, H), interpolation=cv2.INTER_AREA)
            canvas[:, video_x:video_x + video_w] = vframe
            ov = np.zeros((H, W, 4), dtype=np.uint8)
            paste_rgba(ov, sim_chip, 1450, 16)
            paste_rgba(ov, spd_chip, W - spd_chip.shape[1] - 36, 16)
            canvas = apply_overlay(canvas, rgba_overlay(ov))
            canvas = apply_subtitles(canvas, t, subs)
            if first:
                fade_to(writer, card, canvas, 0.4)
                first = False
            write_frame(writer, canvas)
            written += 1
            t += 1.0 / FPS
            if written % 200 == 0:
                print(f"    frame {written}", flush=True)
    print(f"    long-horizon frames: {written}")
    writer.close()


# ════════════════════════════════════════════════════════════════════════════
# Seg 8 — Conclusion
# ════════════════════════════════════════════════════════════════════════════
def seg08_conclusion(path):
    img = new_canvas()
    d = ImageDraw.Draw(img)
    tw = d.textlength("CHOREO", font=FONTS["hero"])
    d.text(((W - tw) / 2, 250), "CHOREO", fill=TEXT, font=FONTS["hero"])
    tw = d.textlength("Every Humanoid Skill as a Trajectory", font=FONTS["h2"])
    d.text(((W - tw) / 2, 350), "Every Humanoid Skill as a Trajectory", fill=ACCENT_DARK, font=FONTS["h2"])
    d.rectangle([W // 2 - 90, 424, W // 2 + 90, 432], fill=ACCENT)

    rows = ["Unified Skill Representation",
            "Tracker-aware Execution",
            "Adaptive Transition"]
    y = 500
    for r in rows:
        d.ellipse([W // 2 - 260, y + 6, W // 2 - 238, y + 28], fill=ACCENT)
        d.text((W // 2 - 220, y), r, fill=TEXT, font=FONTS["bodyb"])
        y += 62
    tw = d.textlength("Training-free  ·  Scalable  ·  Continual", font=FONTS["small"])
    d.text(((W - tw) / 2, y + 40), "Training-free  ·  Scalable  ·  Continual", fill=MUTED, font=FONTS["small"])

    subs = subs_for("conclusion", delay=0.6)
    writer = open_writer(path)
    frame = pil_to_np(img)
    blank = np.full((H, W, 3), BG, dtype=np.uint8)
    fade_to(writer, blank, frame, 0.6)
    n = int(6.4 * FPS)
    t = 0.6
    for _ in range(n):
        write_frame(writer, apply_subtitles(frame, t, subs))
        t += 1.0 / FPS
    writer.close()


# ════════════════════════════════════════════════════════════════════════════
# Assemble: concat segments, build narration track, mux
# ════════════════════════════════════════════════════════════════════════════
def assemble(segment_files):
    import imageio_ffmpeg
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    # 1) per-section narration padded to the exact segment duration
    section_audio = [
        ("seg00_cover.mp4", None, 0.0),
        ("seg01_teaser.mp4", "teaser", 0.6),
        ("seg02_motivation.mp4", "motivation", 0.3),
        ("seg03_overview.mp4", "overview", 0.3),
        ("seg04_skillmotion.mp4", "skillmotion", 0.3),
        ("seg05_tracker.mp4", "tracker", 1.9),
        ("seg06_transition.mp4", "transition", 1.9),
        ("seg07_longhorizon.mp4", "longhorizon", 1.8),
        ("seg08_conclusion.mp4", "conclusion", 0.6),
    ]
    wavs = []
    for i, (fname, section, delay) in enumerate(section_audio):
        seg_path = SEG_DIR / fname
        dur = count_frames(seg_path) / FPS
        wav = NARR_DIR / f"_sec{i}.wav"
        if section is None:
            subprocess.run([ffmpeg, "-y", "-f", "lavfi", "-i", "anullsrc=r=48000:cl=stereo",
                            "-t", f"{dur:.3f}", str(wav)], check=True, capture_output=True)
        else:
            ms = int(delay * 1000)
            subprocess.run([ffmpeg, "-y", "-i", str(NARR_DIR / f"{section}.mp3"),
                            "-af", f"adelay={ms}|{ms},apad=whole_dur={dur:.3f}",
                            "-ar", "48000", "-ac", "2", "-t", f"{dur:.3f}", str(wav)],
                           check=True, capture_output=True)
        wavs.append(wav)
        print(f"    audio {fname}: dur={dur:.2f}s narr={section}")

    audio_list = NARR_DIR / "_alist.txt"
    audio_list.write_text("".join(f"file '{w.resolve()}'\n" for w in wavs), encoding="utf-8")
    full_audio = NARR_DIR / "_full.wav"
    subprocess.run([ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(audio_list),
                    "-c", "copy", str(full_audio)], check=True, capture_output=True)

    # 2) decode + concat all segments via the concat filter (clean single re-encode,
    #    no container timestamp glitches at segment boundaries)
    inputs = []
    for p in segment_files:
        inputs += ["-i", str(p)]
    inputs += ["-i", str(full_audio)]
    n = len(segment_files)
    fc = ("".join(f"[{i}:v]" for i in range(n)) + f"concat=n={n}:v=1:a=0[vcat];"
          f"[vcat]setpts=N/({FPS}*TB)[v]")
    subprocess.run([ffmpeg, "-y", *inputs, "-filter_complex", fc,
                    "-map", "[v]", "-map", f"{n}:a",
                    "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                    "-pix_fmt", "yuv420p", "-r", str(FPS),
                    "-c:a", "aac", "-b:a", "192k", str(FINAL_VIDEO)],
                   check=True, capture_output=True)
    for w in wavs:
        w.unlink(missing_ok=True)
    full_audio.unlink(missing_ok=True)
    print(f"Final video: {FINAL_VIDEO}")


SEGMENTS = {
    "seg00": ("seg00_cover.mp4", seg00_cover),
    "seg01": ("seg01_teaser.mp4", seg01_teaser),
    "seg02": ("seg02_motivation.mp4", seg02_motivation),
    "seg03": ("seg03_overview.mp4", seg03_overview),
    "seg04": ("seg04_skillmotion.mp4", seg04_skillmotion),
    "seg05": ("seg05_tracker.mp4", seg05_tracker),
    "seg06": ("seg06_transition.mp4", seg06_transition),
    "seg07": ("seg07_longhorizon.mp4", seg07_longhorizon),
    "seg08": ("seg08_conclusion.mp4", seg08_conclusion),
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", default=None)
    parser.add_argument("--no-assemble", action="store_true")
    args = parser.parse_args()

    load_narration()
    SEG_DIR.mkdir(parents=True, exist_ok=True)

    for seg_id, (fname, fn) in SEGMENTS.items():
        if args.only and args.only != seg_id:
            continue
        print(f"[{seg_id}] rendering {fname} ...", flush=True)
        fn(SEG_DIR / fname)

    if not args.no_assemble:
        ordered = [SEG_DIR / fname for fname, _ in SEGMENTS.values()]
        print("Assembling:", [p.name for p in ordered])
        assemble(ordered)


if __name__ == "__main__":
    main()
