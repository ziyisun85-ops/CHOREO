"""2-D overlays drawn on the 1920x1080 frame after the 3-D render is downscaled."""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .scene import PALETTE

W, H = 1920, 1080
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"        # Menlo is a DejaVu Sans Mono derivative
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf"
MARGIN_X = 110                     # PPT corner marks occupy 36-86 px from each edge
HUD_BAND = (20, 80)


def rgb(name_or_hex: str) -> tuple[int, int, int]:
    value = PALETTE.get(name_or_hex, name_or_hex).lstrip("#")
    return tuple(int(value[i:i + 2], 16) for i in (0, 2, 4))


def mix(a, b, w: float) -> tuple[int, int, int]:
    return tuple(int(round(x * w + y * (1 - w))) for x, y in zip(rgb(a) if isinstance(a, str) else a,
                                                               rgb(b) if isinstance(b, str) else b))


@lru_cache(maxsize=None)
def font(size: int, bold: bool = False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


@lru_cache(maxsize=4)
def _vignette_weight(strength: float) -> np.ndarray:
    y, x = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.sqrt(((x - W / 2) / (W / 2)) ** 2 + ((y - H / 2) / (H / 2)) ** 2) / np.sqrt(2)
    t = np.clip((r - 0.45) / (1.0 - 0.45), 0, 1)
    return (strength * t * t * (3 - 2 * t))[..., None]


@lru_cache(maxsize=4)
def _vignette_lut(strength: float):
    w = np.round(_vignette_weight(strength) * 256).astype(np.uint16)          # (H, W, 1) in 0..256
    bg = (np.array(rgb("bg"), np.uint16)[None, None, :] * w).astype(np.uint16)  # pre-multiplied background
    return (256 - w).astype(np.uint16), bg


def vignette(frame: np.ndarray, strength: float = 0.85) -> np.ndarray:
    """Pull the frame edges toward the PPT background so the clip has no visible border."""
    keep, bg = _vignette_lut(strength)
    return ((frame.astype(np.uint16) * keep + bg) >> 8).astype(np.uint8)


def grayscale(frame: np.ndarray, darken: float = 0.85) -> np.ndarray:
    lum = frame.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    return np.repeat((lum * darken)[..., None], 3, axis=2).clip(0, 255).astype(np.uint8)


class Canvas:
    """PIL drawing on top of an RGB frame."""

    def __init__(self, frame: np.ndarray):
        self.image = Image.fromarray(frame).convert("RGBA")
        self.layer = Image.new("RGBA", self.image.size, (0, 0, 0, 0))
        self.draw = ImageDraw.Draw(self.layer)

    def array(self) -> np.ndarray:
        return np.asarray(Image.alpha_composite(self.image, self.layer).convert("RGB"))

    # -- primitives --------------------------------------------------------------------------
    def text(self, xy, text, size, color="text", anchor="la", bold=False, alpha=255, shadow=True):
        fnt = font(size, bold)
        if shadow:
            self.draw.text((xy[0] + 2, xy[1] + 2), text, font=fnt, fill=(0, 0, 0, int(alpha * 0.6)), anchor=anchor)
        base = rgb(color) if isinstance(color, str) else tuple(color)
        self.draw.text(xy, text, font=fnt, fill=(*base, alpha), anchor=anchor)
        return self.draw.textbbox(xy, text, font=fnt, anchor=anchor)

    def border(self, color="fail", width=8):
        c = (*rgb(color), 255)
        self.draw.rectangle([0, 0, W - 1, H - 1], outline=c, width=width)

    # -- HUD -----------------------------------------------------------------------------------
    def hud_line(self, text, size):
        """Top-left HUD line inside y 20-80 and right of x 110."""
        if size > HUD_BAND[1] - HUD_BAND[0]:
            raise ValueError("HUD font taller than the 20-80 px band")
        box = self.text((MARGIN_X, sum(HUD_BAND) / 2), text, size, "text", anchor="lm")
        if box[1] < HUD_BAND[0] - 2 or box[3] > HUD_BAND[1] + 2 or box[2] > W - MARGIN_X:
            raise ValueError(f"HUD line outside the allowed band: {box}")
        return box

    def timer(self, seconds, size, done=False):
        label = f"t = {seconds:4.1f} s"
        color = "action" if done else "text"
        box = self.text((W - MARGIN_X, sum(HUD_BAND) / 2), label, size, color, anchor="rm")
        if done:
            self.text((box[0] - 14, sum(HUD_BAND) / 2 + size * 0.18), "done", max(20, int(size * 0.5)),
                      "action", anchor="rm")
        return box

    def action_bar(self, blocks, t, box, size, slot=None):
        """blocks: dicts with kind/label/t0/t1 (seconds or None).  Current block is lit."""
        x0, y0, x1, y1 = box
        gap = 8
        slot = slot or max(48, int(size * 1.6))
        n_action = sum(b["kind"] == "action" for b in blocks)
        n_slot = len(blocks) - n_action
        wa = (x1 - x0 - n_slot * slot - (len(blocks) - 1) * gap) / n_action
        x = x0
        fills = {"action": "action", "hermite": "hermite", "stand": "stand", "bridge": "bridge"}
        for b in blocks:
            w = wa if b["kind"] == "action" else slot
            reached = b["t0"] is not None and t >= b["t0"]
            current = reached and b["t1"] is not None and t < b["t1"]
            finished = reached and b["t1"] is not None and t >= b["t1"]
            rect = [int(round(x)), y0, int(round(x + w)), y1]
            fill = fills.get(b["kind"])
            if fill is None:  # direct boundary: nothing executed between the two skills
                self.draw.rounded_rectangle(rect, radius=8, outline=(*rgb("dim"), 110), width=2)
            else:
                weight = 1.0 if current else 0.5 if finished else 0.2
                self.draw.rounded_rectangle(rect, radius=8, fill=(*mix(fill, "bg", weight), 255))
                if current:
                    self.draw.rounded_rectangle(rect, radius=8, outline=(*rgb("text"), 255), width=3)
            if b["label"]:
                color = "block_text" if current else "dim"
                fnt = font(size, bold=current)
                tw = self.draw.textlength(b["label"], font=fnt)
                if tw > w - 10:
                    raise ValueError(f"label {b['label']!r} ({tw:.0f}px) does not fit block {w:.0f}px")
                self.draw.text(((rect[0] + rect[2]) / 2, (y0 + y1) / 2), b["label"], font=fnt,
                               fill=(*rgb(color), 255), anchor="mm")
            x += w + gap

    def stand_flash(self, video_t, size=64):
        alpha = int(255 * (0.675 + 0.325 * np.cos(2 * np.pi * 1.25 * video_t)))
        self.text((W / 2, 130), "STAND", size, "stand", anchor="mm", bold=True, alpha=alpha)
