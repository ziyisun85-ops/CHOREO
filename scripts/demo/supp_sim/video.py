"""H.264 encoding through ffmpeg and the delivery checks of section 6."""
from __future__ import annotations

import json
import subprocess
from fractions import Fraction
from pathlib import Path

import numpy as np

FPS = 30


class Writer:
    """Constant 30 fps, yuv420p, crf 20, faststart, no audio."""

    def __init__(self, path: Path, width=1920, height=1080, fps=FPS):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.frames = 0
        self.proc = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an", "-c:v", "libx264",
             "-preset", "slow", "-crf", "20", "-pix_fmt", "yuv420p", "-r", str(fps),
             "-movflags", "+faststart", str(self.path)],
            stdin=subprocess.PIPE)

    def write(self, frame: np.ndarray):
        if frame.shape != (1080, 1920, 3) or frame.dtype != np.uint8:
            raise ValueError(f"bad frame {frame.shape} {frame.dtype}")
        self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        self.frames += 1

    def close(self):
        self.proc.stdin.close()
        if self.proc.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {self.path}")


def probe(path: Path) -> dict:
    out = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format",
                          str(path)], capture_output=True, text=True, check=True)
    info = json.loads(out.stdout)
    video = [s for s in info["streams"] if s["codec_type"] == "video"]
    audio = [s for s in info["streams"] if s["codec_type"] == "audio"]
    v = video[0]
    return {"codec": v["codec_name"], "width": v["width"], "height": v["height"],
            "fps": v["r_frame_rate"], "avg_fps": v["avg_frame_rate"], "pix_fmt": v["pix_fmt"],
            "frames": int(v.get("nb_frames", 0)), "duration": float(info["format"]["duration"]),
            "video_duration": float(v.get("duration", 0.0)), "audio_streams": len(audio),
            "size_bytes": int(info["format"]["size"])}


def check(path: Path, duration: float, tol=0.05) -> dict:
    p = probe(path)
    errors = []
    if p["codec"] != "h264":
        errors.append(f"codec {p['codec']}")
    if (p["width"], p["height"]) != (1920, 1080):
        errors.append(f"size {p['width']}x{p['height']}")
    if Fraction(p["fps"]) != 30:
        errors.append(f"fps {p['fps']}")
    if p["pix_fmt"] != "yuv420p":
        errors.append(f"pix_fmt {p['pix_fmt']}")
    if p["audio_streams"]:
        errors.append("has audio")
    if abs(p["video_duration"] - duration) > tol:
        errors.append(f"duration {p['video_duration']:.3f} != {duration}")
    p["errors"] = errors
    return p


def read_frame(path: Path, index: int) -> np.ndarray:
    """Decode one frame (by index) as RGB."""
    out = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select=eq(n\\,{index})",
                          "-vsync", "0", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True)
    return np.frombuffer(out.stdout, np.uint8).reshape(1080, 1920, 3)
