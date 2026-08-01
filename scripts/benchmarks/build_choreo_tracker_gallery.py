#!/usr/bin/env python3
"""Build white-background motion strips from recorded GMT Tracker videos."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.benchmarks.build_choreo_sequence_montage import fit_height, read_frame, robot_cutout


SEQUENCES = {
    "horse_stance": ("转身  →  马步  →  站立", (0.15, 0.35, 0.56, 0.78)),
    "kick": ("站立  →  踢腿  →  右转", (0.12, 0.22, 0.32, 0.48)),
    "carry_box": ("左转  →  搬箱  →  站立", (0.15, 0.35, 0.58, 0.78)),
    "jump": ("左转  →  跳跃  →  站立", (0.30, 0.40, 0.55, 0.68)),
    "bow": ("挥手  →  鞠躬  →  站立", (0.25, 0.50, 0.70, 0.85)),
    "dance": ("右转  →  跳舞  →  挥手", (0.15, 0.35, 0.55, 0.75)),
}
OPACITIES = (1.0, 0.28, 0.38, 0.58, 1.0, 0.48, 0.28, 1.0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def skill_videos(runtime_root: Path, task_id: str) -> list[Path]:
    episode = runtime_root / f"choreo_tracker_{task_id}"
    videos = []
    for number in (1, 2, 3):
        matches = sorted(episode.glob(f"skill_{number:03d}_*/execution.mp4"))
        if len(matches) != 1:
            raise RuntimeError(f"expected one skill {number} video under {episode}, got {len(matches)}")
        videos.append(matches[0])
    return videos


def contact_sheet(video: Path, output: Path, font: ImageFont.FreeTypeFont) -> None:
    fractions = tuple(index / 10 for index in range(1, 10))
    sheet = Image.new("RGB", (1600, 540), "white")
    draw = ImageDraw.Draw(sheet)
    for index, fraction in enumerate(fractions):
        frame, frame_index, _ = read_frame(video, fraction)
        image = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((300, 225))
        left, top = 10 + (index % 5) * 318, 35 + (index // 5) * 260
        sheet.paste(image, (left, top))
        draw.text((left, top - 28), f"{fraction:.1f} / frame {frame_index}", fill=(30, 30, 30), font=font)
    sheet.save(output)


def build_strip(title: str, frames: list[Image.Image], font: ImageFont.FreeTypeFont) -> Image.Image:
    assert len(frames) == 8
    canvas = Image.new("RGBA", (1800, 500), "white")
    for center, opacity, frame in zip((110, 335, 560, 785, 1010, 1235, 1460, 1685), OPACITIES, frames):
        pose = fit_height(frame, 340)
        pose.putalpha(pose.getchannel("A").point(lambda value, opacity=opacity: round(value * opacity)))
        canvas.alpha_composite(pose, (center - pose.width // 2, 470 - pose.height))
    return canvas.convert("RGB")


def save_2x(image: Image.Image, output: Path) -> None:
    image.resize((image.width * 2, image.height * 2), Image.Resampling.LANCZOS).filter(
        ImageFilter.UnsharpMask(radius=1.2, percent=125, threshold=2)
    ).save(output)


def upscale_existing(output_dir: Path) -> Path:
    manifest_path = output_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    overview = Image.new("RGB", (3600, 6000), "white")
    for row, task_id in enumerate(SEQUENCES):
        source = output_dir / f"{task_id}_tracker.png"
        target = output_dir / f"{task_id}_tracker_2x.png"
        with Image.open(source) as strip:
            save_2x(strip.convert("RGB"), target)
        with Image.open(target) as strip_2x:
            overview.paste(strip_2x, (0, row * 1000))
        manifest["sequences"][task_id]["output_2x"] = str(target.resolve())
    output = output_dir / "choreo_six_actions_tracker_2x.png"
    overview.save(output)
    manifest["overview_2x"] = str(output.resolve())
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return output


def skill_qpos(runtime_root: Path, task_id: str) -> list[Path]:
    episode = runtime_root / f"choreo_tracker_{task_id}"
    paths = []
    for number in (1, 2, 3):
        matches = sorted(episode.glob(f"skill_{number:03d}_*/tracker_qpos.npy"))
        if len(matches) != 1:
            raise RuntimeError(f"expected one skill {number} qpos under {episode}, got {len(matches)}")
        paths.append(matches[0])
    return paths


def render_qpos(model, data, renderer, qpos: np.ndarray) -> Image.Image:
    data.qpos[:] = qpos
    mujoco.mj_forward(model, data)
    camera = mujoco.MjvCamera()
    camera.distance = 3.2
    camera.elevation = -7
    camera.azimuth = 90
    camera.lookat[:] = (qpos[0], qpos[1], max(0.55, qpos[2] * 0.72))
    renderer.update_scene(data, camera)
    rgb = renderer.render().copy()
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera)
    segmentation = renderer.render().copy()
    renderer.disable_segmentation_rendering()
    object_id, object_type = segmentation[:, :, 0], segmentation[:, :, 1]
    valid = (object_type == int(mujoco.mjtObj.mjOBJ_GEOM)) & (object_id >= 0)
    mask = np.zeros(valid.shape, dtype=np.uint8)
    mask[valid] = (model.geom_bodyid[object_id[valid]] > 0).astype(np.uint8) * 255
    ys, xs = np.where(mask)
    if not len(xs):
        raise RuntimeError("robot absent from MuJoCo segmentation render")
    margin = 18
    box = (
        max(0, xs.min() - margin),
        max(0, ys.min() - margin),
        min(rgb.shape[1], xs.max() + margin + 1),
        min(rgb.shape[0], ys.max() + margin + 1),
    )
    rgba = np.dstack((rgb, cv2.GaussianBlur(mask, (3, 3), 0)))
    return Image.fromarray(rgba).crop(box)


def build_paper_gallery(runtime_root: Path, output_dir: Path) -> Path:
    model = mujoco.MjModel.from_xml_path(str(ROOT / "assets/robots/g1/g1.xml"))
    model.vis.global_.offwidth = 1600
    model.vis.global_.offheight = 1200
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=1200, width=1600)
    overview = Image.new("RGB", (4800, 6600), "white")
    manifest = {
        "source": "native 1600x1200 MuJoCo renders of actual frozen GMT Tracker qpos states",
        "sequences": {},
    }
    try:
        for row, (task_id, (_, target_fractions)) in enumerate(SEQUENCES.items()):
            qpos_paths = skill_qpos(runtime_root, task_id)
            arrays = [np.load(path) for path in qpos_paths]
            first_name, last_name = qpos_paths[0].parent.name, qpos_paths[2].parent.name
            arm_peak = lambda qpos: float(
                np.linalg.norm(qpos[:, 22:30] - qpos[0, 22:30], axis=1).argmax() / (len(qpos) - 1)
            )
            first_peak, last_peak = arm_peak(arrays[0]), arm_peak(arrays[2])
            first_gesture = "wave" in first_name or "raise_right" in first_name
            last_gesture = "wave" in last_name or "raise_right" in last_name
            first_fractions = (first_peak, max(0.0, first_peak - 0.10)) if first_gesture else (
                (0.85, 0.20) if "turn" in first_name else (0.25, 0.72)
            )
            last_fractions = (max(0.0, last_peak - 0.10), last_peak) if last_gesture else (
                (0.25, 0.85) if "turn" in last_name else (0.25, 0.72)
            )
            selections = (
                *((0, fraction) for fraction in first_fractions),
                *((1, fraction) for fraction in target_fractions),
                *((2, fraction) for fraction in last_fractions),
            )
            strip = Image.new("RGBA", (4800, 1100), "white")
            records = []
            for center, opacity, (skill_index, fraction) in zip(
                (300, 900, 1500, 2100, 2700, 3300, 3900, 4500), OPACITIES, selections
            ):
                qpos = arrays[skill_index]
                frame_index = min(len(qpos) - 1, round(fraction * (len(qpos) - 1)))
                pose = fit_height(render_qpos(model, data, renderer, qpos[frame_index]), 880)
                pose.putalpha(pose.getchannel("A").point(lambda value, a=opacity: round(value * a)))
                strip.alpha_composite(pose, (center - pose.width // 2, 1040 - pose.height))
                records.append({
                    "qpos": str(qpos_paths[skill_index].resolve()),
                    "frame_index": frame_index,
                    "frame_count": len(qpos),
                })
            strip_path = output_dir / f"{task_id}_tracker_paper.png"
            strip.convert("RGB").save(strip_path, dpi=(300, 300))
            overview.paste(strip.convert("RGB"), (0, row * 1100))
            manifest["sequences"][task_id] = {"output": str(strip_path.resolve()), "frames": records}
    finally:
        renderer.close()
    output = output_dir / "choreo_six_actions_tracker_paper.png"
    overview.save(output, dpi=(300, 300))
    manifest["overview"] = str(output.resolve())
    (output_dir / "manifest_paper.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    assert overview.size == (4800, 6600)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--upscale-only", action="store_true")
    parser.add_argument("--paper-render-only", action="store_true")
    args = parser.parse_args()
    runtime_root = args.run_root / "runtime" / "choreo"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.upscale_only:
        print(upscale_existing(args.output_dir).resolve())
        return
    if args.paper_render_only:
        print(build_paper_gallery(runtime_root, args.output_dir).resolve())
        return
    contacts_dir = args.output_dir / "contacts"
    contacts_dir.mkdir(exist_ok=True)
    keyframes_dir = args.output_dir / "keyframes"
    keyframes_dir.mkdir(exist_ok=True)
    title_font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 31)
    contact_font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 18)
    strips = []
    manifest = {"source": "frozen GMT Tracker execution.mp4 RGB frames", "sequences": {}}

    for task_id, (title, target_fractions) in SEQUENCES.items():
        first, target, last = skill_videos(runtime_root, task_id)
        contact_sheet(target, contacts_dir / f"{task_id}.png", contact_font)
        selections = (
            (first, 0.25),
            (first, 0.72),
            *((target, fraction) for fraction in target_fractions),
            (last, 0.25),
            (last, 0.72),
        )
        frames = []
        records = []
        for number, (video, fraction) in enumerate(selections, 1):
            raw, frame_index, frame_count = read_frame(video, fraction)
            frame = robot_cutout(raw)
            frame.save(keyframes_dir / f"{task_id}_{number:02d}.png")
            frames.append(frame)
            records.append(
                {
                    "video": str(video.resolve()),
                    "video_sha256": sha256(video),
                    "frame_index": frame_index,
                    "frame_count": frame_count,
                }
            )
        strip = build_strip(title, frames, title_font)
        strip_path = args.output_dir / f"{task_id}_tracker.png"
        strip.save(strip_path)
        save_2x(strip, args.output_dir / f"{task_id}_tracker_2x.png")
        strips.append(strip)
        manifest["sequences"][task_id] = {
            "output": str(strip_path.resolve()),
            "output_2x": str((args.output_dir / f"{task_id}_tracker_2x.png").resolve()),
            "frames": records,
        }

    overview = Image.new("RGB", (1800, 3000), "white")
    for row, strip in enumerate(strips):
        overview.paste(strip, (0, row * 500))
    overview_path = args.output_dir / "choreo_six_actions_tracker.png"
    overview.save(overview_path)
    overview_2x_path = args.output_dir / "choreo_six_actions_tracker_2x.png"
    save_2x(overview, overview_2x_path)
    manifest["overview"] = str(overview_path.resolve())
    manifest["overview_2x"] = str(overview_2x_path.resolve())
    (args.output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    assert overview.size == (1800, 3000)
    print(overview_path.resolve())


if __name__ == "__main__":
    main()
