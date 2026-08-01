#!/usr/bin/env python3
"""Build paper-style ghosted montages from recorded CHOREO MuJoCo videos."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


SEQUENCES = {
    "walk_horse_walk": ("前进  →  蹲马步  →  前进", "rl_horse_squat", (0.22, 0.56)),
    "walk_kick_walk": ("前进  →  踢腿  →  前进", "kick_leg", (0.20, 0.32)),
    "walk_box_walk": ("前进  →  搬箱子  →  前进", "b20_-_walk_with_box_stageii", (0.20, 0.56)),
}
WALK = "b1_-_stand_to_walk_stageii"
OPACITIES = (1.0, 0.34, 0.60, 1.0, 0.34, 1.0)
ROBOT_MODEL = Path("assets/robots/g1/g1.xml")
WALK_QPOS = Path("assets/actions/skills/sm_07dfa47e4929/qpos.npy")
HORSE_QPOS = Path(
    "experiments/main_table/outputs/choreo_sequence_visuals/demo_skills/sm_ce6a8d60ac06/qpos.npy"
)


def read_frame(video: Path, fraction: float) -> tuple[np.ndarray, int, int]:
    cap = cv2.VideoCapture(str(video))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if count <= 0:
        raise RuntimeError(f"empty video: {video}")
    index = min(count - 1, max(0, round((count - 1) * fraction)))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError(f"cannot read frame {index}: {video}")
    return frame, index, count


def robot_cutout(frame: np.ndarray) -> Image.Image:
    height, width = frame.shape[:2]
    x0, y0 = int(width * 0.27), int(height * 0.12)
    x1, y1 = int(width * 0.73), int(height * 0.88)

    mask = np.zeros((height, width), np.uint8)
    mask[y0:y1, x0:x1] = cv2.GC_PR_FGD
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    bright_robot = (
        (hsv[:, :, 1] < 65)
        & (hsv[:, :, 2] > 80)
        & (np.indices(mask.shape)[1] >= x0)
        & (np.indices(mask.shape)[1] < x1)
        & (np.indices(mask.shape)[0] >= y0)
        & (np.indices(mask.shape)[0] < y1)
    )
    mask[bright_robot] = cv2.GC_FGD
    cv2.grabCut(frame, mask, None, np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_MASK)
    foreground = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)

    blue_floor = (
        (hsv[:, :, 0] >= 85)
        & (hsv[:, :, 0] <= 120)
        & (hsv[:, :, 1] > 45)
        & (hsv[:, :, 2] < 220)
    )
    foreground[blue_floor] = 0
    foreground[int(height * 0.88) :, :] = 0
    foreground = cv2.morphologyEx(
        foreground, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    )

    count, labels, stats, centroids = cv2.connectedComponentsWithStats(foreground, 8)
    keep = np.zeros_like(foreground)
    if count > 1:
        main = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        mx, my, mw, mh, _ = stats[main]
        for label in range(1, count):
            x, y, w, h, area = stats[label]
            cx, cy = centroids[label]
            close_to_body = x < mx + mw + 35 and x + w > mx - 35 and y < my + mh + 35 and y + h > my - 45
            if area >= 18 and close_to_body and x0 - 40 <= cx <= x1 + 40 and cy < height * 0.86:
                keep[labels == label] = 255

    points = cv2.findNonZero(keep)
    if points is None:
        raise RuntimeError("robot segmentation returned an empty mask")
    x, y, w, h = cv2.boundingRect(points)
    margin = 6
    x, y = max(0, x - margin), max(0, y - margin)
    w, h = min(width - x, w + 2 * margin), min(height - y, h + 2 * margin)
    rgba = cv2.cvtColor(frame[y : y + h, x : x + w], cv2.COLOR_BGR2RGBA)
    rgba[:, :, 3] = keep[y : y + h, x : x + w]
    return Image.fromarray(rgba)


def fit_height(image: Image.Image, target_height: int) -> Image.Image:
    width = max(1, round(image.width * target_height / image.height))
    return image.resize((width, target_height), Image.Resampling.LANCZOS)


def render_side_cutout(model, data, renderer, qpos_xyzw: np.ndarray) -> Image.Image:
    import mujoco

    data.qpos[:3] = qpos_xyzw[:3]
    data.qpos[3:7] = qpos_xyzw[[6, 3, 4, 5]]
    data.qpos[7:] = qpos_xyzw[7:]
    mujoco.mj_forward(model, data)

    x, y, z, w = qpos_xyzw[3:7]
    yaw = np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    camera = mujoco.MjvCamera()
    camera.distance = 3.2
    camera.elevation = -7
    camera.azimuth = 90 + float(yaw)
    camera.lookat[:] = (qpos_xyzw[0], qpos_xyzw[1], max(0.55, qpos_xyzw[2] * 0.72))

    renderer.update_scene(data, camera)
    rgb = renderer.render().copy()
    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera)
    segmentation = renderer.render().copy()
    renderer.disable_segmentation_rendering()

    object_id, object_type = segmentation[:, :, 0], segmentation[:, :, 1]
    geometry = (object_type == int(mujoco.mjtObj.mjOBJ_GEOM)) & (object_id >= 0)
    robot = np.zeros(geometry.shape, np.uint8)
    robot[geometry] = (model.geom_bodyid[object_id[geometry]] > 0).astype(np.uint8) * 255
    robot = cv2.GaussianBlur(robot, (3, 3), 0.55)
    points = cv2.findNonZero((robot > 12).astype(np.uint8))
    if points is None:
        pairs = np.unique(segmentation.reshape(-1, 2), axis=0).tolist()
        raise RuntimeError(f"side-view render did not contain the robot: yaw={yaw:.2f}, segments={pairs[:20]}")
    left, top, width, height = cv2.boundingRect(points)
    margin = 8
    left, top = max(0, left - margin), max(0, top - margin)
    width, height = min(rgb.shape[1] - left, width + 2 * margin), min(rgb.shape[0] - top, height + 2 * margin)
    rgba = np.dstack((rgb[top : top + height, left : left + width], robot[top : top + height, left : left + width]))
    return Image.fromarray(rgba)


def build_side_view_sequence(output_dir: Path) -> Path:
    import mujoco

    walk = np.load(WALK_QPOS)
    horse = np.load(HORSE_QPOS)
    sources = (
        (walk, 0.25),
        (walk, 0.40),
        (walk, 0.55),
        (walk, 0.70),
        (horse, 0.28),
        (horse, 0.56),
        (horse, 0.76),
        (walk, 0.22),
        (walk, 0.48),
        (walk, 0.76),
    )
    opacities = (1.0, 0.28, 0.28, 0.28, 0.42, 1.0, 0.32, 0.28, 0.28, 1.0)
    model = mujoco.MjModel.from_xml_path(str(ROBOT_MODEL.resolve()))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)
    try:
        poses = [
            render_side_cutout(model, data, renderer, motion[round((len(motion) - 1) * fraction)])
            for motion, fraction in sources
        ]
    finally:
        renderer.close()

    canvas = Image.new("RGBA", (1800, 620), "white")
    centers = tuple(100 + 178 * index for index in range(10))
    baseline = 550
    for center, opacity, pose in zip(centers, opacities, poses):
        pose = fit_height(pose, 390)
        pose.putalpha(pose.getchannel("A").point(lambda value, opacity=opacity: round(value * opacity)))
        canvas.alpha_composite(pose, (center - pose.width // 2, baseline - pose.height))
    output = output_dir / "walk_horse_walk_side_view.png"
    canvas.convert("RGB").save(output)
    assert Image.open(output).size == (1800, 620)
    return output


def build_strip(title: str, cutouts: list[Image.Image], font: ImageFont.FreeTypeFont) -> Image.Image:
    assert len(cutouts) == 6
    canvas = Image.new("RGBA", (1640, 510), "white")
    ImageDraw.Draw(canvas).text((28, 18), title, fill=(38, 38, 38, 255), font=font)
    centers = (150, 410, 670, 930, 1190, 1450)
    baseline = 470
    for center, opacity, cutout in zip(centers, OPACITIES, cutouts):
        pose = fit_height(cutout, 335)
        alpha = pose.getchannel("A").point(lambda value, opacity=opacity: round(value * opacity))
        pose.putalpha(alpha)
        canvas.alpha_composite(pose, (center - pose.width // 2, baseline - pose.height))
    return canvas.convert("RGB")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_pose_reference_montage(source_dir: Path, output_dir: Path, font: ImageFont.FreeTypeFont) -> Path:
    relabeled = []
    for sequence, (title, _, _) in SEQUENCES.items():
        source = source_dir / f"{sequence}_6frames.png"
        strip = Image.open(source).convert("RGB")
        draw = ImageDraw.Draw(strip)
        draw.rectangle((0, 0, 780, 72), fill="white")
        draw.text((28, 18), title, fill=(38, 38, 38), font=font)
        output = output_dir / f"{sequence}_6frames_clean.png"
        strip.save(output)
        relabeled.append(strip)
    overview = Image.new("RGB", (1640, 1440), "white")
    for row, strip in enumerate(relabeled):
        overview.paste(strip, (5, row * 480))
    output = output_dir / "choreo_three_sequences_clean.png"
    overview.save(output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--capture-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--pose-strip-dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    keyframe_dir = args.output_dir / "keyframes"
    keyframe_dir.mkdir(exist_ok=True)
    font = ImageFont.truetype(r"C:\Windows\Fonts\msyh.ttc", 34)
    strips: list[Image.Image] = []
    manifest: dict[str, object] = {"source": "recorded CHOREO MuJoCo RGB frames", "sequences": {}}

    for sequence, (title, middle_action, middle_fractions) in SEQUENCES.items():
        episode = args.capture_root / "runtime" / "choreo" / f"choreo_{sequence}"
        sources = [
            (episode / f"skill_001_{WALK}" / "execution.mp4", 0.25),
            (episode / f"skill_001_{WALK}" / "execution.mp4", 0.70),
            (episode / f"skill_002_{middle_action}" / "execution.mp4", middle_fractions[0]),
            (episode / f"skill_002_{middle_action}" / "execution.mp4", middle_fractions[1]),
            (episode / f"skill_003_{WALK}" / "execution.mp4", 0.25),
            (episode / f"skill_003_{WALK}" / "execution.mp4", 0.70),
        ]
        cutouts: list[Image.Image] = []
        source_records = []
        for number, (video, fraction) in enumerate(sources, 1):
            frame, index, count = read_frame(video, fraction)
            cutout = robot_cutout(frame)
            cutout.save(keyframe_dir / f"{sequence}_{number:02d}.png")
            cutouts.append(cutout)
            source_records.append(
                {
                    "video": str(video.resolve()),
                    "video_sha256": sha256(video),
                    "frame_index": index,
                    "frame_count": count,
                }
            )
        strip = build_strip(title, cutouts, font)
        strip_path = args.output_dir / f"{sequence}_6frames.png"
        strip.save(strip_path)
        strips.append(strip)
        manifest["sequences"][sequence] = {"output": str(strip_path.resolve()), "frames": source_records}

    overview = Image.new("RGB", (1640, 1530), "white")
    for row, strip in enumerate(strips):
        overview.paste(strip, (0, row * 510))
    overview_path = args.output_dir / "choreo_three_sequences.png"
    overview.save(overview_path)
    manifest["overview"] = str(overview_path.resolve())
    side_view_path = build_side_view_sequence(args.output_dir)
    manifest["side_view_sequence"] = {
        "output": str(side_view_path.resolve()),
        "provenance": "MuJoCo screenshots of the executed walk and horse-stance SkillMotion qpos with a root-yaw-following side camera",
    }
    if args.pose_strip_dir:
        clean_path = build_pose_reference_montage(args.pose_strip_dir, args.output_dir, font)
        manifest["clean_pose_reference"] = {
            "output": str(clean_path.resolve()),
            "provenance": "reference-pose renders for the executed SkillMotion inputs; not recorded RGB frames",
        }
    (args.output_dir / "montage_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    assert overview.size == (1640, 1530)
    print(overview_path.resolve())


if __name__ == "__main__":
    main()
