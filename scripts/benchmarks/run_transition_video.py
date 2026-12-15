"""Record and compose a paper-quality same-task Table 3 comparison video."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.transition.run import (  # noqa: E402
    CHOREO_PROFILES,
    LABELS,
    METHODS,
    MethodRunner,
    append_jsonl,
    frozen_prompt_agent,
    load_benchmark,
    plan_prompt_actions,
    write_json,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def concatenate(paths: list[Path], output_path: Path) -> dict[str, Any]:
    import cv2

    writer = None
    frame_count = 0
    width = height = 0
    fps = 30.0
    for path in paths:
        capture = cv2.VideoCapture(str(path))
        if not capture.isOpened():
            capture.release()
            continue
        if writer is None:
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            source_fps = float(capture.get(cv2.CAP_PROP_FPS))
            fps = source_fps if source_fps > 0 else 30.0
            writer = cv2.VideoWriter(
                str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[1] != width or frame.shape[0] != height:
                frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
            writer.write(frame)
            frame_count += 1
        capture.release()
    if writer is not None:
        writer.release()
    return {
        "path": str(output_path.relative_to(ROOT)) if output_path.exists() else None,
        "sha256": sha256(output_path) if output_path.exists() else None,
        "frames": frame_count,
        "fps": fps,
        "width": width,
        "height": height,
    }


def find_trial_dir(method_root: Path, task_id: str) -> Path:
    matches = []
    for manifest in method_root.glob("trial_*/trial_manifest.json"):
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        if task_id in str(payload.get("task_id") or ""):
            matches.append(manifest.parent)
    if len(matches) != 1:
        raise RuntimeError(f"expected one runtime trial for {task_id}, found {len(matches)}")
    return matches[0]


def segment_videos(trial_dir: Path) -> list[Path]:
    execution_log = json.loads((trial_dir / "execution_log.json").read_text(encoding="utf-8"))
    paths = []
    for result in execution_log:
        value = result.get("video_path")
        if value and Path(value).is_file():
            paths.append(Path(value))
            continue
        log_path = result.get("log_path")
        fallback = Path(log_path).parent / "execution.mp4" if log_path else None
        if fallback is not None and fallback.is_file():
            paths.append(fallback)
    return paths


def wrap_text(draw: Any, text: str, font: Any, width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        box = draw.textbbox((0, 0), candidate, font=font)
        if current and box[2] - box[0] > width:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def compose(summary: dict[str, Any], output_path: Path) -> dict[str, Any]:
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont

    width, height, fps = 1920, 1080, 30.0
    cell_width, cell_height = width // 3, height // 2
    title_height = 54
    try:
        font_title = ImageFont.truetype("DejaVuSans-Bold.ttf", 28)
        font_body = ImageFont.truetype("DejaVuSans.ttf", 22)
        font_small = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font_title = font_body = font_small = ImageFont.load_default()

    # Stream one frame per method instead of retaining every decoded frame in
    # RAM.  A five-way 1080p comparison can otherwise consume many gigabytes
    # and leave a truncated MP4 when the process is killed.
    captures: dict[str, Any] = {}
    frame_counts: dict[str, int] = {}
    source_fps: dict[str, float] = {}
    source_positions: dict[str, int] = {}
    last_frames: dict[str, Any] = {}
    exhausted: set[str] = set()
    for method in METHODS:
        value = summary["methods"][method]["video"].get("path")
        if not value:
            continue
        capture = cv2.VideoCapture(str(ROOT / value))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"unable to decode method video: {method}: {value}")
        captures[method] = capture
        frame_counts[method] = max(0, int(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        measured_fps = float(capture.get(cv2.CAP_PROP_FPS))
        source_fps[method] = measured_fps if measured_fps > 0.0 else fps
        source_positions[method] = -1
    # The method videos are normally recorded at 50 FPS while the paper grid
    # is delivered at 30 FPS.  Drive composition by presentation time rather
    # than source frame number; otherwise retaining all 50-FPS frames and
    # tagging them as 30 FPS slows the comparison down by 50/30.
    max_duration_s = max(
        (
            frame_counts[method] / source_fps[method]
            for method in captures
            if frame_counts[method] > 0
        ),
        default=1.0 / fps,
    )
    total_frames = max(1, int(np.ceil(max_duration_s * fps)))
    staging_path = output_path.with_name(f"{output_path.stem}.mp4v.staging.mp4")
    writer = cv2.VideoWriter(
        str(staging_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )
    ordered_cells = [None, *METHODS]
    try:
        for frame_index in range(total_frames):
            canvas = np.full((height, width, 3), (248, 250, 252), dtype=np.uint8)
            for cell_index, method in enumerate(ordered_cells):
                row, column = divmod(cell_index, 3)
                x0, y0 = column * cell_width, row * cell_height
                if method is None:
                    panel = Image.fromarray(
                        canvas[y0:y0 + cell_height, x0:x0 + cell_width]
                    )
                    draw = ImageDraw.Draw(panel)
                    draw.text(
                        (28, 26), "Table 3 Transition",
                        fill=(6, 116, 135), font=font_title,
                    )
                    y = 82
                    for line in wrap_text(
                        draw, summary["prompt"], font_body, cell_width - 56
                    ):
                        draw.text((28, y), line, fill=(30, 41, 59), font=font_body)
                        y += 32
                    y += 20
                    draw.text(
                        (28, y), "Frozen action sequence",
                        fill=(6, 116, 135), font=font_body,
                    )
                    y += 38
                    for index, action_id in enumerate(summary["action_ids"], 1):
                        draw.text(
                            (36, y), f"{index}. {action_id}",
                            fill=(51, 65, 85), font=font_small,
                        )
                        y += 27
                    y = cell_height - 112
                    draw.text(
                        (28, y), "Same initial state / GMT / seed / camera",
                        fill=(80, 96, 115), font=font_small,
                    )
                    draw.text(
                        (28, y + 28), "Native timing; completed videos hold final frame",
                        fill=(80, 96, 115), font=font_small,
                    )
                    canvas[y0:y0 + cell_height, x0:x0 + cell_width] = np.asarray(panel)
                    continue

                info = summary["methods"][method]
                capture = captures.get(method)
                if capture is not None and method not in exhausted:
                    target_source_index = min(
                        frame_counts[method] - 1,
                        int((frame_index / fps) * source_fps[method]),
                    )
                    while source_positions[method] < target_source_index:
                        ok, decoded = capture.read()
                        if not ok:
                            exhausted.add(method)
                            break
                        source_positions[method] += 1
                        last_frames[method] = decoded
                source = last_frames.get(method)
                if source is not None:
                    source = cv2.resize(
                        source,
                        (cell_width, cell_height - title_height),
                        interpolation=cv2.INTER_AREA,
                    )
                    canvas[
                        y0 + title_height:y0 + cell_height, x0:x0 + cell_width
                    ] = source
                else:
                    canvas[
                        y0 + title_height:y0 + cell_height, x0:x0 + cell_width
                    ] = (215, 220, 226)
                panel = Image.fromarray(
                    canvas[y0:y0 + title_height, x0:x0 + cell_width]
                )
                draw = ImageDraw.Draw(panel)
                status = "PASS" if info["record"].get("sequence_success") else "FAIL"
                color = (22, 134, 84) if status == "PASS" else (185, 28, 28)
                draw.text((16, 10), LABELS[method], fill=(30, 41, 59), font=font_body)
                draw.text((cell_width - 84, 10), status, fill=color, font=font_body)
                canvas[y0:y0 + title_height, x0:x0 + cell_width] = np.asarray(panel)
            writer.write(canvas)
    finally:
        writer.release()
        for capture in captures.values():
            capture.release()

    # Use the bundled ffmpeg binary when available so the deliverable is H.264/yuv420p.
    codec = "mp4v"
    compatible: dict[str, Any] | None = None
    try:
        import subprocess

        try:
            import imageio_ffmpeg

            ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
        except ImportError:
            ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError("no imageio-ffmpeg package or system ffmpeg executable")
        temporary = output_path.with_suffix(".h264.tmp.mp4")
        subprocess.run(
            [
                ffmpeg, "-y", "-i", str(staging_path),
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "18",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(temporary),
            ],
            check=True,
            capture_output=True,
        )
        subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(temporary), "-f", "null", "-"],
            check=True,
            capture_output=True,
        )
        temporary.replace(output_path)
        staging_path.unlink(missing_ok=True)
        codec = "h264"

        # Keep the 1080p paper master, and also emit a deliberately conservative
        # browser/Feishu-compatible deliverable.  Baseline profile, yuv420p,
        # 720p, 30 FPS and a front-loaded moov atom avoid the most common blank
        # player / unsupported-profile failures.
        compatible_path = output_path.with_name(f"{output_path.stem}_compat.mp4")
        compatible_temporary = output_path.with_name(
            f"{output_path.stem}.compat.h264.tmp.mp4"
        )
        subprocess.run(
            [
                ffmpeg, "-y", "-i", str(output_path),
                "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000",
                "-vf", "scale=1280:720:flags=lanczos,fps=30",
                "-map", "0:v:0", "-map", "1:a:0",
                "-c:v", "libx264", "-profile:v", "baseline",
                "-level:v", "3.1", "-preset", "medium", "-crf", "23",
                "-tag:v", "avc1", "-maxrate", "4M", "-bufsize", "8M",
                "-x264-params", "cabac=0:ref=1:bframes=0:keyint=60:min-keyint=60:scenecut=0",
                "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "64k",
                "-shortest", "-movflags", "+faststart", "-brand", "mp42",
                str(compatible_temporary),
            ],
            check=True,
            capture_output=True,
        )
        # A successful encode is insufficient evidence: force a complete decode
        # so truncated or otherwise unreadable MP4s never enter the manifest as
        # verified deliverables.
        subprocess.run(
            [ffmpeg, "-v", "error", "-i", str(compatible_temporary), "-f", "null", "-"],
            check=True,
            capture_output=True,
        )
        compatible_temporary.replace(compatible_path)
        compatible = {
            "path": str(compatible_path.relative_to(ROOT)),
            "sha256": sha256(compatible_path),
            "frames": total_frames,
            "fps": 30.0,
            "width": 1280,
            "height": 720,
            "codec": "h264_constrained_baseline",
            "pixel_format": "yuv420p",
            "faststart": True,
            "full_decode_verified": True,
        }
    except Exception as exc:
        summary.setdefault("warnings", []).append(f"H.264 transcode unavailable: {exc}")
        if not output_path.exists() and staging_path.exists():
            staging_path.replace(output_path)
    result = {
        "path": str(output_path.relative_to(ROOT)),
        "sha256": sha256(output_path),
        "frames": total_frames,
        "fps": fps,
        "width": width,
        "height": height,
        "codec": codec,
    }
    if compatible is not None:
        result["compatible"] = compatible
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--choreo-profile", choices=CHOREO_PROFILES, default="adaptive_v1"
    )
    parser.add_argument(
        "--protocol",
        choices=("transition_only", "full_system"),
        default="transition_only",
    )
    parser.add_argument(
        "--asset-overrides",
        type=Path,
        help="JSON action_id -> admitted asset_id mapping applied only to CHOREO",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/transition/video")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--compose-only", action="store_true",
        help="reuse preserved runtime MP4s in an existing output directory",
    )
    args = parser.parse_args()
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    if args.compose_only:
        manifest_path = output_dir / "video_manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"missing existing video manifest: {manifest_path}")
        summary = json.loads(manifest_path.read_text(encoding="utf-8"))
        for method in METHODS:
            trial_dir = find_trial_dir(output_dir / "runtime" / method, f"{method}_{args.task_id}")
            paths = segment_videos(trial_dir)
            video = concatenate(paths, output_dir / f"{method}.mp4")
            if not paths or int(video.get("frames") or 0) <= 0:
                raise RuntimeError(
                    f"no decodable MuJoCo frames for {method} / {args.task_id}"
                )
            summary["methods"][method]["segment_videos"] = [
                str(path.relative_to(ROOT)) for path in paths
            ]
            summary["methods"][method]["video"] = video
        summary.pop("warnings", None)
        summary["composite_video"] = compose(
            summary, output_dir / "table3_transition_comparison.mp4"
        )
        write_json(manifest_path, summary)
        print(json.dumps(summary["composite_video"], indent=2))
        return 0
    if output_dir.exists() and any(output_dir.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"non-empty output directory: {output_dir}; pass --overwrite")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tasks, _ = load_benchmark()
    task = next((item for item in tasks if item["task_id"] == args.task_id), None)
    if task is None:
        raise SystemExit(f"unknown task: {args.task_id}")
    action_ids = plan_prompt_actions(frozen_prompt_agent(), task["prompt"])
    runtime_task = {key: value for key, value in task.items() if key != "gold_action_ids"}
    all_actions = set(action_ids)
    asset_overrides = (
        json.loads(args.asset_overrides.read_text(encoding="utf-8"))
        if args.asset_overrides is not None
        else {}
    )
    worker_dir = output_dir / "workers" / "video"
    os.environ["HUMASKILL_RECORD"] = "1"
    os.environ["HUMASKILL_RECORD_VIEW"] = "robot_side"
    summary: dict[str, Any] = {
        "task_id": args.task_id,
        "prompt": task["prompt"],
        "action_ids": action_ids,
        "seed": 20260726,
        "choreo_profile": args.choreo_profile,
        "protocol": args.protocol,
        "choreo_asset_overrides": asset_overrides,
        "methods": {},
    }
    for method in METHODS:
        runner = MethodRunner(
            method,
            args.device,
            output_dir,
            worker_dir,
            all_actions,
            choreo_profile=args.choreo_profile,
            protocol=args.protocol,
            asset_overrides=asset_overrides if method == "choreo" else None,
        )
        try:
            record = runner.execute(runtime_task, action_ids)
            record["evaluator_gold_action_ids"] = list(task["gold_action_ids"])
        finally:
            runner.close()
        append_jsonl(output_dir / "raw_trials.jsonl", record)
        trial_dir = find_trial_dir(output_dir / "runtime" / method, f"{method}_{args.task_id}")
        paths = segment_videos(trial_dir)
        video = concatenate(paths, output_dir / f"{method}.mp4")
        if not paths or int(video.get("frames") or 0) <= 0:
            raise RuntimeError(
                f"no decodable MuJoCo frames for {method} / {args.task_id}"
            )
        summary["methods"][method] = {
            "record": record,
            "segment_videos": [str(path.relative_to(ROOT)) for path in paths],
            "video": video,
        }
    summary["composite_video"] = compose(summary, output_dir / "table3_transition_comparison.mp4")
    write_json(output_dir / "video_manifest.json", summary)
    print(json.dumps(summary["composite_video"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
