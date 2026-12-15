"""Run GMT tracking visual review for imported Skill assets."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from fnmatch import fnmatch
import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Optional


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.robot_state import ReferenceFrames  # noqa: E402
from source_adapter.skill import Skill, load_skill  # noqa: E402
from source_adapter.qpos.g1_qpos_admission import (  # noqa: E402
    _build_runtime_metrics,
    _default_runner_factory,
    _load_yaml,
)


@dataclass
class ViewSkillAsset:
    asset_id: str
    action_id: str
    source_clip_id: str
    fps: float
    num_frames: int
    motion: Skill


def _split_patterns(value: Optional[str]) -> list[str]:
    if value in (None, ""):
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _matches_any(value: str, patterns: Iterable[str]) -> bool:
    patterns = list(patterns)
    if not patterns:
        return True
    return any(fnmatch(value, pattern) for pattern in patterns)


def _source_clip_id(metadata: dict) -> str:
    openhe = dict(metadata.get("openhe_import") or {})
    source_meta = dict(metadata.get("source_metadata") or {})
    return str(
        openhe.get("original_clip_id")
        or metadata.get("source_clip_id")
        or source_meta.get("source_clip_id")
        or metadata.get("source_original_file_name")
        or ""
    )


def discover_skill_assets(
    skill_root: str | Path,
    *,
    include: str = "*",
    exclude: Optional[str] = None,
    limit: Optional[int] = None,
    asset_id: Optional[str] = None,
) -> list[ViewSkillAsset]:
    root = Path(skill_root)
    include_patterns = _split_patterns(include) or ["*"]
    exclude_patterns = _split_patterns(exclude)
    entries: list[ViewSkillAsset] = []
    for entry_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        candidate_id = entry_dir.name
        if asset_id and candidate_id != asset_id:
            continue
        if not _matches_any(candidate_id, include_patterns):
            continue
        if exclude_patterns and _matches_any(candidate_id, exclude_patterns):
            continue
        if not (entry_dir / "metadata.yaml").exists() or not (entry_dir / "qpos.npy").exists():
            continue
        motion = load_skill(str(root), candidate_id)
        entries.append(
            ViewSkillAsset(
                asset_id=candidate_id,
                action_id=motion.name,
                source_clip_id=_source_clip_id(motion.source.metadata),
                fps=float(motion.fps),
                num_frames=int(motion.num_frames),
                motion=motion,
            )
        )
        if limit is not None and len(entries) >= int(limit):
            break
    return entries


def resolve_g1_model_path(config_path: str | Path = "configs/harness.yaml") -> Path:
    config = _load_yaml(config_path)
    gmt = dict(config.get("gmt") or {})
    runner = _default_runner_factory(config_path)(False)
    return runner._resolve_model_path()


def _reference_frames(asset: ViewSkillAsset) -> ReferenceFrames:
    motion = asset.motion
    return ReferenceFrames(
        fps=float(motion.fps),
        root_pos=motion.root_pos.astype("float32"),
        root_rot=motion.root_rot.astype("float32"),
        dof_pos=motion.dof_pos.astype("float32"),
        local_body_pos=(
            motion.local_body_pos.astype("float32")
            if motion.local_body_pos is not None
            else None
        ),
    )


def progress_label(
    asset: ViewSkillAsset,
    frame_idx: int,
    num_frames: int,
    step_metrics: Optional[Dict[str, Any]] = None,
    *,
    safety_status: str = "clear",
    completion_status: str = "tracking",
) -> str:
    step_metrics = dict(step_metrics or {})
    return (
        f"asset_id={asset.asset_id} action_id={asset.action_id} "
        f"source_clip_id={asset.source_clip_id or '-'} "
        f"frame={frame_idx + 1}/{num_frames} "
        f"track_err={float(step_metrics.get('maje', 0.0)):.4f} "
        f"root_h_err={float(step_metrics.get('root_height_error', 0.0)):.4f} "
        f"roll={float(step_metrics.get('base_roll', 0.0)):.3f} "
        f"pitch={float(step_metrics.get('base_pitch', 0.0)):.3f} "
        f"safety={safety_status} status={completion_status}"
    )


def run_tracking_review(
    asset: ViewSkillAsset,
    *,
    runner: Optional[Any] = None,
    runtime_config_path: str | Path = "configs/harness.yaml",
    speed: float = 1.0,
    console: bool = True,
) -> Dict[str, Any]:
    runtime_config = _load_yaml(runtime_config_path)
    active_runner = runner or _default_runner_factory(runtime_config_path)(True)
    setattr(active_runner, "render_realtime_rate", float(speed))
    active_runner.initialize()
    reference_frames = _reference_frames(asset)
    active_runner.reset_to_reference_frame(reference_frames)

    live_state: Dict[str, Any] = {
        "frame_idx": 0,
        "num_frames": 1,
        "last_step_metrics": {},
    }

    def _step_callback(*, step: int, num_steps: int, step_metrics: Dict[str, Any], status: str) -> None:
        live_state["frame_idx"] = int(step)
        live_state["num_frames"] = int(num_steps)
        live_state["last_step_metrics"] = dict(step_metrics)
        label = progress_label(
            asset,
            int(step),
            int(num_steps),
            step_metrics,
            safety_status="clear",
            completion_status=status,
        )
        split_viewer = getattr(active_runner, "split_viewer", None)
        if split_viewer is not None and hasattr(split_viewer, "set_label"):
            split_viewer.set_label(label)
        if console:
            print(f"\r{label}", end="", flush=True)

    track_result = active_runner.track(
        reference_frames,
        capture_step_trace=True,
        segment_label=progress_label(asset, 0, max(1, asset.num_frames)),
        step_callback=_step_callback,
    )
    final_state = active_runner.get_robot_state() if hasattr(active_runner, "get_robot_state") else None
    validation_metrics = _build_runtime_metrics(
        track_result,
        reference_frames,
        asset.motion,
        runtime_config,
        final_state=final_state,
    )
    final_status = str(validation_metrics.get("clip_completion_status") or "failed")
    safety_status = str(validation_metrics.get("safety_trigger_status") or "clear")
    last_step_trace = list((getattr(track_result, "diagnostics", None) or {}).get("step_trace") or [])
    last_step_metrics = dict(last_step_trace[-1] if last_step_trace else live_state["last_step_metrics"])
    final_label = progress_label(
        asset,
        max(0, int(getattr(track_result, "num_frames", 1)) - 1),
        max(1, int(getattr(track_result, "num_frames", 1))),
        last_step_metrics,
        safety_status=safety_status,
        completion_status=final_status,
    )
    split_viewer = getattr(active_runner, "split_viewer", None)
    if split_viewer is not None and hasattr(split_viewer, "set_label"):
        split_viewer.set_label(final_label)
    if console:
        print(f"\r{final_label}")
    return {
        "track_result": track_result,
        "validation_metrics": validation_metrics,
        "final_status": final_status,
        "safety_status": safety_status,
        "last_step_metrics": last_step_metrics,
    }


def _pause_prompt() -> bool:
    response = input("Press Enter for next asset, or 'q' to quit: ").strip().lower()
    return response != "q"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill-root", required=True)
    parser.add_argument("--include", default="*")
    parser.add_argument("--exclude", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--asset-id", default=None)
    parser.add_argument("--pause", action="store_true")
    parser.add_argument("--loop", action="store_true")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--runtime-config", default="configs/harness.yaml")
    args = parser.parse_args()

    if args.speed <= 0.0:
        raise ValueError("--speed must be positive")

    assets = discover_skill_assets(
        args.skill_root,
        include=args.include,
        exclude=args.exclude,
        limit=args.limit,
        asset_id=args.asset_id,
    )
    if not assets:
        raise ValueError("No matching Skill assets found")

    print(f"Loaded model: {resolve_g1_model_path(args.runtime_config)}")
    print(f"Discovered {len(assets)} assets")
    runner = _default_runner_factory(args.runtime_config)(True)
    keep_running = True
    try:
        while keep_running:
            for asset in assets:
                print(
                    f"\nViewing {asset.asset_id} | action_id={asset.action_id} | "
                    f"source_clip_id={asset.source_clip_id or '-'} | fps={asset.fps:.2f}"
                )
                result = run_tracking_review(
                    asset,
                    runner=runner,
                    runtime_config_path=args.runtime_config,
                    speed=args.speed,
                    console=True,
                )
                print(
                    f"Final: status={result['final_status']} safety={result['safety_status']} "
                    f"track_err={result['validation_metrics'].get('tracking_error_mean')} "
                    f"root_h_err={result['validation_metrics'].get('root_height_deviation')}"
                )
                if args.pause and not _pause_prompt():
                    keep_running = False
                    break
            if not args.loop:
                break
    finally:
        split_viewer = getattr(runner, "split_viewer", None)
        if split_viewer is not None and hasattr(split_viewer, "close"):
            split_viewer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
