"""Offline contract checks for the extended heterogeneous-source Table 5."""
from __future__ import annotations

import json
import copy
from pathlib import Path
import sys
import tempfile

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.benchmarks.run_table5_source_adapter import (
    DEFAULT_CONFIG,
    SOURCE_NAMES,
    _expand_cases,
    _load_config,
    aggregate,
)
from source_adapter.qpos.library_reimport import LibraryQposReimportAdapter
from source_adapter.skill import load_skill, save_skill
from source_adapter.trajectory_smoothing import (
    JointSmoothingConfig,
    smooth_dof_trajectory,
)
from execution_runtime.robot_state import ReferenceFrames
from execution_runtime.tracker.gmt_runner import _ReferenceSampler, _compile_video


def main() -> int:
    config = _load_config(DEFAULT_CONFIG)

    # Finite generated clips must hold their terminal pose in the policy's
    # future preview instead of exposing a discontinuous end-to-start wrap.
    frames = ReferenceFrames(
        fps=10.0,
        root_pos=np.asarray([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0], [0.2, 0.0, 1.0]], dtype=np.float32),
        root_rot=np.tile(np.asarray([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32), (3, 1)),
        dof_pos=np.asarray([[0.0, 0.0], [0.2, -0.1], [0.4, -0.2]], dtype=np.float32),
    )
    sampler = _ReferenceSampler(frames)
    held = sampler.sample(np.asarray([sampler.length + 0.05], dtype=np.float32), wrap=False)
    wrapped = sampler.sample(np.asarray([sampler.length + 0.05], dtype=np.float32), wrap=True)
    assert np.allclose(held[4][0], frames.dof_pos[-1])
    assert np.allclose(held[5][0], 0.0)
    assert not np.allclose(wrapped[4][0], frames.dof_pos[-1])

    # The shared adapter smoother must reduce temporal roughness and reserve a
    # margin from hard joint limits.
    rng = np.random.default_rng(20260814)
    time_axis = np.arange(120, dtype=np.float64) / 30.0
    noisy = np.stack(
        [0.3 * np.sin(2.0 * np.pi * time_axis) + 0.05 * rng.normal(size=120),
         -0.2 * np.cos(1.5 * np.pi * time_axis) + 0.05 * rng.normal(size=120)],
        axis=1,
    )
    smoothed, smoothing = smooth_dof_trajectory(
        noisy,
        fps=30.0,
        config=JointSmoothingConfig(cutoff_hz=3.0, joint_margin_rad=0.05),
        joint_names=["j0", "j1"],
        joint_limits={"j0": (-0.5, 0.5), "j1": (-0.5, 0.5)},
    )
    assert smoothing["after"]["max_abs_jerk_rad_s3"] < smoothing["before"]["max_abs_jerk_rad_s3"]
    assert float(smoothed.min()) >= -0.45 - 1e-6
    assert float(smoothed.max()) <= 0.45 + 1e-6

    # Video serialization follows the 50 Hz control loop rather than a stale
    # hard-coded 30 FPS container rate.
    with tempfile.TemporaryDirectory() as video_tmp:
        video_frames = [
            np.full((96, 96, 3), fill_value=index * 7, dtype=np.uint8)
            for index in range(20)
        ]
        video_path = _compile_video(
            video_frames,
            video_tmp,
            fps=50.0,
        )
        assert video_path and Path(video_path).is_file()
        import cv2

        capture = cv2.VideoCapture(str(video_path))
        actual_fps = float(capture.get(cv2.CAP_PROP_FPS))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        capture.release()
        assert abs(actual_fps - 50.0) <= 0.1
        assert frame_count == len(video_frames)
    groups = _expand_cases(config)
    library_root = REPO_ROOT / str(config["qpos_library"]["library_root"])
    actual_assets = sorted(path.parent.name for path in library_root.glob("sm_*/metadata.yaml"))
    case_assets = sorted(case["source_asset_id"] for case in groups["qpos"])
    assert case_assets == actual_assets
    assert sum(bool(case["execution_selected"]) for case in groups["qpos"]) == 256
    assert len(groups["rl_policy"]) == len(groups["diffusion"]) == 50
    for source in ("rl_policy", "diffusion"):
        assert sum(bool(case["video_selected"]) for case in groups[source]) == 5

    repeated = _load_config(DEFAULT_CONFIG)
    repeated_groups = _expand_cases(repeated)
    for source in SOURCE_NAMES:
        assert [case for case in groups[source] if case.get("execution_selected")] == [
            case for case in repeated_groups[source] if case.get("execution_selected")
        ]
        assert [case for case in groups[source] if case.get("video_selected")] == [
            case for case in repeated_groups[source] if case.get("video_selected")
        ]

    source_asset = groups["qpos"][0]["source_asset_id"]
    source = load_skill(str(library_root), source_asset)
    converted = LibraryQposReimportAdapter().convert(source, source_asset_id=source_asset)
    with tempfile.TemporaryDirectory() as tmp:
        entry = save_skill(converted, tmp)
        roundtrip = load_skill(tmp, entry.name)
        assert roundtrip.source.adapter == "LibraryQposReimportAdapter"
        assert roundtrip.source.metadata["source_asset_id"] == source_asset
        assert roundtrip.qpos.shape[1] == 30 and roundtrip.qvel.shape[1] == 29

    rows = []
    for source_name, cases in groups.items():
        for case in cases:
            video_selected = bool(case.get("video_selected"))
            rows.append(
                {
                    "case_id": case["id"],
                    "source": source_name,
                    "import_success": True,
                    "execution_selected": bool(case.get("execution_selected", True)),
                    "execution_success": (
                        True if case.get("execution_selected", True) else None
                    ),
                    "video_selected": video_selected,
                    "video_success": True if video_selected else None,
                    "video_path": f"fixture/{case['id']}.mp4" if video_selected else None,
                    "video_sha256": (
                        f"fixture-sha256-{case['id']}" if video_selected else None
                    ),
                    "processing_time_ms": 1.0,
                    "trajectory_quality": (
                        {
                            key: 0.5 * float(limit)
                            for key, limit in config["trajectory_quality"][source_name].items()
                        }
                        if source_name in {"rl_policy", "diffusion"}
                        else {}
                    ),
                }
            )
    metrics = aggregate(config, rows)
    assert metrics["result_cases"] == len(actual_assets) + 100
    assert metrics["all_thresholds_passed"]
    assert not metrics["failures"]
    for source in ("rl_policy", "diffusion"):
        assert metrics["per_source"][source]["video_content_unique"]
        assert metrics["per_source"][source]["video_unique_contents"] == 5

    duplicate_rows = [dict(row) for row in rows]
    selected_rl = [
        row for row in duplicate_rows
        if row["source"] == "rl_policy" and row["video_selected"]
    ]
    selected_rl[1]["video_sha256"] = selected_rl[0]["video_sha256"]
    duplicate_metrics = aggregate(config, duplicate_rows)
    assert not duplicate_metrics["per_source"]["rl_policy"]["video_content_unique"]
    assert not duplicate_metrics["per_source"]["rl_policy"]["threshold_passed"]
    assert not duplicate_metrics["all_thresholds_passed"]

    rough_rows = copy.deepcopy(rows)
    rough_rl = next(row for row in rough_rows if row["source"] == "rl_policy")
    rough_rl["trajectory_quality"]["max_abs_jerk_rad_s3"] = (
        2.0 * config["trajectory_quality"]["rl_policy"]["max_abs_jerk_rad_s3"]
    )
    rough_metrics = aggregate(config, rough_rows)
    assert not rough_metrics["per_source"]["rl_policy"]["trajectory_quality_passed"]
    assert not rough_metrics["all_thresholds_passed"]
    quality_failure = next(
        failure for failure in rough_metrics["failures"]
        if failure["case_id"] == rough_rl["case_id"]
    )
    assert quality_failure["stage"] == "trajectory_quality"

    print(
        json.dumps(
            {
                "library_reimports": len(actual_assets),
                "qpos_execution_sample": 256,
                "rl_cases": 50,
                "diffusion_cases": 50,
                "random_videos": {"rl_policy": 5, "diffusion": 5},
                "inventory_sha256": config["library_inventory_sha256"],
            },
            indent=2,
        )
    )
    print("Extended Table 5 contract validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
