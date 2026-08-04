from __future__ import annotations

from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import yaml


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.canonical import CanonicalReference, CanonicalRobotState
from execution_runtime.metrics import SegmentMetrics
from execution_runtime.orchestrator import HarnessOrchestrator
from execution_runtime.tracker.adapter import load_tracker_spec
from execution_runtime.tracker.external import (
    ExternalTrackerAdapter,
    G1_23_JOINT_NAMES,
    G1_29_JOINT_NAMES,
    reference_to_g1_29,
)
from execution_runtime.tracker.gmt_runner import RunnerTrackResult
from execution_runtime.tracker.registry import (
    CompatibilityMatrix,
    TrackerFactory,
    TrackerRegistry,
    TrackerRouter,
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _state(marker: float = 0.0) -> CanonicalRobotState:
    return CanonicalRobotState(
        root_pos=np.array([marker, 0.0, 0.8], np.float32),
        root_quat=np.array([1.0, 0.0, 0.0, 0.0], np.float32),
        dof_pos=np.full(23, marker, np.float32),
        root_lin_vel=np.zeros(3, np.float32),
        root_ang_vel=np.zeros(3, np.float32),
        dof_vel=np.zeros(23, np.float32),
    )


def _reference() -> CanonicalReference:
    return CanonicalReference(
        fps=25.0,
        root_pos=np.array([[0.0, 0.0, 0.8], [0.1, 0.0, 0.8]], np.float32),
        root_rot=np.array([[0.0, 0.0, 0.0, 1.0]] * 2, np.float32),
        dof_pos=np.stack(
            [np.arange(23, dtype=np.float32), np.arange(23, dtype=np.float32) + 1.0]
        ),
    )


def _metrics(value: float = 0.1) -> SegmentMetrics:
    return SegmentMetrics(value, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0, 1)


def _real_sonic_smoke(profile) -> dict:
    manifest = json.loads(
        (
            REPO_ROOT
            / "experiments/main_table/data/component_common_motion_manifest.json"
        ).read_text(encoding="utf-8")
    )
    clip = manifest["clips"][0]
    qpos = np.load(REPO_ROOT / clip["qpos_path"])[:31].astype(np.float32)
    qpos[:, :2] -= qpos[0, :2]
    qpos[:, 3:7] /= np.clip(
        np.linalg.norm(qpos[:, 3:7], axis=1, keepdims=True), 1e-8, None
    )
    reference = CanonicalReference(
        fps=float(clip["fps"]),
        root_pos=qpos[:, :3],
        root_rot=qpos[:, 3:7],
        dof_pos=qpos[:, 7:30],
    )
    adapter = ExternalTrackerAdapter(profile, REPO_ROOT)
    try:
        initialization = adapter.initialize()
        result = adapter.track(reference)
    finally:
        adapter.close()
    assert initialization["contract_verified"]
    assert result.success
    assert result.num_frames == 51
    assert np.isfinite(result.metrics.maje)
    assert result.metrics.foot_sliding_mean_mps <= 0.20
    assert result.metrics.joint_limit_violation_frame_ratio <= 0.001
    return {
        "asset_id": clip["asset_id"],
        "frames": result.num_frames,
        "maje": result.metrics.maje,
        "foot_sliding_mean_mps": result.metrics.foot_sliding_mean_mps,
        "joint_limit_violation_frame_ratio": (
            result.metrics.joint_limit_violation_frame_ratio
        ),
        "success": result.success,
    }


class FakeAdapter:
    def __init__(self, success: bool, state: CanonicalRobotState):
        self.success = success
        self.state = state
        self.reset_fingerprints = []
        self.track_kwargs = []

    def initialize(self):
        return {"initialized": True, "actual_dimensions": {}}

    def reset(self, state):
        self.state = state
        self.reset_fingerprints.append(np.asarray(state.dof_pos).tobytes())

    def get_state(self):
        return self.state

    def track(self, reference, **kwargs):
        self.track_kwargs.append(kwargs)
        return RunnerTrackResult(
            success=self.success,
            num_frames=2,
            failed_reason=None if self.success else "real_playback_failed",
            metrics=_metrics(),
            diagnostics={
                "tracker_report": {
                    "fell": not self.success,
                    "early_terminated": False,
                }
            },
        )


class FakeFactory:
    def __init__(self, adapters):
        self.adapters = adapters

    def create(self, tracker_id):
        return self.adapters[tracker_id]

    def close(self):
        pass


def main() -> None:
    profiles = {
        path.stem: load_tracker_spec(str(path))
        for path in sorted((REPO_ROOT / "configs/trackers").glob("*.yaml"))
    }
    assert len(profiles) == 6
    for profile in profiles.values():
        for value, expected in (
            (profile.checkpoint, profile.checkpoint_sha256),
            (profile.secondary_checkpoint, profile.secondary_checkpoint_sha256),
        ):
            if value:
                checkpoint = (REPO_ROOT / value).resolve()
                assert _sha256(checkpoint) == expected
        assert profile.root_quaternion_order == "wxyz"
        assert profile.root_position_convention == "world"

    converted = reference_to_g1_29(_reference(), 50.0)
    assert converted["qpos"].shape == (3, 36)
    assert converted["qvel"].shape == (3, 35)
    assert converted["qpos"][0, 3:7].tolist() == [1.0, 0.0, 0.0, 0.0]
    names = list(converted["joint_names"])
    for source_index, name in enumerate(G1_23_JOINT_NAMES):
        target_index = G1_29_JOINT_NAMES.index(name)
        assert converted["qpos"][0, 7 + target_index] == source_index
    wrist_indices = [
        G1_29_JOINT_NAMES.index(name)
        for name in G1_29_JOINT_NAMES
        if "wrist_" in name
    ]
    assert np.all(converted["qpos"][:, 7 + np.asarray(wrist_indices)] == 0.0)

    gmt = profiles["gmt_g1"]
    open_track = profiles["opentrack_g1"]
    twist_blocked = replace(profiles["twist2_g1"], enabled=False, status="blocked")
    sonic = profiles["sonic_g1"]
    full_registry = TrackerRegistry(profiles.values())
    assert full_registry.default_tracker_id == "gmt_g1"
    assert "sonic_g1" in [
        profile.name for profile in full_registry.eligible("locomotion")
    ]
    factory = TrackerFactory(full_registry, repo_root=REPO_ROOT, gmt_runner=None)
    for tracker_id in ("sonic_g1", "holomotion_g1", "hact_g1"):
        assert isinstance(factory.create(tracker_id), ExternalTrackerAdapter)
    factory.close()
    sonic_blocked = replace(sonic, enabled=False, status="blocked")
    registry = TrackerRegistry([gmt, open_track, twist_blocked, sonic_blocked])
    assert [profile.name for profile in registry.eligible("locomotion")] == [
        "gmt_g1",
        "opentrack_g1",
    ]
    assert registry.rank("locomotion", {})[0].name == "gmt_g1"
    orchestrator = object.__new__(HarnessOrchestrator)
    for action_id, category in (
        ("0025_kicking1_stageii", "dynamic"),
        ("0022_throwing_hard1_stageii", "dynamic"),
        ("0015_sitting1_stageii", "expressive"),
        ("0027_circle_walk_stageii", "locomotion"),
    ):
        segment = type(
            "Segment",
            (),
            {
                "skill_name": action_id,
                "metadata": {
                    "motion_source": {
                        "action_id": action_id,
                        "asset_id": "sample",
                        "role": {"skill_type": "full_body"},
                    }
                },
            },
        )()
        assert orchestrator._tracker_context(segment)["category"] == category

    with tempfile.TemporaryDirectory(prefix="humaskill_tracker_validation_") as temporary:
        matrix = CompatibilityMatrix(Path(temporary) / "matrix.json")
        fingerprint = "skill-v1"
        matrix.update(
            asset_id="skill",
            action_id="walk",
            fingerprint=fingerprint,
            profile=open_track,
            report={
                "completed": True,
                "fell": False,
                "tracking_error_mean": 0.05,
                "foot_slip_mean_mps": 0.02,
            },
        )
        records = matrix.records("skill", fingerprint)
        assert registry.rank("locomotion", records)[0].name == "opentrack_g1"
        stale_open = replace(open_track, checkpoint_sha256="0" * 64)
        stale_registry = TrackerRegistry([gmt, stale_open, twist_blocked])
        assert stale_registry.rank("locomotion", records)[0].name == "gmt_g1"

        initial = _state(0.25)
        failed = FakeAdapter(False, _state())
        passed = FakeAdapter(True, initial)
        router = TrackerRouter(
            registry,
            FakeFactory({"gmt_g1": passed, "opentrack_g1": failed}),
            CompatibilityMatrix(Path(temporary) / "fallback.json"),
        )
        router.initialize()
        router.reset(initial)
        result = router.track(
            _reference(),
            future_reference=_reference(),
            tracker_context={
                "asset_id": "fallback_skill",
                "action_id": "kick",
                "category": "locomotion",
                "preferred_tracker": "opentrack_g1",
            },
        )
        assert result.success
        attempts = result.diagnostics["tracker_report"]["attempts"]
        assert [attempt["tracker_id"] for attempt in attempts] == [
            "opentrack_g1",
            "gmt_g1",
        ]
        assert failed.reset_fingerprints == passed.reset_fingerprints[-1:]
        assert "future_reference" in failed.track_kwargs[0]

        all_failed = TrackerRouter(
            registry,
            FakeFactory(
                {
                    "gmt_g1": FakeAdapter(False, initial),
                    "opentrack_g1": FakeAdapter(False, initial),
                }
            ),
            CompatibilityMatrix(Path(temporary) / "all_failed.json"),
        )
        all_failed.initialize()
        all_failed.reset(initial)
        failed_result = all_failed.track(
            _reference(),
            tracker_context={
                "asset_id": "all_failed",
                "action_id": "kick",
                "category": "locomotion",
            },
        )
        assert not failed_result.success
        assert len(failed_result.diagnostics["tracker_report"]["attempts"]) == 2

        # Real negative evidence: the actual OpenTrack checkpoint must reject a
        # profile that lies about its observation contract.
        bad_profile = yaml.safe_load(
            (REPO_ROOT / "configs/trackers/opentrack_g1.yaml").read_text(encoding="utf-8")
        )
        bad_profile["observation_dimension"] = 161
        bad_path = Path(temporary) / "opentrack_bad.yaml"
        bad_path.write_text(yaml.safe_dump(bad_profile, sort_keys=False), encoding="utf-8")
        adapter = ExternalTrackerAdapter(load_tracker_spec(str(bad_path)), REPO_ROOT)
        try:
            try:
                adapter.initialize()
            except RuntimeError as exc:
                assert "observation_dimension: profile=161 actual=162" in str(exc)
            else:
                raise AssertionError("incompatible real checkpoint profile was accepted")
        finally:
            adapter.close()

    sonic_smoke = _real_sonic_smoke(sonic)
    print(
        json.dumps(
            {
                "profiles": sorted(profile.name for profile in profiles.values()),
                "conversion": "g1_23_to_29_and_25_to_50_hz_passed",
                "selection": "default_ranking_stale_records_disabled_and_fallback_passed",
                "negative_checkpoint_contract": "161_vs_162_rejected",
                "sonic_smoke": sonic_smoke,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
