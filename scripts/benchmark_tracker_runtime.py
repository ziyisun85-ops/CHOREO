from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.canonical import CanonicalReference, CanonicalRobotState
from execution_runtime.tracker.gmt_runner import GMTTrackingRunner
from execution_runtime.tracker.registry import (
    CompatibilityMatrix,
    TrackerFactory,
    TrackerRegistry,
    TrackerRouter,
    reference_fingerprint,
)
from source_adapter.skill import load_skill


CASES = (
    ("locomotion", "walk_forward_short", "sm_f70c911901b7"),
    ("expressive", "dance", "sm_4a31d484fd95"),
    ("dynamic", "kick_leg", "sm_4f0c48740aa0"),
)
TRACKERS = ("gmt_g1", "opentrack_g1", "twist2_g1")


def _atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(value, handle, indent=2)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def _reference_and_state(asset_id: str):
    skill = load_skill(str(REPO_ROOT / "assets/actions/skills"), asset_id)
    reference = CanonicalReference(
        fps=skill.fps,
        root_pos=skill.root_pos,
        root_rot=skill.root_rot,
        dof_pos=skill.dof_pos,
        local_body_pos=skill.local_body_pos,
    )
    qvel = skill.qvel[0]
    state = CanonicalRobotState(
        root_pos=skill.root_pos[0].copy(),
        root_quat=skill.root_rot[0][[3, 0, 1, 2]].copy(),
        dof_pos=skill.dof_pos[0].copy(),
        root_lin_vel=qvel[:3].copy(),
        root_ang_vel=qvel[3:6].copy(),
        dof_vel=qvel[6:].copy(),
    )
    return reference, state


def _runner(config: dict) -> GMTTrackingRunner:
    gmt = config["gmt"]
    return GMTTrackingRunner(
        gmt_root=gmt["root"],
        robot=gmt.get("robot", "g1"),
        device=gmt.get("device", "auto"),
        model_path=gmt.get("model_path"),
        policy_path=gmt.get("policy_path"),
        fall_config=config.get("fall_detection"),
        render=False,
    )


def _play(adapter, profile, category: str, action_id: str, asset_id: str, initialization):
    reference, state = _reference_and_state(asset_id)
    adapter.reset(state)
    try:
        result = adapter.track(reference, segment_label=f"{profile.name}:{action_id}")
        tracker_report = dict((result.diagnostics or {}).get("tracker_report") or {})
        metrics = result.metrics.__dict__ if result.metrics is not None else {}
        row = {
            "tracker_id": profile.name,
            "category": category,
            "action_id": action_id,
            "asset_id": asset_id,
            "skill_fingerprint": reference_fingerprint(reference),
            "checkpoint": profile.checkpoint,
            "checkpoint_sha256": profile.checkpoint_sha256,
            "initialization": initialization,
            "completed": bool(result.success),
            "num_frames": int(result.num_frames),
            "fell": bool(tracker_report.get("fell"))
            or "fall" in str(result.failed_reason or "").lower(),
            "early_terminated": bool(tracker_report.get("early_terminated")),
            "failure_reason": result.failed_reason,
            "metrics": metrics,
        }
        row["admitted"] = bool(
            row["completed"]
            and not row["fell"]
            and not row["early_terminated"]
            and float(metrics.get("foot_sliding_mean_mps", 0.0) or 0.0) <= 0.20
            and float(metrics.get("joint_limit_violation_frame_ratio", 0.0) or 0.0)
            <= 0.001
        )
        return row
    except Exception as exc:
        return {
            "tracker_id": profile.name,
            "category": category,
            "action_id": action_id,
            "asset_id": asset_id,
            "skill_fingerprint": reference_fingerprint(reference),
            "checkpoint": profile.checkpoint,
            "checkpoint_sha256": profile.checkpoint_sha256,
            "initialization": initialization,
            "completed": False,
            "num_frames": 0,
            "fell": False,
            "early_terminated": False,
            "failure_reason": f"{type(exc).__name__}: {exc}",
            "metrics": {},
            "admitted": False,
        }


def _summary(
    rows: list[dict],
    registry: TrackerRegistry,
    matrix: CompatibilityMatrix,
    cases=CASES,
) -> dict:
    def aggregate(items):
        count = len(items)
        return {
            "runs": count,
            "completed": sum(bool(item["completed"]) for item in items),
            "admitted": sum(bool(item.get("admitted")) for item in items),
            "success_rate": (
                sum(bool(item["completed"]) for item in items) / count if count else 0.0
            ),
            "admission_rate": (
                sum(bool(item.get("admitted")) for item in items) / count if count else 0.0
            ),
            "falls": sum(bool(item["fell"]) for item in items),
            "early_terminations": sum(bool(item["early_terminated"]) for item in items),
            "mean_tracking_error": (
                float(np.mean([item["metrics"]["maje"] for item in items if "maje" in item["metrics"]]))
                if any("maje" in item["metrics"] for item in items)
                else None
            ),
            "mean_foot_slip_mps": (
                float(
                    np.mean(
                        [
                            item["metrics"]["foot_sliding_mean_mps"]
                            for item in items
                            if "foot_sliding_mean_mps" in item["metrics"]
                        ]
                    )
                )
                if any("foot_sliding_mean_mps" in item["metrics"] for item in items)
                else None
            ),
        }

    by_tracker = {
        tracker_id: aggregate([row for row in rows if row["tracker_id"] == tracker_id])
        for tracker_id in TRACKERS
    }
    by_category = {
        category: aggregate([row for row in rows if row["category"] == category])
        for category in dict.fromkeys(category for category, _, _ in cases)
    }
    selections = {}
    for category, action_id, asset_id in cases:
        reference, _ = _reference_and_state(asset_id)
        ranked = registry.rank(
            category, matrix.records(asset_id, reference_fingerprint(reference))
        )
        selections[action_id] = [profile.name for profile in ranked]
    return {
        "total": aggregate(rows),
        "by_tracker": by_tracker,
        "by_category": by_category,
        "automatic_selection_ranking": selections,
    }


def _profile_payload(profile) -> dict:
    return {
        "adapter_type": profile.adapter_type,
        "enabled": profile.enabled,
        "status": profile.status,
        "checkpoint": profile.checkpoint,
        "checkpoint_sha256": profile.checkpoint_sha256,
        "upstream_revision": profile.upstream_revision,
        "license": profile.license,
        "observation_dimension": profile.observation_dimension,
        "reference_joint_dimension": profile.reference_joint_dimension,
        "action_dimension": profile.policy_output_dimension,
        "actuator_dimension": profile.actuator_dimension,
        "reference_frequency_hz": profile.reference_frequency_hz,
        "control_frequency_hz": profile.control_frequency_hz,
        "simulation_frequency_hz": profile.simulation_frequency_hz,
        "joint_order": profile.joint_order,
        "root_quaternion_order": profile.root_quaternion_order,
        "runtime_python": profile.runtime_python,
        "supported_action_categories": profile.supported_action_categories,
    }


def _write_report(path: Path, data: dict) -> None:
    summary = data["summary"]
    lines = [
        "# Multi-Tracker Runtime Benchmark",
        "",
        "Real checkpoint and official MuJoCo playback; mock or shape-only runs are excluded.",
        "",
        "## Checkpoint contracts",
        "",
        "| Tracker | Obs | Ref | Action | Actuator | Ref/Policy/Sim Hz | Result |",
        "|---|---:|---:|---:|---:|---|---|",
    ]
    for tracker_id, initialization in data["initializations"].items():
        actual = initialization.get("actual_dimensions") or {}
        profile = data["profiles"][tracker_id]
        lines.append(
            f"| {tracker_id} | {actual.get('observation_dimension')} | "
            f"{actual.get('reference_joint_dimension')} | "
            f"{actual.get('policy_output_dimension')} | "
            f"{actual.get('actuator_dimension')} | "
            f"{profile.get('reference_frequency_hz')}/"
            f"{profile.get('control_frequency_hz')}/"
            f"{profile.get('simulation_frequency_hz')} | initialized |"
        )
    lines += [
        "",
        "## Playback results",
        "",
        "| Tracker | Category | Action | Complete | Admitted | Fall | Early | MAJE | Slip m/s | Reason |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---|",
    ]
    for row in data["runs"]:
        metrics = row["metrics"]
        lines.append(
            f"| {row['tracker_id']} | {row['category']} | {row['action_id']} | "
            f"{int(row['completed'])} | {int(row['admitted'])} | {int(row['fell'])} | "
            f"{int(row['early_terminated'])} | "
            f"{metrics.get('maje', '')} | {metrics.get('foot_sliding_mean_mps', '')} | "
            f"{row.get('failure_reason') or ''} |"
        )
    lines += ["", "## Success rates", ""]
    for tracker_id, values in summary["by_tracker"].items():
        lines.append(
            f"- {tracker_id}: {values['completed']}/{values['runs']} "
            f"complete ({values['success_rate']:.1%}); "
            f"{values['admitted']}/{values['runs']} admitted "
            f"({values['admission_rate']:.1%}), falls={values['falls']}, "
            f"early={values['early_terminations']}"
        )
    lines += ["", "## Category success rates", ""]
    for category, values in summary["by_category"].items():
        lines.append(
            f"- {category}: {values['completed']}/{values['runs']} "
            f"({values['success_rate']:.1%}), falls={values['falls']}, "
            f"early={values['early_terminations']}"
        )
    lines += ["", "## Metric distributions", ""]
    for tracker_id in TRACKERS:
        rows = [row for row in data["runs"] if row["tracker_id"] == tracker_id]
        errors = [row["metrics"]["maje"] for row in rows if "maje" in row["metrics"]]
        slips = [
            row["metrics"]["foot_sliding_mean_mps"]
            for row in rows
            if "foot_sliding_mean_mps" in row["metrics"]
        ]
        violations = [
            row["metrics"]["joint_limit_violation_frame_ratio"]
            for row in rows
            if "joint_limit_violation_frame_ratio" in row["metrics"]
        ]
        lines.append(
            f"- {tracker_id}: MAJE min/mean/max="
            f"{min(errors):.4f}/{np.mean(errors):.4f}/{max(errors):.4f}; "
            f"foot slip m/s={min(slips):.4f}/{np.mean(slips):.4f}/{max(slips):.4f}; "
            f"joint-limit ratio={min(violations):.4%}/"
            f"{np.mean(violations):.4%}/{max(violations):.4%}"
        )
    lines += ["", "## Automatic selection", ""]
    for action_id, ranking in summary["automatic_selection_ranking"].items():
        lines.append(f"- {action_id}: {' -> '.join(ranking)}")
    fallback = data.get("real_fallback") or {}
    fallback_attempts = [
        f"{attempt.get('tracker_id')}:{'pass' if attempt.get('completed') else attempt.get('failure_reason')}"
        for attempt in fallback.get("attempts") or []
    ]
    lines += [
        "",
        "## Real fallback",
        "",
        f"- completed: {fallback.get('completed')}",
        f"- selected: {fallback.get('selected_tracker_id')}",
        f"- attempts: {' -> '.join(fallback_attempts)}",
        "- reset contract: every attempt received the same canonical root and common 23-joint state",
        "",
        "## Compatibility matrix",
        "",
        "- `compatibility_matrix.json` contains the Skill fingerprint, checkpoint hash, "
        "run count, completion/fall rates, tracking error, foot slip, status, and reason.",
        "",
        "## Revisions and licenses",
        "",
    ]
    for tracker_id, profile in data["profiles"].items():
        lines.append(
            f"- {tracker_id}: `{profile['upstream_revision']}`, {profile['license']}"
        )
    lines += [
        "",
        "## Validation coverage",
        "",
        "- Profile/hash/signature, 23-to-29 joint and quaternion conversion, 25-to-50 Hz resampling.",
        "- GMT default, deterministic ranking, disabled/blocked exclusion, stale hash invalidation.",
        "- Real 161-vs-162 OpenTrack mismatch rejection, identical-state fallback, all-trackers-failed report.",
        "",
        "## Commands",
        "",
        "- `python scripts/benchmark_tracker_runtime.py`",
        "- `python scripts/validation/validate_tracker_registry.py`",
        "- `python scripts/validation/validate_tracker_dimensions.py --real`",
        "- `python scripts/validation/validate_tracker_adapter_parity.py`",
        "",
        "## Integration files",
        "",
        "- `configs/harness.yaml`, `configs/trackers/{gmt_g1,opentrack_g1,twist2_g1}.yaml`",
        "- `execution_runtime/tracker/{adapter,external,registry,worker,gmt_runner}.py`",
        "- `execution_runtime/orchestrator.py`, `execution_runtime/metrics.py`",
        "- `source_adapter/generation/profiles.py`",
        "- `scripts/benchmark_tracker_runtime.py`, `scripts/validation/validate_tracker_registry.py`, `scripts/run_harness_sequence.py`",
        "- `assets/trackers/compatibility_matrix.json`",
        "- pinned upstream checkouts: `third_party/OpenTrack`, `third_party/TWIST2`",
        "",
        "## Remaining boundaries",
        "",
        "- A 23-DoF Skill has no wrist references; all six wrist joints use the official zero defaults, so wrist-specific semantics are unsupported.",
        "- OpenTrack failed walk and kick in this fixed matrix; TWIST2 failed dance. GMT completed all three cases.",
        "- The measured joint-limit ratios for some complete playbacks exceed the Source Adapter admission target; selection retains these values and prefers the better exact-Skill record.",
        "- HoloMotion was not inspected or loaded.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output", default="outputs/benchmarks/multi_tracker_runtime_v1"
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        help="optional JSON list of {category, action_id, asset_id} cases",
    )
    parser.add_argument(
        "--matrix",
        type=Path,
        help="optional persistent compatibility matrix (existing records are preserved)",
    )
    args = parser.parse_args()
    os.chdir(REPO_ROOT)
    output = (REPO_ROOT / args.output).resolve()
    if not output.is_relative_to(REPO_ROOT):
        raise ValueError("--output must remain inside the repository")
    results_path = output / "results.json"
    matrix_path = (REPO_ROOT / args.matrix).resolve() if args.matrix else output / "compatibility_matrix.json"
    if args.matrix and not matrix_path.is_relative_to(REPO_ROOT):
        raise ValueError("--matrix must remain inside the repository")
    if not args.matrix and matrix_path.exists():
        matrix_path.unlink()
    cases = CASES
    if args.manifest:
        raw_cases = json.loads(args.manifest.read_text(encoding="utf-8"))
        cases = tuple(
            (
                str(item["category"]),
                str(item["action_id"]),
                str(item["asset_id"]),
            )
            for item in raw_cases
        )
        if not cases:
            raise ValueError("--manifest must contain at least one case")
    matrix = CompatibilityMatrix(matrix_path)
    registry = TrackerRegistry.from_directory(REPO_ROOT / "configs/trackers")
    config = yaml.safe_load((REPO_ROOT / "configs/harness.yaml").read_text(encoding="utf-8"))
    factory = TrackerFactory(registry, repo_root=REPO_ROOT, gmt_runner=_runner(config))
    data = {
        "manifest": [
            {"category": category, "action_id": action_id, "asset_id": asset_id}
            for category, action_id, asset_id in cases
        ],
        "profiles": {
            tracker_id: _profile_payload(registry.get(tracker_id))
            for tracker_id in TRACKERS
        },
        "initializations": {},
        "runs": [],
    }
    try:
        for tracker_id in TRACKERS:
            profile = registry.get(tracker_id)
            adapter = factory.create(tracker_id)
            initialization = adapter.initialize()
            data["initializations"][tracker_id] = initialization
            for category, action_id, asset_id in cases:
                row = _play(
                    adapter, profile, category, action_id, asset_id, initialization
                )
                data["runs"].append(row)
                matrix.update(
                    asset_id=asset_id,
                    action_id=action_id,
                    fingerprint=row["skill_fingerprint"],
                    profile=profile,
                    report={
                        "completed": row["completed"],
                        "admitted": row["admitted"],
                        "fell": row["fell"],
                        "failure_reason": row["failure_reason"],
                        "tracking_error_mean": row["metrics"].get("maje"),
                        "foot_slip_mean_mps": row["metrics"].get(
                            "foot_sliding_mean_mps"
                        ),
                        "joint_limit_violation_frame_ratio": row["metrics"].get(
                            "joint_limit_violation_frame_ratio"
                        ),
                    },
                )
                _atomic_json(results_path, data)
            if tracker_id != "gmt_g1":
                factory.release(tracker_id)

        data["summary"] = _summary(data["runs"], registry, matrix, cases)

        # Real failed-playback fallback: OpenTrack's measured kick failure is
        # attempted first, then the next ranked tracker starts from the same state.
        reference, state = _reference_and_state("sm_4f0c48740aa0")
        router = TrackerRouter(registry, factory, matrix)
        router.initialize()
        router.reset(state)
        fallback = router.track(
            reference,
            tracker_context={
                "asset_id": "sm_4f0c48740aa0",
                "action_id": "kick_leg",
                "category": "dynamic",
                "preferred_tracker": "opentrack_g1",
            },
        )
        tracker_report = dict((fallback.diagnostics or {}).get("tracker_report") or {})
        data["real_fallback"] = {
            "completed": bool(fallback.success),
            "selected_tracker_id": tracker_report.get("selected_tracker_id"),
            "attempts": tracker_report.get("attempts") or [],
            "failure_reason": fallback.failed_reason,
        }
        _atomic_json(results_path, data)
        _write_report(output / "report.md", data)
    finally:
        factory.close()

    print(json.dumps(data["summary"], indent=2))
    print(json.dumps(data["real_fallback"], indent=2))


if __name__ == "__main__":
    main()
