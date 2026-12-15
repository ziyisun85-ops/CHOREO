"""Freeze user-accepted single-action evidence for automatic tracker scoring."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[2]
STUDY = ROOT / "outputs/source_all_trackers_20261027_v4"
OUTPUT = ROOT / "assets/trackers/single_action_auto_evidence_20261104.json"
TRACKERS = {"from_w1_g1": "hact_g1", "holomotion_g1": "holomotion_g1"}
SEEDS = {11, 23, 37, 53, 71}


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def trial_admitted(row: dict) -> bool:
    """Keep successful, complete evidence and measured scoring diagnostics."""
    metric = row.get("native_metrics") or {}
    fields = ("maje", "foot_sliding_mean_mps", "joint_limit_violation_frame_ratio")
    try:
        finite = all(math.isfinite(float(metric[key])) for key in fields)
    except (KeyError, TypeError, ValueError):
        return False
    expected = row.get("expected_control_steps")
    return bool(
        finite and row.get("success") is True and row.get("completed") is True
        and row.get("fall") is False and row.get("failure_category") is None
        and isinstance(expected, int) and expected > 0
        and row.get("observed_control_steps") == expected
    )


def build() -> dict:
    from source_adapter.skill import load_skill
    from execution_runtime.canonical import CanonicalReference
    from execution_runtime.tracker.registry import reference_fingerprint

    skills: dict[str, dict] = {}
    sources: dict[str, dict] = {}
    verified_assets: dict[tuple[str, str], bool] = {}
    for source_id, tracker_id in TRACKERS.items():
        study = STUDY / source_id
        manifest_path, assets_path = study / "manifest.json", study / "assets.json"
        manifest = json.loads(manifest_path.read_text())
        if set(manifest["seeds"]) != SEEDS or manifest["tracking_threshold_m"] != 0.3:
            raise ValueError(f"{source_id}: source protocol changed")
        assets = {row["asset_id"]: row for row in json.loads(assets_path.read_text()) if row.get("valid")}
        if len(assets) != 3102:
            raise ValueError(f"{source_id}: expected 3102 valid assets, got {len(assets)}")
        profile = yaml.safe_load((ROOT / f"configs/trackers/{tracker_id}.yaml").read_text())
        source_profile = yaml.safe_load((study / f"profiles/{source_id}.yaml").read_text())
        if profile["checkpoint_sha256"] != source_profile["checkpoint_sha256"]:
            raise ValueError(f"{source_id}: checkpoint changed")
        for field in ("adapter_type", "upstream_revision", "observation_dimension",
                      "policy_output_dimension", "native_joint_names", "robot_model"):
            if profile.get(field) != source_profile.get(field):
                raise ValueError(f"{source_id}: {field} changed")
        trials: dict[str, dict[int, dict]] = defaultdict(dict)
        raw_files = sorted((study / "workers").glob("*/raw.jsonl"))
        if not raw_files:
            raise ValueError(f"{source_id}: no raw trials")
        for path in raw_files:
            for line in path.read_text().splitlines():
                row = json.loads(line)
                asset_id, seed = row["asset_id"], int(row["seed"])
                if asset_id not in assets or seed not in SEEDS or seed in trials[asset_id]:
                    raise ValueError(f"{source_id}: unexpected or duplicate trial {asset_id}/{seed}")
                trials[asset_id][seed] = row
        if len(trials) != 3102 or sum(map(len, trials.values())) != 15510:
            raise ValueError(f"{source_id}: incomplete trial set")
        admitted = 0
        fingerprint_mismatches = 0
        for asset_id, asset in assets.items():
            if set(trials[asset_id]) != SEEDS:
                raise ValueError(f"{source_id}: incomplete seeds for {asset_id}")
            rows = [trials[asset_id][seed] for seed in sorted(SEEDS)]
            metrics = [row.get("native_metrics") or {} for row in rows]
            if not all(trial_admitted(row) for row in rows):
                continue
            original = Path(asset["original_directory"])
            if not original.is_dir() or not original.is_relative_to(ROOT / "assets/actions"):
                continue
            identity = (asset_id, asset["reference_fingerprint"])
            if identity not in verified_assets:
                for filename in ("qpos.npy", "qvel.npy", "metadata.yaml", "features.npz"):
                    expected = asset["sha256"].get(filename)
                    if not expected or digest(original / filename) != expected:
                        raise ValueError(f"{asset_id}: current {filename} differs from frozen trial input")
                skill = load_skill(str(original.parent), asset_id, joint_order="g1_29")
                reference = CanonicalReference(
                    fps=skill.fps, root_pos=skill.root_pos, root_rot=skill.root_rot,
                    dof_pos=skill.dof_pos, dof_order=skill.dof_order,
                    feature_channels=skill.features,
                )
                verified_assets[identity] = reference_fingerprint(reference) == asset["reference_fingerprint"]
            if not verified_assets[identity]:
                fingerprint_mismatches += 1
                continue
            entry = skills.setdefault(asset_id, {
                "action_id": asset["action_id"],
                "category": asset["category"],
                "skill_fingerprint": asset["reference_fingerprint"],
                "trackers": {},
            })
            if entry["skill_fingerprint"] != asset["reference_fingerprint"]:
                raise ValueError(f"{asset_id}: conflicting reference fingerprints")
            errors = [float(metric["maje"]) for metric in metrics]
            slips = [float(metric["foot_sliding_mean_mps"]) for metric in metrics]
            entry["trackers"][tracker_id] = {
                "single_action_evidence_accepted": True,
                "checkpoint_sha256": profile["checkpoint_sha256"],
                "status": "passed", "reason": None, "runs": 5, "completed_runs": 5,
                "admitted_runs": 5, "completion_rate": 1.0, "falls": 0, "fall_rate": 0.0,
                "tracking_errors": errors, "tracking_error_mean": sum(errors) / 5,
                "foot_slip_mps": slips, "foot_slip_mean_mps": sum(slips) / 5,
                "joint_limit_violation_frame_ratio": max(
                    float(metric["joint_limit_violation_frame_ratio"]) for metric in metrics
                ),
                "trial_keys": [row["trial_key"] for row in rows],
            }
            admitted += 1
        sources[source_id] = {
            "raw_trials": 15510, "admitted_assets": admitted,
            "current_fingerprint_mismatches": fingerprint_mismatches,
            "manifest_sha256": digest(manifest_path), "assets_sha256": digest(assets_path),
            "raw_jsonl_sha256": {str(path.relative_to(ROOT)): digest(path) for path in raw_files},
        }
    return {
        "schema_version": 1, "scope": "user-accepted candidate single-action threshold; no directed handoff admission",
        "admission_rule": "five successful complete trials; slip and joint-limit metrics are scoring-only",
        "sources": sources, "skills": skills,
    }


if __name__ == "__main__":
    result = build()
    payload = (json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    if OUTPUT.exists():
        if OUTPUT.read_bytes() != payload:
            raise ValueError(f"existing evidence differs from frozen inputs: {OUTPUT}")
    else:
        OUTPUT.write_bytes(payload)
    print({name: item["admitted_assets"] for name, item in result["sources"].items()})
