"""Deployment configuration, frozen profiles, and machine readiness checks."""
from __future__ import annotations

import hashlib
import os
import math
import re
from pathlib import Path

import numpy as np
import yaml

from deploy.contracts import CONTROL_HZ, PUBLISH_HZ, PROJECT_TRACKER_IDS
from deploy.safety import CommandGuard
from deploy.types import vector

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "deploy/configs/g1_29dof.yaml"


def resolve_path(value, root=ROOT):
    value = os.path.expandvars(os.path.expanduser(str(value)))
    if "${" in value or (len(value) > 1 and value[1] == ":"):
        raise ValueError(f"unresolved or Windows-only path: {value}")
    path = Path(value)
    return path if path.is_absolute() else root / path


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def load_config(path=DEFAULT_CONFIG):
    with Path(path).open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream)
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise ValueError("unsupported deployment config")
    for name in ("hardware", "safety", "trackers", "gmt_wrist_hold"):
        if not isinstance(data.get(name), dict):
            raise ValueError(f"{name} must be a mapping")
    if "live" in data and not isinstance(data["live"], dict):
        raise ValueError("live must be a mapping")
    if data.get("mode") not in {"offline", "hardware"}:
        raise ValueError("mode must be offline or hardware")
    if data.get("control_hz") != CONTROL_HZ:
        raise ValueError("frozen GMT/SONIC adapters require 50 Hz")
    if not isinstance(data.get("runtime", {}), dict) or data.get("runtime", {}).get("device", "cpu") != "cpu":
        raise ValueError("deployment runtime.device must be cpu")
    tracker_ids = set(data["trackers"])
    if not tracker_ids or not tracker_ids <= set(PROJECT_TRACKER_IDS):
        raise ValueError("trackers must be a nonempty subset of the project Tracker registry")
    return data


def load_profile(path, tracker_id, *, verify_models=False):
    path = resolve_path(path)
    with path.open(encoding="utf-8") as stream:
        profile = yaml.safe_load(stream)
    if profile["name"] != tracker_id or profile["control_frequency_hz"] != CONTROL_HZ:
        raise ValueError("tracker identity/frequency mismatch")
    if verify_models:
        verify_checkpoints(profile)
    return profile


def verify_checkpoints(profile):
    keys = ["checkpoint"]
    if profile["name"] == "sonic_g1":
        keys.append("secondary_checkpoint")
    for key in keys:
        expected = profile.get(key + "_sha256")
        if not profile.get(key) or not expected or sha256(resolve_path(profile[key])) != expected:
            raise ValueError(f"{profile['name']}: {key} SHA256 mismatch")


def validate_live_config(config):
    if config["mode"] != "hardware":
        raise ValueError("run requires a separate mode: hardware configuration")
    hw, live = config["hardware"], config.get("live", {})
    for key in ("serial", "firmware", "interface", "sdk_revision"):
        if not isinstance(hw.get(key), str) or not hw[key].strip():
            raise ValueError(f"hardware.{key} must be supplied for this robot")
    if not re.fullmatch(r"[0-9a-f]{40}", hw["sdk_revision"]):
        raise ValueError("sdk_revision must be a full Git commit")
    if hw.get("model") != "g1_29dof_unlocked_waist":
        raise ValueError("only G1 with all 29 joints and unlocked three-axis waist is supported")
    for key in ("joint_mapping_verified", "imu_frame_verified"):
        if hw.get(key) is not True:
            raise ValueError(f"hardware.{key} must reflect an actual onsite verification")
    if hw.get("wrist_reference_verified") is not True:
        raise ValueError("hardware.wrist_reference_verified requires onsite verification")
    vector(hw.get("wrist_reference_29"), 29, "wrist_reference_29")
    if not isinstance(hw.get("domain_id"), int) or not 0 <= hw["domain_id"] <= 232:
        raise ValueError("invalid DDS domain")
    guard = CommandGuard(config["safety"], hw)
    if len(guard.envelope) != 5:
        raise ValueError("all five calibrated joint/gain/torque envelope arrays are required")
    for key in ("remote_verified", "stop_behavior_verified", "limits_verified"):
        if live.get(key) is not True:
            raise ValueError(f"live.{key} requires onsite verification")
    for key in ("hold_kp", "hold_kd", "stop_kd"):
        a = vector(live.get(key), 29, key)
        limit = guard.envelope["max_kp" if key == "hold_kp" else "max_kd"]
        if np.any(a <= 0) or np.any(a > limit):
            raise ValueError(f"{key} must be positive and within calibrated gain bounds")
    positive = (
        "gain_ramp_s",
        "command_timeout_s",
        "startup_timeout_s",
        "arm_timeout_s",
        "stop_duration_s",
        "max_temperature_c",
        "entry_tolerance_rad",
        "max_loop_lag_s",
    )
    for key in positive:
        value = live.get(key)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"live.{key} must be explicitly set and positive")
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"live.{key} must be explicitly set and positive")
    if live.get("publish_hz") != PUBLISH_HZ:
        raise ValueError("SDK writer requires 500 Hz")
    if not 0.02 < live["command_timeout_s"] <= 0.1:
        raise ValueError("command_timeout_s must be >20 ms and <=100 ms")
    if live["max_loop_lag_s"] > live["command_timeout_s"]:
        raise ValueError("writer loop deadline exceeds command timeout")
    if live["gain_ramp_s"] < 1 or live["stop_duration_s"] < 1:
        raise ValueError("gain ramp and controlled damping must last at least 1 second")
    masks = [live.get(k) for k in ("arm_mask", "deadman_mask", "stop_mask")]
    if any(not isinstance(m, int) or not 0 < m <= 65535 for m in masks):
        raise ValueError("explicit nonzero uint16 remote masks required")
    if masks[2] & (masks[0] | masks[1]):
        raise ValueError("stop mask overlaps arm/deadman mask")
    if not isinstance(live.get("review_notes"), str) or not live["review_notes"].strip():
        raise ValueError("record onsite configuration/stop verification in live.review_notes")
    return live


def hardware_blockers(config):
    hardware = config["hardware"]
    blockers = [
        f"hardware.{key} is not verified/set"
        for key in (
            "serial",
            "firmware",
            "joint_mapping_verified",
            "imu_frame_verified",
            "sdk_revision",
            "interface",
        )
        if not hardware.get(key)
    ]
    try:
        if not CommandGuard(config["safety"], hardware).envelope:
            blockers.append("calibrated hardware joint/gain/torque envelope is unset")
    except (ValueError, KeyError, TypeError) as exc:
        blockers.append(str(exc))
    try:
        validate_live_config(config)
    except (ValueError, KeyError, TypeError) as exc:
        if str(exc) not in blockers:
            blockers.append(str(exc))
    return blockers
