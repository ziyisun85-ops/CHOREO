"""Finite, preplanned CHOREO execution through measured SDK2 state."""
from __future__ import annotations
import json
from pathlib import Path
import signal
import sys
import time
import numpy as np
from deploy.audit import environment
from deploy.bundle import load_bundle, validate_timeline, align_heading
from deploy.contracts import PROTOCOL, CONTROL_DT, CONTROL_JITTER_S
from deploy.config import load_config, sha256, validate_live_config
from deploy.controller import PolicyController, Mode
from deploy.policies import load_policies, require_live_adapters, warm_models
from deploy.safety import SafetyFault
from deploy.types import JointCommand, SensorState
from deploy.transport import Writer
from deploy.io import write_json


def run(config_path, bundle_path, output_dir, protocol):
    if protocol != PROTOCOL:
        raise ValueError("explicit real_robot_deploy_v1 required")
    config = load_config(config_path)
    live = validate_live_config(config)
    manifest, segments = load_bundle(bundle_path)
    selected_trackers = require_live_adapters(config, (row["tracker_id"] for row, _ in segments))
    validate_timeline(segments, config)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    from deploy.audit import preflight

    report = preflight(config_path)
    write_json(output / "preflight.json", report)
    if report["errors"]:
        raise ValueError("resource preflight failed; see preflight.json")
    summary = {
        "protocol": protocol,
        "benchmark_result": False,
        "status": "initializing",
        "physical_qualification": "commissioning_run_not_automatic_admission",
        "config_sha256": sha256(config_path),
        "bundle_sha256": sha256(bundle_path),
        "command": [sys.executable, *sys.argv],
        "environment": environment(),
        "frames": 0,
    }
    write_json(output / "config.json", config)
    write_json(output / "bundle.json", manifest)
    writer = None
    old_handlers = {}

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    try:
        policies = load_policies(config, selected_trackers)
        from deploy.joints import GMT_INDICES

        env = config["hardware"]
        for name, policy in policies.items():
            if name == "gmt_g1":
                kp = np.full(29, config["gmt_wrist_hold"]["kp"])
                kd = np.full(29, config["gmt_wrist_hold"]["kd"])
                kp[GMT_INDICES], kd[GMT_INDICES] = (
                    policy.profile["pd_gains"]["stiffness"],
                    policy.profile["pd_gains"]["damping"],
                )
            else:
                kp, kd = policy.kp, policy.kd
            if np.any(kp > env["max_kp"]) or np.any(kd > env["max_kd"]):
                raise ValueError(f"{name} gains exceed calibrated hardware envelope")
        warm_models(policies, segments)
        controller = PolicyController(policies, config, routes=manifest["routes"])
        for sig in (signal.SIGINT, signal.SIGTERM):
            old_handlers[sig] = signal.signal(sig, interrupt)
        writer = Writer(config, output)
        writer.start()
        wait_deadline = (
            time.monotonic()
            + live["arm_timeout_s"]
            + live["startup_timeout_s"]
            + live["gain_ramp_s"]
        )
        print("等待现场遥控器：先释放启动组合键，再保持使能并按启动键。", flush=True)
        while True:
            if not writer.process.is_alive():
                raise SafetyFault("writer exited before warmup; see writer_summary.json")
            sample = writer.telemetry.get()
            if sample and sample["stage"] == "warmup":
                break
            if sample and sample["stage"] in {"damping", "stopped"}:
                raise SafetyFault(str(sample))
            if time.monotonic() > wait_deadline:
                raise SafetyFault("startup/arming deadline")
            time.sleep(0.01)
        state = SensorState.from_record(sample["state"])
        if np.max(abs(state.q - segments[0][1].joint_pos[0])) > live["entry_tolerance_rad"]:
            raise SafetyFault(
                "measured posture does not match prepared entry; no automatic pose teleport"
            )
        summary["heading_alignment_rad"] = align_heading(segments, state.quat)
        # Rebuild reference samplers during warmup, before timed policy control.
        for row, reference in segments:
            if row["tracker_id"] == "gmt_g1":
                reference.gmt_mimic(0)
        next_tick = time.monotonic()
        segment_index = frame_index = sequence = 0
        with (output / "control.jsonl").open("x", buffering=1) as log:
            while segment_index < len(segments):
                delay = next_tick - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                now = time.monotonic()
                if now - next_tick > CONTROL_JITTER_S:
                    raise SafetyFault("50 Hz policy scheduling deadline missed")
                if not writer.process.is_alive():
                    raise SafetyFault("writer exited during execution")
                sample = writer.telemetry.get()
                now = time.monotonic()
                if not sample or sample["stage"] not in {"warmup", "tracking"}:
                    raise SafetyFault(f"writer stopped or telemetry unavailable: {sample}")
                if sequence and sample["sequence"] != sequence:
                    raise SafetyFault("previous policy command was not acknowledged by writer")
                state = SensorState.from_record(sample["state"])
                applied = JointCommand(**sample["applied"])
                if (
                    controller.mode in {Mode.WARMING, Mode.READY}
                    and controller.active is None
                    and len(controller.history) < 20
                ):
                    controller.observe(state, applied, now=now)
                    event = {"phase": "measured_history_warmup"}
                    command = None
                else:
                    row, ref = segments[segment_index]
                    command, event = controller.step(
                        state,
                        ref,
                        frame_index,
                        row["tracker_id"],
                        row["asset_id"],
                        now=now,
                        segment_id=row["segment_id"],
                    )
                    sequence += 1
                    if not writer.commands.put(
                        {
                            "sequence": sequence,
                            "issued_at": time.monotonic(),
                            "command": command.to_dict(),
                        }
                    ):
                        raise SafetyFault("command mailbox contention")
                    frame_index += 1
                    summary["frames"] += 1
                    if frame_index == len(ref.root_pos):
                        segment_index, frame_index = segment_index + 1, 0
                log.write(
                    json.dumps(
                        {
                            "state": state.to_dict(),
                            "applied": applied.to_dict(),
                            "candidate": command.to_dict() if command else None,
                            "event": event,
                            "time": now,
                            "sequence": sequence,
                        },
                        allow_nan=False,
                    )
                    + "\n"
                )
                next_tick += CONTROL_DT
        if np.max(abs(state.dq)) > 0.2:
            raise SafetyFault("terminal robot state still moving")
        summary["status"] = "completed"
    except BaseException as exc:
        summary["status"], summary["error"] = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            if writer is not None and writer.process.pid is not None:
                writer.stop(live["stop_duration_s"] + 5)
                summary["writer_exitcode"] = writer.process.exitcode
                if writer.process.exitcode != 0:
                    summary["status"] = "failed"
                    if "error" not in summary:
                        summary["error"] = "writer failure; see writer_summary.json"
        finally:
            for sig, old in old_handlers.items():
                signal.signal(sig, old)
            write_json(output / "summary.json", summary)
    if summary["status"] != "completed":
        raise SafetyFault(summary["error"])
    return summary
