"""Explicit offline policy checks, recorded-state inspection and isolated SDK diagnostics.

Importing this module neither loads models nor initializes DDS.
"""
from __future__ import annotations
import json
import os
from pathlib import Path
import sys
import threading
import time
import uuid
import numpy as np
from deploy.audit import preflight
from deploy.config import load_config, sha256
from deploy.contracts import PROTOCOL, SDK_REVISION
from deploy.io import write_json
from deploy.safety import CommandGuard
from deploy.types import JointCommand, SensorState


def inspect_recording(path, config):
    guard = CommandGuard(config["safety"], config["hardware"])
    count = 0
    with Path(path).open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            raw = json.loads(line)
            if raw.get("kind") != "state":
                raise ValueError(f"line {line_number}: expected a state record")
            state = SensorState.from_record(raw["state"])
            # Offline clock: preserve each recorded receive time, never wall time.
            guard.state(state, state.received_at)
            count += 1
    if count == 0:
        raise ValueError("empty recording")
    return {
        "kind": "sensor_recording_inspection",
        "records": count,
        "status": "passed",
        "hardware_ready": False,
        "note": "No policy inference, reference rollout, or actuator publication performed.",
    }


def capture_state(*, interface, domain_id, seconds, output_dir):
    from deploy.audit import environment
    from deploy.unitree import LowStateReader

    if not 0 < seconds <= 300:
        raise ValueError("capture duration must be in (0, 300] seconds")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "manifest.json",
        {
            "kind": "receive_only_sensor_capture",
            "environment": environment(),
            "interface": interface,
            "domain_id": domain_id,
            "command": [sys.executable, *sys.argv],
            "publishes_commands": False,
            "remote_stop_decoded": False,
        },
    )
    reader = LowStateReader(interface, domain_id)
    count = 0
    error = None
    try:
        reader.start()
        deadline = time.monotonic() + seconds
        last_tick = None
        with (output / "states.jsonl").open("x", encoding="utf-8") as stream:
            while time.monotonic() < deadline:
                state = reader.snapshot()
                if state is not None and time.monotonic() - state["received_at"] > 0.1:
                    raise RuntimeError("LowState stream became stale")
                if state is not None and state["tick"] != last_tick:
                    stream.write(
                        json.dumps({"kind": "state", "state": state}, allow_nan=False) + "\n"
                    )
                    stream.flush()
                    count += 1
                    last_tick = state["tick"]
                time.sleep(0.002)
        if count == 0:
            raise RuntimeError("no LowState messages received")
    except BaseException as exc:
        error = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        try:
            reader.close()
        except BaseException as close_error:
            if error is None:
                error = f"close failed: {type(close_error).__name__}: {close_error}"
                raise
        finally:
            write_json(
                output / "summary.json",
                {
                    "records": count,
                    "error": error,
                    "status": "failed" if error else "completed",
                    "publishes_commands": False,
                },
            )
    return {"records": count, "status": "completed", "publishes_commands": False}


def validate_policy(config_path, output_dir, frames):
    from deploy.policies import GMT_DEFAULT, load_policies
    from deploy.reference import PreparedReference
    from deploy.joints import expand_gmt

    if not 10 <= frames <= 10000:
        raise ValueError("frames must be between 10 and 10000")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    config = load_config(config_path)
    report = {
        "protocol": PROTOCOL,
        "kind": "synthetic_cpu_inference_validation",
        "benchmark_result": False,
        "hardware_ready": False,
        "frames_per_policy": frames,
        "config_sha256": sha256(config_path),
        "policies": {},
    }
    audit = preflight(config_path)
    write_json(output / "preflight.json", audit)
    try:
        policies = load_policies(config)
        for name, policy in policies.items():
            q = expand_gmt(GMT_DEFAULT, np.zeros(29)) if name == "gmt_g1" else policy.default
            ref = PreparedReference(
                np.tile([0, 0, 0.75], (100, 1)),
                np.tile([1, 0, 0, 0], (100, 1)),
                np.tile(q, (100, 1)),
            )
            state = SensorState(0.0, 0, q, np.zeros(29), [1, 0, 0, 0], np.zeros(3))
            command = JointCommand(q, np.ones(29), np.ones(29))
            policy.warm([(state, command)] * 20)
            for _ in range(5):
                policy.step(state, ref, 0)
            elapsed = []
            with (output / f"{name}.jsonl").open("x") as stream:
                for index in range(frames):
                    start = time.perf_counter()
                    candidate = policy.step(state, ref, index % 100)
                    duration = time.perf_counter() - start
                    elapsed.append(duration)
                    stream.write(
                        json.dumps(
                            {
                                "index": index,
                                "inference_s": duration,
                                "command": candidate.to_dict(),
                            },
                            allow_nan=False,
                        )
                        + "\n"
                    )
            report["policies"][name] = {
                "finite_outputs": True,
                "p50_s": float(np.median(elapsed)),
                "p99_s": float(np.quantile(elapsed, 0.99)),
                "max_s": max(elapsed),
                "deadline_misses": sum(t > config["safety"]["max_inference_s"] for t in elapsed),
            }
        report["status"] = (
            "passed"
            if all(p["deadline_misses"] == 0 for p in report["policies"].values())
            else "timing_failed"
        )
    except BaseException as exc:
        report["status"], report["error"] = "failed", f"{type(exc).__name__}: {exc}"
        raise
    finally:
        write_json(output / "summary.json", report)
    if report["status"] != "passed":
        raise RuntimeError("policy timing validation failed; see summary.json")
    return report


def validate_sdk(output_dir):
    from deploy.unitree import verify_sdk_revision
    from deploy.unitree import encode_candidate_lowcmd
    from deploy.unitree import initialize_channel

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    report = {
        "protocol": PROTOCOL,
        "kind": "isolated_sdk_loopback",
        "interface": "automatic" if os.name == "nt" else "lo",
        "domain_id": 222,
        "sdk_revision": SDK_REVISION,
        "actuator_topic": False,
        "hardware_ready": False,
        "status": "failed",
    }
    publisher = subscriber = None
    try:
        verify_sdk_revision(SDK_REVISION)
        from unitree_sdk2py.core.channel import (
            ChannelPublisher,
            ChannelSubscriber,
        )
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_
        from unitree_sdk2py.utils.crc import CRC

        topic = "choreo_deploy_diagnostic_" + uuid.uuid4().hex
        report["topic"] = topic
        initialize_channel(222, None if os.name == "nt" else "lo")
        received = threading.Event()
        errors = []
        expected = JointCommand(np.linspace(-0.1, 0.1, 29), np.ones(29), np.ones(29))

        def callback(message):
            try:
                if message.crc != CRC().Crc(message):
                    raise ValueError("loopback CRC mismatch")
                np.testing.assert_allclose([m.q for m in message.motor_cmd[:29]], expected.q)
                if any(m.mode for m in message.motor_cmd[29:]):
                    raise ValueError("extra motor slot enabled")
            except BaseException as exc:
                errors.append(str(exc))
            received.set()

        subscriber = ChannelSubscriber(topic, LowCmd_)
        subscriber.Init(callback, 0)
        publisher = ChannelPublisher(topic, LowCmd_)
        publisher.Init()
        deadline = time.monotonic() + 5
        while not received.is_set() and time.monotonic() < deadline:
            publisher.Write(encode_candidate_lowcmd(expected, 0))
            received.wait(0.05)
        if not received.is_set() or errors:
            raise RuntimeError(f'loopback failed: {errors or "timeout"}')
        report["status"] = "passed"
    except BaseException as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if subscriber is not None:
            subscriber.Close()
        if publisher is not None:
            publisher.Close()
        write_json(output / "summary.json", report)
    return report
