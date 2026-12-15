"""SDK2 writer in a separate OS process; never runs policy inference.

This is an engineering watchdog, not hard realtime or a certified emergency stop.
A wedged writer/host still requires the robot firmware watchdog and physical stop.
"""
from __future__ import annotations
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import tempfile
import time
import numpy as np
from deploy.config import validate_live_config
from deploy.safety import CommandGuard, SafetyFault
from deploy.types import JointCommand, SensorState
from deploy.unitree import SDKTransport, remote_buttons
from deploy.io import write_json


def acquire_host_lock(interface, domain_id):
    identity = f"{interface}:{domain_id}"
    path = Path(tempfile.gettempdir()) / (
        "choreo-sdk2-" + hashlib.sha256(identity.encode()).hexdigest()[:16] + ".lock"
    )
    lock_file = path.open("a+b")
    try:
        if os.name == "nt":
            import msvcrt

            lock_file.seek(0)
            if not lock_file.read(1):
                lock_file.write(b"\0")
                lock_file.flush()
            lock_file.seek(0)
            msvcrt.locking(lock_file.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return lock_file
    except BaseException:
        lock_file.close()
        raise


class Mailbox:
    """One bounded latest-value slot, no unbounded pipe/queue backpressure."""

    def __init__(self, context, capacity=32768):
        self.data = context.RawArray("B", capacity)
        self.length = context.RawValue("i", 0)
        self.lock = context.Lock()
        self.capacity = capacity

    def put(self, value):
        raw = json.dumps(value, allow_nan=False, separators=(",", ":")).encode()
        if len(raw) > self.capacity:
            raise ValueError("mailbox capacity exceeded")
        if not self.lock.acquire(timeout=0.001):
            return False
        try:
            self.data[: len(raw)] = raw
            self.length.value = len(raw)
        finally:
            self.lock.release()
        return True

    def get(self):
        if not self.lock.acquire(timeout=0.001):
            return None
        try:
            raw = bytes(self.data[: self.length.value])
        finally:
            self.lock.release()
        return json.loads(raw) if raw else None


class ArmLatch:
    def __init__(self, settings):
        self.settings = settings
        self.released = False
        self.armed = False

    def update(self, buttons):
        s = self.settings
        if buttons & s["stop_mask"]:
            raise SafetyFault("remote stop")
        arm = buttons & s["arm_mask"] == s["arm_mask"]
        enabled = buttons & s["deadman_mask"] == s["deadman_mask"]
        if self.armed and not enabled:
            raise SafetyFault("remote deadman released")
        if not arm:
            self.released = True
        if self.released and arm and enabled:
            self.armed = True
        return self.armed


def command_from_mailbox(record, now, timeout, last_sequence):
    if record is None:
        raise SafetyFault("command mailbox unavailable")
    stamp, seq = record["issued_at"], record["sequence"]
    if not isinstance(seq, int) or seq < last_sequence:
        raise SafetyFault("out-of-order command")
    if not 0 <= now - stamp <= timeout:
        raise SafetyFault("policy command heartbeat expired")
    return JointCommand(**record["command"]), seq


def writer_process(config, command_box, telemetry_box, stop, output_dir, factory=SDKTransport):
    """Own publication. Timeout/stop is latched and leads to bounded damping."""
    live = validate_live_config(config)
    out = Path(output_dir)
    guard = CommandGuard(config["safety"], config["hardware"])
    latch = ArmLatch(live)
    transport = state = previous = None
    owned = False
    fault = None
    sequence = -1
    started = time.monotonic()
    armed_at = warm_at = None
    stage = "waiting"
    last_log = 0.0
    lock_file = None
    try:
        lock_file = acquire_host_lock(
            config["hardware"]["interface"], config["hardware"]["domain_id"]
        )
        transport = factory(config)
        next_tick = time.monotonic()
        with (out / "writer.jsonl").open("x", buffering=1) as log:
            while not stop.is_set():
                parent = mp.parent_process()
                if parent is not None and not parent.is_alive():
                    raise SafetyFault("policy process exited")
                now = time.monotonic()
                lag = now - next_tick
                if owned and lag > live["max_loop_lag_s"]:
                    raise SafetyFault("writer scheduling deadline missed")
                record = transport.read()
                now = time.monotonic()
                if record is None:
                    if now - started > live["startup_timeout_s"]:
                        raise SafetyFault("no LowState received")
                else:
                    fresh = SensorState.from_record(record)
                    if not 0 <= now - fresh.received_at <= config["safety"]["max_state_age_s"]:
                        raise SafetyFault("LowState heartbeat expired")
                    if state is None or fresh.tick != state.tick:
                        guard.state(fresh, now)
                        state = fresh
                    if np.max(np.asarray(record["motor_temperature"])) > live["max_temperature_c"]:
                        raise SafetyFault("motor temperature limit")
                    armed = latch.update(remote_buttons(record["wireless_remote"]))
                    if not owned and armed:
                        transport.acquire()
                        owned = True
                        if stop.is_set():
                            raise SafetyFault("stop requested during control acquisition")
                        # Acquisition RPC can block; refresh state/remote before first write.
                        record = transport.read()
                        state = SensorState.from_record(record)
                        if (
                            time.monotonic() - state.received_at
                            > config["safety"]["max_state_age_s"]
                        ):
                            raise SafetyFault("state stale after control acquisition")
                        latch.update(remote_buttons(record["wireless_remote"]))
                        guard = CommandGuard(config["safety"], config["hardware"])
                        guard.state(state, time.monotonic())
                        hold_q = state.q.copy()
                        previous = JointCommand(hold_q, np.zeros(29), np.zeros(29))
                        armed_at = now = time.monotonic()
                        next_tick = now
                        stage = "gain_ramp"
                    if owned:
                        if stage == "gain_ramp":
                            alpha = min(1.0, (now - armed_at) / live["gain_ramp_s"])
                            candidate = JointCommand(
                                hold_q,
                                np.asarray(live["hold_kp"]) * alpha,
                                np.asarray(live["hold_kd"]) * alpha,
                            )
                            if alpha >= 1:
                                stage, warm_at = "warmup", now
                        else:
                            packet = command_box.get()
                            # Producer can post while we read; timestamp AFTER taking the snapshot.
                            now = time.monotonic()
                            if stage == "warmup" and packet is None:
                                candidate = previous
                                if now - warm_at > live["startup_timeout_s"]:
                                    raise SafetyFault("policy did not finish sensor warmup")
                            else:
                                candidate, sequence = command_from_mailbox(
                                    packet, now, live["command_timeout_s"], sequence
                                )
                                stage = "tracking"
                        guard.command(candidate, state, previous)
                        transport.write(candidate, state)
                        previous = candidate
                    elif now - started > live["arm_timeout_s"]:
                        raise SafetyFault("operator arm timeout")
                    telemetry = {
                        "stage": stage,
                        "state": state.to_dict(),
                        "applied": previous.to_dict() if previous is not None else None,
                        "sequence": sequence,
                        "sampled_at": now,
                        "remote_buttons": remote_buttons(record["wireless_remote"]),
                        "motor_temperature": record["motor_temperature"],
                    }
                    telemetry_box.put(telemetry)
                    if now - last_log >= 0.019:
                        log.write(json.dumps(telemetry, allow_nan=False) + "\n")
                        last_log = now
                next_tick += 1 / live["publish_hz"]
                delay = next_tick - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
                else:
                    if owned and -delay > live["max_loop_lag_s"]:
                        raise SafetyFault("writer operation deadline missed")
                    next_tick = time.monotonic()
    except BaseException as exc:
        fault = f"{type(exc).__name__}: {exc}"
    finally:
        # Never wait for the inference process. Never auto-rearm after a fault.
        damping_error = None
        if owned and state is not None:
            deadline = time.monotonic() + live["stop_duration_s"]
            try:
                with (out / "stop.jsonl").open("x", buffering=1) as stop_log:
                    last_stop_log = 0.0
                    while time.monotonic() < deadline:
                        # Bound estimated damping torque; no position stiffness during exit.
                        kd = np.minimum(
                            live["stop_kd"],
                            np.asarray(config["hardware"]["max_torque_nm"])
                            / np.maximum(abs(state.dq), 1e-6),
                        )
                        damping = JointCommand(state.q, np.zeros(29), kd)
                        transport.write(damping, state)
                        telemetry_box.put({"stage": "damping", "fault": fault})
                        stamp = time.monotonic()
                        if stamp - last_stop_log >= 0.019:
                            stop_log.write(
                                json.dumps(
                                    {"time": stamp, "command": damping.to_dict(), "fault": fault}
                                )
                                + "\n"
                            )
                            last_stop_log = stamp
                        time.sleep(1 / live["publish_hz"])
            except BaseException as exc:
                damping_error = f"{type(exc).__name__}: {exc}"
        if transport is not None:
            try:
                transport.close()
            except BaseException as exc:
                damping_error = damping_error or str(exc)
        if lock_file:
            lock_file.close()
        result = {
            "stage": "stopped",
            "fault": fault,
            "damping_error": damping_error,
            "control_acquired": owned,
            "benchmark_result": False,
        }
        telemetry_box.put(result)
        write_json(out / "writer_summary.json", result)
        if fault or damping_error:
            raise SystemExit(1)


class Writer:
    def __init__(self, config, output_dir):
        context = mp.get_context("spawn")
        self.commands, self.telemetry = Mailbox(context), Mailbox(context)
        self.stop_event = context.Event()
        self.process = context.Process(
            target=writer_process,
            args=(config, self.commands, self.telemetry, self.stop_event, str(output_dir)),
            daemon=False,
        )

    def start(self):
        self.process.start()

    def stop(self, timeout):
        self.stop_event.set()
        self.process.join(timeout)
        if self.process.is_alive():
            # Terminating a writer could suppress damping; the operator must use physical stop.
            raise SafetyFault(
                "writer did not exit: use the physical robot stop; process left alive"
            )
