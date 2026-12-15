"""Policy controller shared by replay/live runner; publication is independently guarded."""
from __future__ import annotations

from collections import deque
from enum import Enum
import time

from deploy.safety import CommandGuard, SafetyFault
from deploy.contracts import CONTROL_DT, CONTROL_JITTER_S


class Mode(str, Enum):
    WARMING = "warming"
    READY = "ready"
    TRACKING = "tracking"
    FAULT = "fault"
    STOPPED = "stopped"


def route_key(source_tracker, target_tracker, source_asset, target_asset):
    return source_tracker, target_tracker, source_asset, target_asset


class PolicyController:
    def __init__(self, policies, config, *, routes=None):
        self.policies = policies
        self.guard = CommandGuard(config["safety"], config["hardware"])
        route_records = config.get("offline_routes", []) if routes is None else routes
        self.routes = {route_key(**r) for r in route_records}
        self.ramp_steps = config["handoff_ramp_steps"]
        if not isinstance(self.ramp_steps, int) or self.ramp_steps < 1:
            raise ValueError("handoff_ramp_steps must be a positive integer")
        self.history = deque(maxlen=max(p.history_size for p in policies.values()))
        self.mode = Mode.WARMING
        self.active = self.asset = self.last_command = self.last_index = None
        self.segment_id = self.reference = None
        self.last_control_time = None
        self.ramp_source = None
        self.ramp_index = 0
        self.fault_reason = None

    def _fail(self, exc):
        self.mode = Mode.FAULT
        self.fault_reason = str(exc)

    def _check_control_sample(self, state, now):
        self.guard.state(state, now)
        if self.last_control_time is not None:
            dt = now - self.last_control_time
            if abs(dt - CONTROL_DT) > CONTROL_JITTER_S:
                raise SafetyFault("policy history requires 50 Hz sampled sensor frames")
        self.last_control_time = now

    def observe(self, state, previous_command, *, now):
        """Warm-up input is real RECORDED states plus the preceding applied command.

        Do not fabricate command history using current measured q on hardware.
        No robot commands are generated during this stage.
        """
        if self.mode not in {Mode.WARMING, Mode.READY}:
            raise SafetyFault(f"cannot warm in {self.mode.value}")
        try:
            self._check_control_sample(state, now)
            self.history.append((state, previous_command))
            self.last_command = previous_command
            if len(self.history) == self.history.maxlen:
                self.mode = Mode.READY
        except Exception as exc:
            self._fail(exc)
            raise

    def step(self, state, reference, index, tracker_id, asset_id, *, now, segment_id=None):
        if self.mode not in {Mode.READY, Mode.TRACKING}:
            raise SafetyFault(f"cannot infer in {self.mode.value}: {self.fault_reason}")
        try:
            self._check_control_sample(state, now)
            if tracker_id not in self.policies or not asset_id:
                raise SafetyFault("unknown tracker or missing asset identity")
            if not 0 <= index < len(reference.root_pos):
                raise SafetyFault("reference exhausted or index invalid")
            changing = self.active is not None and tracker_id != self.active
            segment_id = asset_id if segment_id is None else segment_id
            same_segment = (
                self.active == tracker_id
                and self.asset == asset_id
                and self.segment_id == segment_id
            )
            if same_segment and self.reference is not reference:
                raise SafetyFault("reference object changed within a segment")
            if (same_segment and index != self.last_index + 1) or (not same_segment and index != 0):
                raise SafetyFault("reference phase discontinuity")
            if changing:
                if self.ramp_source is not None:
                    raise SafetyFault("handoff already in progress")
                if route_key(self.active, tracker_id, self.asset, asset_id) not in self.routes:
                    raise SafetyFault(
                        "directed asset-pair is not admitted by the explicit execution routes"
                    )
            policy = self.policies[tracker_id]
            started = time.monotonic()
            if self.active is None or changing:
                policy.warm(list(self.history))
                self.ramp_source = self.last_command
                self.ramp_index = 0
            candidate = policy.step(state, reference, index)
            elapsed = time.monotonic() - started
            if elapsed > self.guard.limits["max_inference_s"]:
                raise SafetyFault(f"policy deadline missed: {elapsed:.6f}s")
            alpha = 1.0
            if self.ramp_source is not None:
                alpha = min(1.0, (self.ramp_index + 1) / self.ramp_steps)
                candidate = self.ramp_source.blend(candidate, alpha)
            self.guard.command(candidate, state, self.last_command)
            # Commit only after every gate; failed target inference never falls back to GMT.
            self.history.append((state, self.last_command))
            self.active, self.asset, self.last_index = tracker_id, asset_id, index
            self.segment_id, self.reference = segment_id, reference
            self.last_command = candidate
            self.mode = Mode.TRACKING
            if self.ramp_source is not None:
                self.ramp_index += 1
                if self.ramp_index >= self.ramp_steps:
                    self.ramp_source = None
            return candidate, {
                "mode": self.mode.value,
                "tracker": tracker_id,
                "asset": asset_id,
                "switch_committed": changing,
                "ramp_alpha": alpha,
                "inference_s": elapsed,
                "hardware_envelope_checked": bool(self.guard.envelope),
            }
        except Exception as exc:
            self._fail(exc)
            raise

    def stop(self):
        if self.mode != Mode.FAULT:
            self.mode = Mode.STOPPED
        # Not a physical stop: this class has no actuator access.


# Compatibility for callers of the original offline controller API.
ShadowController = PolicyController
