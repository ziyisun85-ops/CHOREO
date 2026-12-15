"""Frozen one-tick inference adapters for measured states (no simulator I/O).

The existing ExternalTracker worker executes a simulated rollout and cannot
serve as a hardware policy. SONIC follows its released native G1 contract.
"""
from __future__ import annotations

from collections import deque

import numpy as np

from deploy.config import load_profile, resolve_path, verify_checkpoints
from deploy.contracts import LIVE_ADAPTER_IDS
from deploy.joints import G1_29, GMT_23, GMT_INDICES, WRIST_INDICES
from deploy.types import JointCommand, SensorState, vector

GMT_DEFAULT = np.array(
    [
        -0.2,
        0,
        0,
        0.4,
        -0.2,
        0,
        -0.2,
        0,
        0,
        0.4,
        -0.2,
        0,
        0,
        0,
        0,
        0,
        0.4,
        0,
        1.2,
        0,
        -0.4,
        0,
        1.2,
    ],
    dtype=np.float32,
)


def require_profile(profile, names, obs_dim):
    if tuple(profile["native_joint_names"]) != names:
        raise ValueError("profile joint order differs from deployment adapter")
    if profile["observation_dimension"] != obs_dim or profile["policy_output_dimension"] != len(
        names
    ):
        raise ValueError("profile observation/action dimensions differ")
    scale = float(profile["action_scale"])
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("action scale must be finite and positive")
    for name in ("stiffness", "damping"):
        if np.any(vector(profile["pd_gains"][name], len(names), name) < 0):
            raise ValueError("profile PD gains must be non-negative")


class GMTPolicy:
    history_size = 20

    def __init__(self, profile, wrist_hold):
        require_profile(profile, GMT_23, 2154)
        self.profile = profile
        self.wrist_hold = wrist_hold
        self.history = deque(maxlen=20)
        self.last_action = np.zeros(23, np.float32)
        self.wrists = None
        self.model = None

    def load(self):
        verify_checkpoints(self.profile)
        import torch

        torch.set_num_threads(1)
        self.model = torch.jit.load(
            str(resolve_path(self.profile["checkpoint"])), map_location="cpu"
        )
        self.model.eval()

    def proprio(self, state, action):
        w, x, y, z = state.quat
        roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
        pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
        dq = state.dq[GMT_INDICES].copy()
        dq[[4, 5, 10, 11]] = 0
        norm = self.profile["normalization"]
        return np.concatenate(
            (
                state.gyro * norm["ang_vel_scale"],
                [roll, pitch],
                (state.q[GMT_INDICES] - GMT_DEFAULT) * norm["dof_pos_scale"],
                dq * norm["dof_vel_scale"],
                action,
            )
        ).astype(np.float32)

    def warm(self, history):
        if len(history) < self.history_size:
            raise ValueError("GMT needs 20 recorded sensor/command frames")
        self.history.clear()
        scale = self.profile["action_scale"]
        for state, previous_command in history[-20:]:
            action = (previous_command.q[GMT_INDICES] - GMT_DEFAULT) / scale
            self.history.append(self.proprio(state, action))
        self.last_action = action.copy()
        # Capture extra-joint hold at entry; do not follow moving measured q.
        self.wrists = history[-1][0].q[WRIST_INDICES].copy()

    def observation(self, state, reference, index):
        if len(self.history) != 20:
            raise ValueError("GMT history not warmed")
        prop = self.proprio(state, self.last_action)
        obs = np.concatenate((reference.gmt_mimic(index), prop, np.asarray(self.history).ravel()))
        self.history.append(prop)
        return vector(obs, 2154, "GMT observation")

    def step(self, state, reference, index):
        import torch

        if self.model is None:
            raise RuntimeError("GMT policy not loaded")
        obs = self.observation(state, reference, index)
        with torch.inference_mode():
            action = self.model(torch.from_numpy(obs[None])).cpu().numpy().reshape(-1)
        self.last_action = vector(action, 23, "GMT action")
        target = state.q.copy()
        target[GMT_INDICES] = GMT_DEFAULT + self.profile["action_scale"] * np.clip(action, -10, 10)
        target[WRIST_INDICES] = self.wrists
        kp = np.full(29, self.wrist_hold["kp"], np.float32)
        kd = np.full(29, self.wrist_hold["kd"], np.float32)
        kp[GMT_INDICES] = self.profile["pd_gains"]["stiffness"]
        kd[GMT_INDICES] = self.profile["pd_gains"]["damping"]
        return JointCommand(target, kp, kd)


class SonicPolicy:
    history_size = 10

    def __init__(self, profile):
        require_profile(profile, G1_29, 1762)
        from execution_runtime.tracker.worker import (
            SONIC_DEFAULT,
            SONIC_MJ_TO_ISAAC,
            SONIC_ISAAC_TO_MJ,
            _sonic_gains,
        )

        self.profile = profile
        self.default = SONIC_DEFAULT.copy()
        self.to_isaac, self.to_sdk = SONIC_MJ_TO_ISAAC, SONIC_ISAAC_TO_MJ
        self.scale, self.kp, self.kd = _sonic_gains()
        self.history = deque(maxlen=10)
        self.last_action = np.zeros(29, np.float32)
        self.encoder = self.decoder = None
        self._reference = None

    def load(self):
        verify_checkpoints(self.profile)
        from deploy.sonic_contract import verify_layout

        verify_layout(resolve_path(self.profile["checkpoint"]).parent / "observation_config.yaml")
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.encoder = ort.InferenceSession(
            str(resolve_path(self.profile["checkpoint"])),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.decoder = ort.InferenceSession(
            str(resolve_path(self.profile["secondary_checkpoint"])),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        for session, output_name, inputs, outputs in (
            (self.encoder, "encoded_tokens", 1762, 64),
            (self.decoder, "action", 994, 29),
        ):
            inp, out = session.get_inputs(), session.get_outputs()
            if (
                len(inp) != 1
                or len(out) != 1
                or inp[0].name != "obs_dict"
                or out[0].name != output_name
                or inp[0].shape != [1, inputs]
                or out[0].shape != [1, outputs]
            ):
                raise ValueError("SONIC ONNX signature mismatch")

    def proprio(self, state, action):
        from execution_runtime.tracker.worker import _projected_gravity

        return {
            "ang": state.gyro.copy(),
            "q": (state.q - self.default)[self.to_isaac],
            "dq": state.dq[self.to_isaac],
            "action": action.copy(),
            "gravity": _projected_gravity(state.quat),
        }

    def warm(self, history):
        if len(history) < 10:
            raise ValueError("SONIC needs 10 recorded sensor/command frames")
        self.history.clear()
        for state, previous_command in history[-10:]:
            action = ((previous_command.q - self.default) / self.scale)[self.to_isaac]
            self.history.append(self.proprio(state, action))
        self.last_action = action.astype(np.float32)

    def encoder_observation(self, state, reference, index):
        from execution_runtime.tracker.worker import _quat_6d_relative

        if self._reference is not reference:
            self.ref_q = reference.joint_pos[:, self.to_isaac]
            self.ref_dq = reference.joint_vel[:, self.to_isaac]
            self._reference = reference
        future = lambda a, step: reference.future(a, index, 10, step)
        orientations = np.concatenate(
            [_quat_6d_relative(state.quat, q) for q in future(reference.root_quat_wxyz, 5)]
        )
        from deploy.sonic_contract import OFFSETS

        obs = np.zeros(1762, dtype=np.float32)
        obs[OFFSETS["motion_joint_positions_10frame_step5"]] = future(self.ref_q, 5).ravel()
        obs[OFFSETS["motion_joint_velocities_10frame_step5"]] = future(self.ref_dq, 5).ravel()
        obs[OFFSETS["motion_anchor_orientation_10frame_step5"]] = orientations
        # G1 mode = scalar 0 + three padding zeros. Unused modalities stay zero.
        return vector(obs, 1762, "SONIC encoder observation")

    def decoder_observation(self, state, token):
        if len(self.history) != 10:
            raise ValueError("SONIC history not warmed")
        self.history.append(self.proprio(state, self.last_action))
        obs = np.concatenate(
            [vector(token, 64, "SONIC token")]
            + [
                np.concatenate([item[key] for item in self.history])
                for key in ("ang", "q", "dq", "action", "gravity")
            ]
        )
        return vector(obs, 994, "SONIC decoder observation")

    def step(self, state, reference, index):
        if self.encoder is None or self.decoder is None:
            raise RuntimeError("SONIC policy not loaded")
        obs = self.encoder_observation(state, reference, index)
        token = self.encoder.run(["encoded_tokens"], {"obs_dict": obs[None]})[0].reshape(-1)
        obs = self.decoder_observation(state, token)
        action = self.decoder.run(["action"], {"obs_dict": obs[None]})[0].reshape(-1)
        self.last_action = vector(action, 29, "SONIC action")
        return JointCommand(self.default + action[self.to_sdk] * self.scale, self.kp, self.kd)


def require_live_adapters(config, tracker_ids):
    """Reject unimplemented policies before any DDS writer or control acquisition."""
    selected = set(tracker_ids)
    missing = selected - set(config["trackers"])
    if missing:
        raise ValueError(f"bundle Tracker has no configured profile: {sorted(missing)}")
    unsupported = selected - set(LIVE_ADAPTER_IDS)
    if unsupported:
        raise ValueError(
            f"no native real-robot policy adapter for {sorted(unsupported)}; "
            "simulation worker cannot drive SDK2"
        )
    return selected


def load_policies(config, tracker_ids=None):
    selected = require_live_adapters(
        config, config["trackers"] if tracker_ids is None else tracker_ids
    )
    policies = {}
    if "gmt_g1" in selected:
        policies["gmt_g1"] = GMTPolicy(
            load_profile(config["trackers"]["gmt_g1"], "gmt_g1"), config["gmt_wrist_hold"]
        )
    if "sonic_g1" in selected:
        policies["sonic_g1"] = SonicPolicy(load_profile(config["trackers"]["sonic_g1"], "sonic_g1"))
    if set(policies) != selected:
        raise RuntimeError(f"native policy factory missing: {sorted(selected - set(policies))}")
    for policy in policies.values():
        policy.load()
    return policies


def warm_models(policies, segments):
    """Cold allocation/inference before control acquisition, with synthetic input.

    This is not measured-state warmup; controller.warm replaces all histories.
    """
    for name, policy in policies.items():
        ref = next((r for row, r in segments if row["tracker_id"] == name), segments[0][1])
        s = SensorState(0.0, 0, ref.joint_pos[0], np.zeros(29), ref.root_quat_wxyz[0], np.zeros(3))
        command = JointCommand(s.q, np.ones(29), np.ones(29))
        policy.warm([(s, command)] * 20)
        for _ in range(3):
            policy.step(s, ref, 0)
    for row, ref in segments:
        if row["tracker_id"] == "gmt_g1":
            ref.gmt_mimic(0)  # allocate sampler off the 50 Hz loop
