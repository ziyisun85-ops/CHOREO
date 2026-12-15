"""Transform a Skill clip to honor per-action task-plan timing parameters.

The task-plan layer can request, per action:
- ``duration``     : how long the action should play, in seconds.
- ``speed``        : playback rate (1.0 = native; 2.0 = twice as fast).
- ``start_offset`` : seconds into the clip to start from.
- ``loopable``     : whether the clip may be cyclically repeated to fill a
                     duration longer than the remaining clip.

A single phase-based sampler unifies resampling (speed), exact duration, and
cyclic looping. For loopable clips, each completed cycle adds the window's net
planar root displacement so forward progress continues instead of teleporting
back. Non-loopable clips that are asked for more than they contain are
clamped (never fabricated) and the shortfall is recorded in the TimingReport.

This module is additive: the orchestrator only calls it when a timing parameter
is set or a cyclic clip must be extended; the default slice path is unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from execution_runtime.reference_ops import _slerp_xyzw, slice_motion_to_reference_frames
from execution_runtime.robot_state import ReferenceFrames


@dataclass
class TimingReport:
    requested_duration: Optional[float]
    realized_duration: float
    speed: float
    start_offset: float
    start_frame: int
    out_frames: int
    loop_cycles: int
    clamped: bool
    output_fps: float


def _phase_sample(
    window: ReferenceFrames,
    out_frames: int,
    speed: float,
    loop: bool,
    net_delta_xy: np.ndarray,
    output_fps: float,
) -> Tuple[ReferenceFrames, int]:
    """Sample ``window`` at ``out_frames`` output frames advancing ``speed``
    source-frames per output frame. When ``loop`` is True the source phase wraps
    and each completed cycle adds ``net_delta_xy`` to the planar root position.

    Returns (frames, loop_cycles).
    """
    out_frames = max(1, int(out_frames))
    W = int(window.root_pos.shape[0])
    has_lbp = window.local_body_pos is not None

    if W < 2:
        # Degenerate clip: just repeat the single frame.
        rp = np.repeat(window.root_pos[:1], out_frames, axis=0).astype(np.float32)
        rr = np.repeat(window.root_rot[:1], out_frames, axis=0).astype(np.float32)
        dp = np.repeat(window.dof_pos[:1], out_frames, axis=0).astype(np.float32)
        lbp = (
            np.repeat(window.local_body_pos[:1], out_frames, axis=0).astype(np.float32)
            if has_lbp
            else None
        )
        return ReferenceFrames(
            fps=float(output_fps),
            root_pos=rp,
            root_rot=rr,
            dof_pos=dp,
            local_body_pos=lbp,
        ), 0

    span = float(W - 1)  # last valid source index (also the loop period)
    root_pos = np.empty((out_frames, 3), dtype=np.float32)
    root_rot = np.empty((out_frames, 4), dtype=np.float32)
    dof_pos = np.empty((out_frames, window.dof_pos.shape[1]), dtype=np.float32)
    local_body_pos = (
        np.empty((out_frames,) + window.local_body_pos.shape[1:], dtype=np.float32)
        if has_lbp
        else None
    )
    max_cycle = 0
    for i in range(out_frames):
        src = i * float(speed)
        if loop:
            cycle = int(src // span)
            phase = src - cycle * span
        else:
            cycle = 0
            phase = min(src, span)
        max_cycle = max(max_cycle, cycle)
        f0 = int(np.floor(phase))
        f0 = min(f0, W - 2)
        frac = float(phase - f0)
        f1 = f0 + 1

        root_pos[i] = (1.0 - frac) * window.root_pos[f0] + frac * window.root_pos[f1]
        root_pos[i, :2] += cycle * net_delta_xy
        root_rot[i] = _slerp_xyzw(window.root_rot[f0], window.root_rot[f1], np.array([frac], dtype=np.float32))[0]
        dof_pos[i] = (1.0 - frac) * window.dof_pos[f0] + frac * window.dof_pos[f1]
        if has_lbp:
            local_body_pos[i] = (1.0 - frac) * window.local_body_pos[f0] + frac * window.local_body_pos[f1]

    frames = ReferenceFrames(
        fps=float(output_fps),
        root_pos=root_pos,
        root_rot=root_rot,
        dof_pos=dof_pos,
        local_body_pos=local_body_pos,
    )
    return frames, max_cycle


def _make_cyclic(window: ReferenceFrames, k: int) -> ReferenceFrames:
    """Cross-fade the last ``k`` frames of ``window`` toward its first frame so
    the wrap point is continuous for looping. Planar root translation is left to
    the per-cycle ``net_delta_xy`` offset; only pose (dof / root height / orient)
    and the local seam are smoothed. The net planar displacement is preserved by
    measuring it before the fade.
    """
    W = int(window.root_pos.shape[0])
    if W < 4 or k <= 0:
        return window
    k = min(k, W // 2)
    out = ReferenceFrames(
        fps=window.fps,
        root_pos=window.root_pos.copy(),
        root_rot=window.root_rot.copy(),
        dof_pos=window.dof_pos.copy(),
        local_body_pos=window.local_body_pos.copy() if window.local_body_pos is not None else None,
    )
    first_dof = window.dof_pos[0]
    first_z = window.root_pos[0, 2]
    first_rot = window.root_rot[0]
    for j in range(k):
        idx = W - k + j
        w = (j + 1) / (k + 1)  # fade weight toward the first frame near the end
        out.dof_pos[idx] = (1.0 - w) * window.dof_pos[idx] + w * first_dof
        out.root_pos[idx, 2] = (1.0 - w) * window.root_pos[idx, 2] + w * first_z
        out.root_rot[idx] = _slerp_xyzw(window.root_rot[idx], first_rot, np.array([w], dtype=np.float32))[0]
        if out.local_body_pos is not None:
            out.local_body_pos[idx] = (
                (1.0 - w) * window.local_body_pos[idx] + w * window.local_body_pos[0]
            )
    return out


def apply_timing(
    motion,
    *,
    start_frame: int,
    base_end_frame: Optional[int],
    fps: float,
    duration: Optional[float] = None,
    speed: Optional[float] = None,
    start_offset: Optional[float] = None,
    loopable: bool = False,
    output_fps: Optional[float] = None,
    requested_frames: Optional[int] = None,
) -> Tuple[ReferenceFrames, TimingReport]:
    """Build timed reference frames for one action.

    ``start_frame`` is the matcher-selected anchor; ``base_end_frame`` is the
    matcher's end (used when no explicit duration is given). The realized output
    has exactly ``round(duration*fps)`` frames when a duration is given and it
    fits (or the clip is loopable); otherwise it is clamped to what the clip
    provides and ``TimingReport.clamped`` is True.
    """
    source_fps = float(motion.fps)
    fps = float(fps)
    out_fps = float(output_fps or fps)
    speed_v = float(speed) if speed and speed > 0 else 1.0
    offset_v = float(start_offset) if start_offset else 0.0
    effective_speed = (source_fps / out_fps) * speed_v

    num_frames = int(motion.num_frames)
    start = int(start_frame) + int(round(offset_v * source_fps))
    start = int(np.clip(start, 0, max(0, num_frames - 1)))

    if base_end_frame is None:
        base_end_frame = num_frames
    base_end_frame = int(min(max(base_end_frame, start + 1), num_frames))

    # Window available for sampling/looping = from start to end of clip.
    window = slice_motion_to_reference_frames(motion, start, num_frames)
    avail = int(window.root_pos.shape[0])  # frames available from start

    if requested_frames is not None:
        out_frames = max(1, int(requested_frames))
    elif duration is not None:
        out_frames = max(1, int(round(float(duration) * out_fps)))
    else:
        out_frames = max(1, int(round((base_end_frame - start) / effective_speed)))

    net_delta_xy = (window.root_pos[-1, :2] - window.root_pos[0, :2]).astype(np.float32)

    max_src = (out_frames - 1) * effective_speed  # furthest source index needed
    clamped = False
    use_loop = False
    if max_src > (avail - 1):
        if loopable and avail >= 2:
            use_loop = True
        else:
            out_frames = max(1, int(np.floor((avail - 1) / effective_speed)) + 1)
            clamped = True

    if use_loop:
        # Smooth the wrap (clip-end pose -> clip-start pose) so cyclic repeats do
        # not teleport. Planar net displacement is preserved (only z/dof/orient
        # are faded), so per-cycle forward progress stays correct.
        window = _make_cyclic(window, k=min(8, avail // 4))
    else:
        # Non-loop path only needs the window it will actually traverse.
        last_src = int(np.ceil((out_frames - 1) * effective_speed)) + 1
        window = slice_motion_to_reference_frames(
            motion, start, min(start + max(2, last_src), num_frames)
        )
        net_delta_xy = np.zeros(2, dtype=np.float32)

    frames, loop_cycles = _phase_sample(
        window,
        out_frames,
        effective_speed,
        use_loop,
        net_delta_xy,
        out_fps,
    )
    report = TimingReport(
        requested_duration=float(duration) if duration is not None else None,
        realized_duration=float(out_frames) / out_fps,
        speed=speed_v,
        start_offset=offset_v,
        start_frame=start,
        out_frames=int(out_frames),
        loop_cycles=int(loop_cycles),
        clamped=clamped,
        output_fps=float(out_fps),
    )
    return frames, report


def timing_requested(duration, speed, start_offset) -> bool:
    """True when any non-default timing transform is requested (speed/offset).

    ``duration`` alone within the clip is handled by the existing slice path;
    speed and start_offset always require the timing transform.
    """
    if speed is not None and float(speed) != 1.0:
        return True
    if start_offset is not None and float(start_offset) != 0.0:
        return True
    return False
