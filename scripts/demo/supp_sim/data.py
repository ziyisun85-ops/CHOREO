"""Read logged rollouts of the paper runs and expose them as time-indexed G1 states.

Nothing here simulates.  Every pose comes from a logged control step
(``telemetry/segment_*/native.npz``, canonical G1-29 order) or from a reference
that CHOREO itself computed and saved (``runtime/.../reference_frames.npz``).

Time convention: native row ``i`` is the state after control step ``i + 1``, so
it is shown at simulation time ``(i + 1) * dt``.  The paper's ``boundary_time``
(``start * dt`` of the first transition row) is then exactly the time of the
measured state CHOREO planned from (the previous segment's last row).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
import os as _os
_CHOREO_OUTPUTS = Path(_os.environ.get("CHOREO_OUTPUTS") or Path(__file__).resolve().parents[3] / "outputs")

import numpy as np

V3_VIEW = (_CHOREO_OUTPUTS / "transition_nogmt_study_20261105_v3/views/v3_table")
V3_RUN = (_CHOREO_OUTPUTS / "outline_transition_nogmt_20261105_v3")
V4_RUN = (_CHOREO_OUTPUTS / "outline_prepared_20261102_v4")
GEN_EVIDENCE = (_CHOREO_OUTPUTS / "source_all_trackers_20261027_v4")

TRACKER_NAMES = {
    "sonic_g1": "SONIC", "mimiclite_g1": "MimicLite", "twist2_g1": "TWIST2", "opentrack_g1": "OpenTrack",
    "hact_g1": "FRoM-W1", "from_w1_g1": "FRoM-W1", "holomotion_g1": "HoloMotion",
    "protomotions_gtp_g1": "ProtoMotions GTP", "humanoid_gpt_g1": "Humanoid-GPT",
}
METHOD_NAMES = {"direct": "Direct Concatenation", "fixed_hermite": "Fixed Hermite",
                "fixed_stand_bridge": "Fixed Stand Bridge", "choreo": "CHOREO"}
# Planner reasons -> transition family drawn on screen.
DECISION_KIND = {
    "best_boundary_pair_within_thresholds": "hermite", "adaptive_live_reject_hermite_fallback": "hermite",
    "adaptive_live_low_risk_hermite": "hermite", "fixed_hermite": "hermite",
    "adaptive_safe_stand_fallback": "stand", "fixed_stand_bridge": "stand",
    "target_reached_through_transition_library": "bridge",
}
STAND_BRIDGE_ASSET = "sm_5108426ae30e"


def trial_name(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()[:24]


def transition_dir(method: str, task: str, seed: int) -> Path:
    """Table 4 episode (v3 view; symlink resolved to the run that produced it)."""
    return (V3_VIEW / "episodes/transition" / trial_name(f"transition|{method}|{task}|{seed}")).resolve()


def fixed_dir(tracker: str, task: str, seed: int) -> Path:
    """Table 2 fixed-Tracker episode (v4; valid for instructions unchanged in v3)."""
    tracker = {"hact_g1": "from_w1_g1"}.get(tracker, tracker)
    return V4_RUN / "episodes/fixed" / trial_name(f"fixed|fixed:{tracker}|{task}|{seed}")


def wxyz_from_xyzw(q):
    q = np.asarray(q, dtype=np.float64)
    return q[..., [3, 0, 1, 2]]


def yaw_of_wxyz(q) -> float:
    w, x, y, z = (float(v) for v in q)
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def quat_yaw(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def slerp(q0, q1, a: float) -> np.ndarray:
    q0, q1 = np.asarray(q0, float), np.asarray(q1, float)
    dot = float(np.dot(q0, q1))
    if dot < 0:
        q1, dot = -q1, -dot
    if dot > 0.9995:
        q = q0 + a * (q1 - q0)
        return q / np.linalg.norm(q)
    theta = np.arccos(dot)
    return (np.sin((1 - a) * theta) * q0 + np.sin(a * theta) * q1) / np.sin(theta)


def interp_qpos(q0, q1, a: float) -> np.ndarray:
    out = (1 - a) * np.asarray(q0, float) + a * np.asarray(q1, float)
    out[3:7] = slerp(q0[3:7], q1[3:7], a)
    return out


def reanchor(qpos, anchor_qpos) -> np.ndarray:
    """CHOREO's single-frame reanchor: XY and yaw from the anchor, height and posture kept."""
    out = np.array(qpos, dtype=np.float64)
    delta = yaw_of_wxyz(anchor_qpos[3:7]) - yaw_of_wxyz(out[3:7])
    out[3:7] = quat_mul(quat_yaw(delta), out[3:7])
    out[:2] = anchor_qpos[:2]
    return out


@dataclass
class Segment:
    sid: str
    kind: str          # stabilization | skill | transition
    start: int         # first native row
    stop: int          # one past the last row
    runtime: Path | None

    def t0(self, dt):  # time of the measured state the segment starts from
        return self.start * dt

    def t1(self, dt):  # time of the segment's last row
        return self.stop * dt


class Run:
    """One logged rollout: concatenated native rows plus segment/boundary metadata."""

    def __init__(self, directory: Path, label: str):
        self.dir = Path(directory)
        self.label = label
        self.record = json.loads((self.dir / "episode.json").read_text())
        trace = np.load(self.dir / "telemetry/sequence_trace.npz", allow_pickle=True)
        self.dt = float(trace["dt"])
        names = [str(s) for s in trace["segment"]]
        kinds = [str(k) for k in trace["kind"]]
        self.fall_flag = np.asarray(trace["fall_detected"], dtype=bool)
        rows, vel = [], []
        for seg_dir in sorted((self.dir / "telemetry").glob("segment_*")):
            with np.load(seg_dir / "native.npz") as z:
                if "evaluation_qpos" not in z.files:
                    raise ValueError(f"{seg_dir}: no canonical evaluation_qpos")
                rows.append(np.asarray(z["evaluation_qpos"], dtype=np.float64))
                vel.append(np.asarray(z["evaluation_qvel"], dtype=np.float64))
        self.qpos = np.concatenate(rows)
        self.qvel = np.concatenate(vel)
        if len(self.qpos) != len(names):
            raise ValueError(f"{self.dir}: native rows {len(self.qpos)} != trace rows {len(names)}")
        runtime = {}
        for manifest in self.dir.glob("runtime/trial_*/segment_*/segment_manifest.json"):
            runtime[json.loads(manifest.read_text())["segment_id"]] = manifest.parent
        self.segments: list[Segment] = []
        for i, (name, kind) in enumerate(zip(names, kinds)):
            if not self.segments or self.segments[-1].sid != name:
                self.segments.append(Segment(name, kind, i, i + 1, runtime.get(name)))
            else:
                self.segments[-1].stop = i + 1
        self.attempts = {a["index"]: a for a in self.record.get("attempts") or []}
        self.boundaries = {b["boundary_id"]: b for b in self.record.get("boundaries") or []}

    # ---- time ------------------------------------------------------------------------
    @property
    def n(self) -> int:
        return len(self.qpos)

    @property
    def t_end(self) -> float:
        """Time of the last logged state (= executed control steps x dt)."""
        return self.n * self.dt

    def row_time(self, row: int) -> float:
        return (row + 1) * self.dt

    def state(self, t: float) -> np.ndarray:
        f = t / self.dt - 1.0
        if f <= 0:
            return self.qpos[0].copy()
        if f >= self.n - 1:
            return self.qpos[-1].copy()
        i = int(np.floor(f))
        return interp_qpos(self.qpos[i], self.qpos[i + 1], f - i)

    def root_velocity(self, t: float) -> np.ndarray:
        row = int(np.clip(round(t / self.dt - 1.0), 0, self.n - 1))
        return self.qvel[row, :3].copy()

    # ---- outcome -----------------------------------------------------------------------
    @property
    def fell(self) -> bool:
        return bool(self.record.get("fall"))

    @property
    def success(self) -> bool:
        return bool(self.record.get("success"))

    def fall_row(self) -> int | None:
        """First row of the logged fall: the 5-frame height/tilt rule, else the row at which
        the Tracker terminated the segment on its own fall check."""
        if not self.fell:
            return None
        flagged = np.flatnonzero(self.fall_flag)
        return int(flagged[0]) if len(flagged) else self.n - 1

    def fall_time(self) -> float | None:
        row = self.fall_row()
        return None if row is None else self.row_time(row)

    def done_time(self) -> float | None:
        return self.t_end if self.success else None

    # ---- structure -----------------------------------------------------------------------
    def segment(self, prefix: str) -> Segment:
        hits = [s for s in self.segments if s.sid.startswith(prefix)]
        if len(hits) != 1:
            raise KeyError(f"{self.dir}: {len(hits)} segments match {prefix!r}")
        return hits[0]

    def skill_segments(self) -> list[Segment]:
        return [s for s in self.segments if s.kind == "skill"]

    def boundary_kind(self, k: int) -> str:
        attempt = self.attempts.get(k)
        if attempt is None:
            return "direct" if self.record.get("transition_method") == "direct" else "none"
        if attempt.get("decision") == "direct":
            return "direct"
        return DECISION_KIND.get(attempt.get("reason"), attempt.get("decision"))

    def transition_segments(self, k: int) -> list[Segment]:
        """Segments executed between skill k and skill k+1 (1-based boundary id)."""
        skills = self.skill_segments()
        if k >= len(skills):
            stop = self.n
        else:
            stop = skills[k].start
        start = skills[k - 1].stop
        return [s for s in self.segments if s.start >= start and s.stop <= stop and s.kind == "transition"]

    def boundary_time(self, k: int) -> float:
        return float(self.boundaries[k]["boundary_time"])

    def reference(self, seg: Segment) -> dict:
        with np.load(seg.runtime / "reference_frames.npz") as z:
            return {"fps": float(z["fps"]), "root_pos": np.asarray(z["root_pos"], float),
                    "root_rot": np.asarray(z["root_rot"], float), "dof_pos": np.asarray(z["dof_pos"], float)}

    def measured_state(self, seg: Segment) -> dict:
        with np.load(seg.runtime / "robot_state_final.npz") as z:
            return {k: np.asarray(z[k], float) for k in z.files}

    def action_timeline(self, labels: dict[str, str]) -> list[dict]:
        """Blocks for the on-screen action bar: skills and the transition executed at each boundary."""
        blocks = []
        skills = self.skill_segments()
        actions = self.record["actions"]
        for i, action in enumerate(actions):
            seg = skills[i] if i < len(skills) else None
            blocks.append({"kind": "action", "label": labels[action],
                           "t0": seg.t0(self.dt) if seg else None, "t1": seg.t1(self.dt) if seg else None})
            if i + 1 < len(actions):
                k = i + 1
                kind = self.boundary_kind(k)
                segs = self.transition_segments(k) if seg is not None and k in self.attempts else []
                blocks.append({"kind": kind, "label": {"hermite": "H", "stand": "S", "bridge": "B"}.get(kind, ""),
                               "t0": segs[0].t0(self.dt) if segs else None,
                               "t1": segs[-1].t1(self.dt) if segs else None})
        return blocks

    def stand_intervals(self) -> list[tuple[float, float]]:
        """Time intervals of executed stand fallbacks (seam + stand bridge + post)."""
        out = []
        for k in sorted(self.attempts):
            if self.boundary_kind(k) != "stand":
                continue
            segs = self.transition_segments(k)
            if segs:
                out.append((segs[0].t0(self.dt), segs[-1].t1(self.dt)))
        return out


def reference_qpos(ref: dict, index: int) -> np.ndarray:
    index = int(np.clip(index, 0, len(ref["root_pos"]) - 1))
    return np.concatenate([ref["root_pos"][index], wxyz_from_xyzw(ref["root_rot"][index]), ref["dof_pos"][index]])


def reference_at(ref: dict, t: float) -> np.ndarray:
    f = float(np.clip(t * ref["fps"], 0, len(ref["root_pos"]) - 1))
    i = int(np.floor(f))
    j = min(i + 1, len(ref["root_pos"]) - 1)
    return interp_qpos(reference_qpos(ref, i), reference_qpos(ref, j), f - i)


class NativeClip:
    """A single-segment rollout without sequence telemetry (the generated-source evidence runs)."""

    def __init__(self, directory: Path, label: str):
        self.dir = Path(directory)
        self.label = label
        self.record = json.loads((self.dir / "episode.json").read_text())
        with np.load(self.dir / "native.npz") as z:
            self.qpos = np.asarray(z["evaluation_qpos"], dtype=np.float64)
            self.dt = float(z["control_dt"])

    @property
    def n(self) -> int:
        return len(self.qpos)

    @property
    def t_end(self) -> float:
        return self.n * self.dt

    def state(self, t: float) -> np.ndarray:
        f = t / self.dt - 1.0
        if f <= 0:
            return self.qpos[0].copy()
        if f >= self.n - 1:
            return self.qpos[-1].copy()
        i = int(np.floor(f))
        return interp_qpos(self.qpos[i], self.qpos[i + 1], f - i)
