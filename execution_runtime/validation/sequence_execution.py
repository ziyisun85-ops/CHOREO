"""Native sequence telemetry and outline metrics through the normal Runtime.

Observed prefixes only. Control clocks and native model differences are retained.
"""
from pathlib import Path
import numpy as np

from execution_runtime.validation.skill_execution import SkillTrajectory, expected_control_steps
from execution_runtime.validation.transition_metrics import seam_metrics, tracking_errors


class SequenceCapture:
    def __init__(self, harness, directory, repo_root, seed, impulse_mps=.03):
        self.harness, self.directory, self.repo_root = harness, Path(directory), Path(repo_root)
        self.seed, self.impulse_mps = seed, impulse_mps
        self.impulse_applied = False
        self.context = None
        self.segments, self.attempts, self.traces = [], [], []
        execute, planning = harness._execute_segment, harness.transition_planner.plan
        factory = harness.tracker_adapter.factory
        create = factory.create
        wrapped = set()

        def execute_segment(segment, *args, **kwargs):
            self.context = segment
            first = len(self.traces)
            try:
                result = execute(segment, *args, **kwargs)
            except Exception:
                self.segments.append({"id": segment.segment_id, "kind": segment.segment_type,
                                      "action": segment.skill_name, "trace_indices": list(range(first, len(self.traces))),
                                      "success": False, "reason": "runtime_exception"})
                raise
            self.segments.append({"id": segment.segment_id, "kind": segment.segment_type,
                                  "action": segment.skill_name, "asset_id": result.asset_id,
                                  "trace_indices": list(range(first, len(self.traces))),
                                  "success": bool(result.success), "reason": result.failed_reason,
                                  "diagnostics": result.diagnostics or {}})
            return result

        def plan(*args, **kwargs):
            attempt = {"index": len(self.attempts)+1, "trace_index": len(self.traces), "decision": "runtime_failure"}
            self.attempts.append(attempt)
            result = planning(*args, **kwargs)
            attempt.update(decision=result.decision, reason=result.reason, diagnostics=result.diagnostics)
            return result

        def make(tracker):
            adapter = create(tracker)
            if id(adapter) in wrapped:
                return adapter
            wrapped.add(id(adapter))
            track = adapter.track

            def record(reference, **kwargs):
                from dataclasses import replace
                if not self.impulse_applied and self.context.segment_type == "skill":
                    state = adapter.get_state()
                    delta = np.r_[np.random.default_rng(self.seed).uniform(-self.impulse_mps, self.impulse_mps, 2), 0.]
                    adapter.reset(replace(state, root_lin_vel=np.asarray(state.root_lin_vel)+delta))
                    self.impulse_applied = True
                path = self.directory / f"segment_{len(self.traces):04d}"
                path.mkdir(parents=True, exist_ok=True)
                trace = SkillTrajectory(adapter, reference, self.repo_root, path)
                item = {"trace": trace, "kind": self.context.segment_type, "action": self.context.skill_name,
                        "segment_id": self.context.segment_id, "tracker_id": tracker,
                        "planned_frames": expected_control_steps(reference, adapter.spec)}
                self.traces.append(item)
                kwargs.update(trace.kwargs())
                try:
                    return track(reference, **kwargs)
                finally:
                    # Preserve a recorded prefix even if Runtime processing subsequently fails.
                    trace.finish_external()
                    trace.save()
            adapter.track = record
            return adapter

        harness._execute_segment, harness.transition_planner.plan = execute_segment, plan
        factory.create = make

    def evaluate(self, actions, *, threshold_m=.3, half_window_s=.2):
        import mujoco
        from execution_runtime.g1_joints import G1_23_JOINT_NAMES
        arrays = {k: [] for k in ("actual", "reference", "q", "dq", "ref_q", "ref_dq", "height", "tilt", "kind", "segment")}
        offsets = [0]
        dts = set()
        for item in self.traces:
            trace = item["trace"]
            count = len(trace.actual)
            offsets.append(offsets[-1]+count)
            if not count:
                continue
            dts.add(trace.dt)
            ids = [mujoco.mj_name2id(trace.model, mujoco.mjtObj.mjOBJ_JOINT, n) for n in G1_23_JOINT_NAMES]
            if min(ids) < 0 or len(trace.qvel) != count:
                raise ValueError("Missing named joint positions/velocities in observed prefix")
            qa = trace.model.jnt_qposadr[ids]
            va = trace.model.jnt_dofadr[ids]
            qref = np.asarray(trace.ref_qpos)[:, qa]
            channels = dict(actual=trace.actual, reference=trace.target, q=np.asarray(trace.qpos)[:, qa],
                            dq=np.asarray(trace.qvel)[:, va], ref_q=qref,
                            ref_dq=np.gradient(qref, trace.dt, axis=0) if count > 1 else np.zeros_like(qref),
                            height=np.asarray(trace.qpos)[:, 2], tilt=trace.torso_tilt_deg,
                            kind=[item["kind"]]*count, segment=[item["segment_id"]]*count)
            for key, values in channels.items():
                arrays[key].extend(values)
        if len(dts) > 1:
            raise ValueError("A complete sequence must use one Tracker/control clock")
        dt = next(iter(dts), .02)
        a = {key: np.asarray(value) for key, value in arrays.items()}
        n = len(a["height"])
        fall = np.zeros(n, dtype=bool)
        streak = 0
        for i, bad in enumerate((a["height"] < .2) | (a["tilt"] > 120)):
            streak = streak+1 if bad else 0
            fall[i] = streak >= 5
        valid = np.isin(a["kind"], ["skill", "transition"])
        transition_mask = np.zeros(n, dtype=bool)
        frame_error, velocity = (np.array([]), np.array([]))
        if n:
            frame_error, velocity = tracking_errors(a["actual"][:, 1:]-a["actual"][:, :1],
                                                    a["reference"][:, 1:]-a["reference"][:, :1], dt)
        skills = [s for s in self.segments if s["kind"] == "skill"]
        boundaries = []
        half = round(half_window_s/dt)
        for index in range(1, len(actions)):
            attempt = next((x for x in self.attempts if x["index"] == index), None)
            target = skills[index] if len(skills) > index else None
            traces = target["trace_indices"] if target else []
            entry = offsets[traces[0]] if traces and offsets[traces[-1]+1] > offsets[traces[0]] else None
            start = offsets[attempt["trace_index"]] if attempt else None
            reject = bool(attempt and attempt["decision"] == "reject")
            success = bool(attempt and not reject and entry is not None and target["action"] == actions[index]
                           and not np.any(fall[start:entry+1]) and frame_error[entry] <= threshold_m)
            between = [s for s in self.segments if s["kind"] == "transition" and s["trace_indices"]
                       and start is not None and offsets[s["trace_indices"][0]] >= start
                       and (entry is None or offsets[s["trace_indices"][0]] < entry)]
            success = success and all(s["success"] for s in between)
            edge_indices = []
            if start is not None:
                stop = min(n, entry+half if entry is not None else n)
                transition_mask[max(0, start-half):stop] = True
                edge_indices = sorted({start, *[offsets[s["trace_indices"][0]] for s in between], *([entry] if entry is not None else [])})
            boundaries.append({"boundary_id": index, "planned": True, "reached": attempt is not None,
                "attempted": attempt is not None, "transition_success": bool(success), "reject": reject,
                "transition_failure_reason": None if success else "not_reached" if not attempt else attempt.get("reason", "target_not_entered"),
                "entry_error_m": float(frame_error[entry]) if entry is not None else None,
                "boundary_time": start*dt if start is not None else None,
                "window_start": max(0, start-half)*dt if start is not None else None,
                "window_end": stop*dt if start is not None else None,
                "bridge_ids": [s.get("asset_id") for s in between],
                "edges": [{"sample_index": edge, "reference": seam_metrics(a["ref_q"], a["ref_dq"], edge, dt, half),
                           "executed": seam_metrics(a["q"], a["dq"], edge, dt, half)} for edge in edge_indices]})
        transition_mask &= valid
        segment_mask = valid & ~transition_mask
        def mean(values):
            return float(np.mean(values)) if len(values) else None
        metrics = {"observed_frames": int(valid.sum()), "all_observed_frames": n,
                   "planned_frames": sum(x["planned_frames"] for x in self.traces), "control_dt": dt,
                   "sequence_mpjpe_m": mean(frame_error[valid]),
                   "e_max_m": float(frame_error[valid].max()) if valid.any() else None,
                   "global_mpjpe_m": mean(np.linalg.norm(a["actual"][valid, 1:]-a["reference"][valid, 1:], axis=-1).mean(axis=-1)) if valid.any() else None,
                   "transition_mpjpe_m": mean(frame_error[transition_mask]), "transition_frames": int(transition_mask.sum()),
                   "sequence_velocity_error_m_s": mean(velocity[valid[1:] & valid[:-1]]),
                   "transition_velocity_error_m_s": mean(velocity[transition_mask[1:] & transition_mask[:-1]]),
                   "segment_velocity_error_m_s": mean(velocity[segment_mask[1:] & segment_mask[:-1]]),
                   "tracking_pass": bool(valid.any() and frame_error[valid].max() <= threshold_m)}
        native_fall = any(any(word in str(s.get("reason") or "").lower() for word in ("fall", "fell")) for s in self.segments)
        fell = bool(fall.any() or native_fall)
        complete = len(skills) == len(actions) and [s["action"] for s in skills] == actions and all(s["success"] for s in self.segments)
        a.update(frame_error=frame_error, fall_detected=fall, transition_mask=transition_mask, valid_mask=valid, dt=np.array(dt))
        self.directory.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(self.directory / "sequence_trace.npz", **a)
        return {"success": bool(complete and not fell and metrics["tracking_pass"] and all(b["transition_success"] for b in boundaries)),
                "completed": bool(complete), "fall": fell, "metrics": metrics, "boundaries": boundaries,
                "executed_trackers": sorted({t["tracker_id"] for t in self.traces}), "segments": self.segments,
                "attempts": self.attempts}
