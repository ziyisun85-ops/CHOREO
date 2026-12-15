"""Minimal HumaSkill wrapper around upstream GMR for the 23 DoF G1 XML."""
from __future__ import annotations

import atexit
import json
import os
from pathlib import Path
import queue
import subprocess
import tempfile
import threading
from typing import Any, Dict

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from source_adapter.feature_extraction import populate_skill_features
from source_adapter.physical_refinement import refine_gmr_reference
from source_adapter.skill import (
    Skill,
    SkillBoundaries,
    SkillRecoveryMeta,
    SkillRole,
    SkillSource,
    SkillTrackingMeta,
    load_skill,
)
from source_adapter.diffusion.humanml3d_retarget import (
    G1_DOF_INDICES,
    _qvel_from_qpos,
    _resample_frames,
    load_joint_limits,
)


EXPECTED_JOINT_ORDER = [
    name for name, _idx in sorted(G1_DOF_INDICES.items(), key=lambda item: item[1])
]
MDM_ENTRY_BLEND_SKILL = "stable_stand_bridge"
MDM_ENTRY_BLEND_FRAMES = 30


class _GMRWorkerPool:
    def __init__(self, command: list[str], size: int) -> None:
        self.command = command
        self.size = size
        self.available = queue.Queue()
        self.processes: list[subprocess.Popen] = []
        self.start_lock = threading.Lock()
        atexit.register(self.close)

    def _new_process(self) -> subprocess.Popen:
        process = subprocess.Popen(
            self.command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self.processes.append(process)
        return process

    def _ensure_started(self) -> None:
        if self.processes:
            return
        with self.start_lock:
            if self.processes:
                return
            for _ in range(self.size):
                self.available.put(self._new_process())

    def run(self, request: dict) -> dict:
        self._ensure_started()
        for attempt in range(2):
            process = self.available.get()
            keep = False
            try:
                if process.poll() is not None:
                    process = self._new_process()
                assert process.stdin is not None and process.stdout is not None
                process.stdin.write(json.dumps(request) + "\n")
                process.stdin.flush()
                line = process.stdout.readline()
                if not line:
                    raise RuntimeError("persistent GMR worker exited without a response")
                response = json.loads(line)
                keep = process.poll() is None
                return response
            except (BrokenPipeError, OSError, RuntimeError, json.JSONDecodeError):
                if process.poll() is None:
                    process.terminate()
                if attempt:
                    raise
            finally:
                if keep:
                    self.available.put(process)
                elif attempt == 0:
                    self.available.put(self._new_process())
        raise RuntimeError("persistent GMR worker failed")

    def close(self) -> None:
        for process in self.processes:
            if process.poll() is not None:
                continue
            try:
                assert process.stdin is not None
                process.stdin.write('{"command":"close"}\n')
                process.stdin.flush()
                process.wait(timeout=5)
            except (BrokenPipeError, OSError, subprocess.TimeoutExpired):
                process.terminate()


class GMRRetargetAdapter:
    def __init__(
        self,
        *,
        repo_root: str | Path = ".",
        gmr_root: str | Path = "third_party/GMR",
        gmr_python: str | Path | None = None,
        robot_xml_path: str | Path = "assets/robots/g1/g1.xml",
        smplx_body_model_path: str | Path | None = None,
        worker_count: int | None = None,
        smplx_device: str | None = None,
        align_heading_to_stand: bool = False,
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.gmr_root = self._resolve(
            os.environ.get("HUMASKILL_GMR_ROOT", str(gmr_root))
        )
        self.gmr_python = (
            self._resolve_executable(gmr_python)
            if gmr_python is not None
            else self._resolve_executable(os.environ["HUMASKILL_GMR_PYTHON"])
            if os.environ.get("HUMASKILL_GMR_PYTHON")
            else self._default_gmr_python()
        )
        self.robot_xml_path = self._resolve(robot_xml_path)
        self.smplx_body_model_path = self._resolve(
            smplx_body_model_path or os.environ.get("HUMASKILL_SMPLX_BODY_MODELS")
        )
        self.worker_count = int(
            worker_count
            if worker_count is not None
            else os.environ.get("HUMASKILL_GMR_WORKERS", "0")
        )
        if not 0 <= self.worker_count <= 4:
            raise ValueError("worker_count must be between 0 and 4")
        self.smplx_device = str(
            smplx_device or os.environ.get("HUMASKILL_SMPLX_DEVICE", "cpu")
        ).lower()
        self.align_heading_to_stand = bool(align_heading_to_stand)
        if self.smplx_device not in {"auto", "cpu", "cuda"}:
            raise ValueError("smplx_device must be auto, cpu, or cuda")
        self._worker_pool = None
        self._worker_pool_lock = threading.Lock()
        self.helper_script = self._resolve("scripts/gmr/run_headless_retarget.py")
        self.ik_config_by_source_format = {
            "xsens_bvh": self._resolve(
                "third_party/GMR/general_motion_retargeting/ik_configs/bvh_xsens_to_g1_23dof.json"
            ),
            "mdm_results_npy": self._resolve(
                "configs/retargeting/humanml3d_to_g1_23dof.json"
            ),
            "amass_smplx": self._resolve(
                "third_party/GMR/general_motion_retargeting/ik_configs/smplx_to_g1.json"
            ),
        }
        self.joint_limits = load_joint_limits(
            str(self.robot_xml_path), list(EXPECTED_JOINT_ORDER)
        )
        self.model_joint_order = self._model_joint_order(self.robot_xml_path)

    def route_evidence(self, *, retarget_profile: str = "") -> Dict[str, Any]:
        cls = type(self)
        evidence = {
            "resolved_adapter": f"{cls.__module__}.{cls.__name__}",
            "resolved_adapter_class": cls.__name__,
            "resolved_adapter_module": cls.__module__,
            "resolved_adapter_file": str(Path(__file__).resolve()),
            "retarget_profile": retarget_profile,
            "retarget_backend": "gmr",
            "gmr_identifier": str(self.gmr_root),
        }
        revision = self._gmr_revision()
        if revision:
            evidence["gmr_revision"] = revision
        if self.align_heading_to_stand:
            evidence["align_heading_to_stand"] = True
        return evidence

    def retarget(
        self,
        *,
        source_motion: str | Path,
        source_format: str,
        target_robot: str = "g1_23dof",
        output_fps: float | None = None,
        skill_name: str | None = None,
        start_frame: int | None = None,
        end_frame: int | None = None,
    ) -> Dict[str, Any]:
        source_path = self._resolve(source_motion)
        skill_name = skill_name or source_path.stem
        route_evidence = self.route_evidence(
            retarget_profile="full_body_humanml3d_gmr_v1"
        )

        if source_format not in self.ik_config_by_source_format:
            return self._empty_result(
                status="failed",
                reason=f"unsupported_source_format:{source_format}",
                source_format=source_format,
                target_robot=target_robot,
                diagnostics={
                    "supported_source_formats": sorted(
                        self.ik_config_by_source_format.keys()
                    ),
                    "route_evidence": route_evidence,
                },
            )
        if target_robot != "g1_23dof":
            return self._empty_result(
                status="failed",
                reason=f"unsupported_target_robot:{target_robot}",
                source_format=source_format,
                target_robot=target_robot,
                diagnostics={
                    "supported_target_robot": "g1_23dof",
                    "route_evidence": route_evidence,
                },
            )
        if not self.gmr_root.exists():
            return self._empty_result(
                status="failed",
                reason="gmr_root_missing",
                source_format=source_format,
                target_robot=target_robot,
                diagnostics={
                    "gmr_root": str(self.gmr_root),
                    "route_evidence": route_evidence,
                },
            )
        if self.gmr_python is None or not self.gmr_python.exists():
            return self._empty_result(
                status="failed",
                reason="gmr_python_missing",
                source_format=source_format,
                target_robot=target_robot,
                diagnostics={
                    "gmr_python": str(self.gmr_python) if self.gmr_python else None,
                    "route_evidence": route_evidence,
                },
            )
        if source_format == "amass_smplx" and (
            self.smplx_body_model_path is None
            or not self.smplx_body_model_path.is_dir()
        ):
            return self._empty_result(
                status="failed",
                reason="smplx_body_model_path_missing",
                source_format=source_format,
                target_robot=target_robot,
                diagnostics={
                    "smplx_body_model_path": (
                        str(self.smplx_body_model_path)
                        if self.smplx_body_model_path
                        else None
                    ),
                    "route_evidence": route_evidence,
                },
            )

        ik_config_path = self.ik_config_by_source_format.get(source_format)
        if ik_config_path is None or not ik_config_path.exists():
            return self._empty_result(
                status="failed",
                reason=f"ik_config_missing_for_source_format:{source_format}",
                source_format=source_format,
                target_robot=target_robot,
                diagnostics={
                    "source_format": source_format,
                    "ik_config_path": str(ik_config_path) if ik_config_path else None,
                    "route_evidence": route_evidence,
                },
            )

        return self._retarget_with_helper(
            source_path=source_path,
            source_format=source_format,
            target_robot=target_robot,
            ik_config_path=ik_config_path,
            output_fps=output_fps,
            skill_name=skill_name,
            start_frame=start_frame,
            end_frame=end_frame,
        )

    def _retarget_with_helper(
        self,
        *,
        source_path: Path,
        source_format: str,
        target_robot: str,
        ik_config_path: Path,
        output_fps: float | None,
        skill_name: str,
        start_frame: int | None,
        end_frame: int | None,
    ) -> Dict[str, Any]:
        with tempfile.TemporaryDirectory(prefix="gmr_retarget_") as tmp:
            out_npz = Path(tmp) / "gmr_output.npz"
            out_json = Path(tmp) / "gmr_output.json"
            cmd = [
                str(self.gmr_python),
                str(self.helper_script),
                "--repo-root",
                str(self.repo_root),
                "--gmr-root",
                str(self.gmr_root),
                "--source-motion",
                str(source_path),
                "--source-format",
                source_format,
                "--target-robot",
                "unitree_g1_23dof",
                "--robot-xml-path",
                str(self.robot_xml_path),
                "--ik-config-path",
                str(ik_config_path),
                "--output-path",
                str(out_npz),
                "--summary-path",
                str(out_json),
            ]
            if start_frame is not None:
                cmd.extend(["--start-frame", str(int(start_frame))])
            if end_frame is not None:
                cmd.extend(["--end-frame", str(int(end_frame))])
            if source_format == "amass_smplx":
                cmd.extend(
                    [
                        "--smplx-body-model-path",
                        str(self.smplx_body_model_path),
                        "--smplx-device",
                        self.smplx_device,
                    ]
                )
            worker_response = None
            if source_format == "amass_smplx" and self.worker_count:
                worker_response = self._persistent_pool(ik_config_path).run(
                    {
                        "source_motion": str(source_path),
                        "source_format": source_format,
                        "output_path": str(out_npz),
                        "summary_path": str(out_json),
                        "start_frame": start_frame,
                        "end_frame": end_frame,
                    }
                )
                returncode = 0 if worker_response.get("status") == "ok" else 1
                stdout = ""
                stderr = json.dumps(worker_response)
            else:
                proc = subprocess.run(
                    cmd,
                    cwd=str(self.repo_root),
                    capture_output=True,
                    text=True,
                )
                returncode = proc.returncode
                stdout = proc.stdout or ""
                stderr = proc.stderr or ""
            if returncode != 0:
                return self._empty_result(
                    status="failed",
                    reason="gmr_subprocess_failed",
                    source_format=source_format,
                    target_robot=target_robot,
                    diagnostics={
                        "command": cmd,
                        "returncode": returncode,
                        "stdout_tail": stdout[-4000:],
                        "stderr_tail": stderr[-4000:],
                        "persistent_worker": worker_response,
                    },
                )

            with np.load(out_npz) as raw:
                source_fps = float(raw["source_fps"][0])
                qpos_wxyz = np.asarray(raw["qpos_wxyz"], dtype=np.float32)
                error1 = (
                    np.asarray(raw["error1"], dtype=np.float32)
                    if "error1" in raw
                    else None
                )
                error2 = (
                    np.asarray(raw["error2"], dtype=np.float32)
                    if "error2" in raw
                    else None
                )
            helper_meta = json.loads(out_json.read_text(encoding="utf-8"))
            target_fps = float(output_fps or source_fps)
            if qpos_wxyz.shape[0] < 2:
                return self._empty_result(
                    status="failed",
                    reason="retarget_too_short",
                    source_format=source_format,
                    target_robot=target_robot,
                    diagnostics={"qpos_shape": [int(v) for v in qpos_wxyz.shape]},
                )

            if abs(target_fps - source_fps) > 1e-6:
                # ponytail: linear quaternion interpolation; replace with slerp if this baseline
                # shows visible orientation artifacts under replay or tracker_audit.
                qpos_wxyz = _resample_frames(qpos_wxyz, source_fps, target_fps)
            qpos_wxyz[:, 3:7] = self._normalize_quat(qpos_wxyz[:, 3:7])

            qpos = qpos_wxyz.copy()
            qpos[:, 3:7] = qpos_wxyz[:, 3:7][:, [1, 2, 3, 0]]
            qpos, entry_blend = self._apply_entry_blend(
                qpos, source_format=source_format
            )
            conditioning = {"enabled": False, "reason": "not_amass_smplx"}
            if source_format == "amass_smplx":
                qpos, conditioning = self._condition_amass_trajectory(
                    qpos,
                    fps=target_fps,
                    semantic_text=skill_name,
                )
            qpos, physical_refinement = refine_gmr_reference(
                qpos,
                fps=target_fps,
                joint_limits=self.joint_limits,
                joint_order=list(EXPECTED_JOINT_ORDER),
                semantic_text=skill_name,
            )
            qvel = _qvel_from_qpos(qpos, target_fps, None)
            dof_pos = qpos[:, 7:]
            dof_vel = qvel[:, 6:]
            finite_check = self._finite_check(
                {
                    "root_pos": qpos[:, 0:3],
                    "root_quat": qpos[:, 3:7],
                    "dof_pos": dof_pos,
                    "dof_vel": dof_vel,
                    "qpos": qpos,
                    "qvel": qvel,
                }
            )

            diagnostics = {
                "joint_order_match": self.model_joint_order == EXPECTED_JOINT_ORDER,
                "expected_joint_order": list(EXPECTED_JOINT_ORDER),
                "model_joint_order": list(self.model_joint_order),
                "route_evidence": self.route_evidence(
                    retarget_profile="full_body_humanml3d_gmr_v1"
                ),
                "finite_check": finite_check,
                "replay_check": self._replay_check(qpos),
                "joint_limit_violations": self._joint_limit_violations(dof_pos),
                "abnormal_root_height": self._root_height_diagnostics(
                    qpos[:, 2],
                    expected_min=-0.05
                    if conditioning.get("semantic_low_pose")
                    else 0.2,
                ),
                "pose_jumps": self._pose_jump_diagnostics(qpos),
                "velocity_jumps": self._velocity_jump_diagnostics(qvel),
                "foot_sliding": self._foot_sliding_diagnostics(qpos, target_fps),
                "gmr_backend": {
                    "source_fps": source_fps,
                    "target_fps": target_fps,
                    "qpos_wxyz_shape": [int(v) for v in qpos_wxyz.shape],
                    "gmr_error1_max": float(np.max(error1)) if error1 is not None else None,
                    "gmr_error2_max": float(np.max(error2)) if error2 is not None else None,
                    "summary": helper_meta,
                },
                "entry_blend": entry_blend,
                "trajectory_conditioning": conditioning,
                "physical_refinement": physical_refinement,
            }
            for key in [
                "bridge_mode",
                "bridge_rotation_source",
                "human_frame_axes",
                "human_height_estimate_m",
                "bridge_joint_names",
                "input_motion_shape",
                "text_prompt",
            ]:
                if key in helper_meta:
                    diagnostics[key] = helper_meta[key]

            if not finite_check["passed"]:
                return self._empty_result(
                    status="failed",
                    reason="non_finite_motion_arrays",
                    source_format=source_format,
                    target_robot=target_robot,
                    diagnostics=diagnostics,
                )
            if diagnostics["joint_limit_violations"]:
                return self._empty_result(
                    status="failed",
                    reason="joint_limits_exceeded",
                    source_format=source_format,
                    target_robot=target_robot,
                    diagnostics=diagnostics,
                )
            root_height = diagnostics["abnormal_root_height"]
            if root_height["below_min"] or root_height["above_max"]:
                return self._empty_result(
                    status="failed",
                    reason="root_height_out_of_range",
                    source_format=source_format,
                    target_robot=target_robot,
                    diagnostics=diagnostics,
                )

            skill = self._to_skill(
                name=skill_name,
                source_path=source_path,
                source_format=source_format,
                qpos=qpos,
                qvel=qvel,
                target_fps=target_fps,
                diagnostics=diagnostics,
            )
            result = self._empty_result(
                status="ok",
                reason="retarget_ok",
                source_format=source_format,
                target_robot=target_robot,
                diagnostics=diagnostics,
            )
            result.update(
                {
                    "root_pos": qpos[:, 0:3],
                    "root_quat": qpos[:, 3:7],
                    "dof_pos": dof_pos,
                    "dof_vel": dof_vel,
                    "qpos": qpos,
                    "qvel": qvel,
                    "source_fps": source_fps,
                    "target_fps": target_fps,
                    "joint_order": "gmt_g1_23",
                    "joint_limits": dict(self.joint_limits),
                    "skill": skill,
                }
            )
            return result

    def _persistent_pool(self, ik_config_path: Path) -> _GMRWorkerPool:
        if self._worker_pool is not None:
            return self._worker_pool
        with self._worker_pool_lock:
            if self._worker_pool is None:
                command = [
                    str(self.gmr_python),
                    str(self.helper_script),
                    "--worker",
                    "--repo-root",
                    str(self.repo_root),
                    "--gmr-root",
                    str(self.gmr_root),
                    "--target-robot",
                    "unitree_g1_23dof",
                    "--robot-xml-path",
                    str(self.robot_xml_path),
                    "--ik-config-path",
                    str(ik_config_path),
                    "--smplx-body-model-path",
                    str(self.smplx_body_model_path),
                    "--smplx-device",
                    self.smplx_device,
                ]
                self._worker_pool = _GMRWorkerPool(command, self.worker_count)
        return self._worker_pool

    def _to_skill(
        self,
        *,
        name: str,
        source_path: Path,
        source_format: str,
        qpos: np.ndarray,
        qvel: np.ndarray,
        target_fps: float,
        diagnostics: Dict[str, Any],
    ) -> Skill:
        motion = Skill(
            name=name,
            fps=float(target_fps),
            dof=23,
            qpos=np.asarray(qpos, dtype=np.float32),
            qvel=np.asarray(qvel, dtype=np.float32),
            source=SkillSource(
                type="teleop_demo",
                original_asset=str(source_path),
                adapter="GMRRetargetAdapter",
                metadata={
                    "source_format": source_format,
                    "target_robot": "g1_23dof",
                    "gmr_root": str(self.gmr_root),
                    "gmr_python": str(self.gmr_python),
                    "smplx_body_model_path": (
                        str(self.smplx_body_model_path)
                        if source_format == "amass_smplx"
                        else None
                    ),
                    **self.route_evidence(
                        retarget_profile="full_body_humanml3d_gmr_v1"
                    ),
                },
            ),
            role=SkillRole(skill_type="full_body", recovery_tag="normal"),
            boundaries=SkillBoundaries(
                default_start_frame=0,
                default_end_frame=int(qpos.shape[0]),
            ),
            local_body_pos=None,
            features={},
            semantic_metadata={
                "description": (
                    "AMASS SMPL-X motion retargeted by upstream GMR to HumaSkill G1 23 DoF."
                    if source_format == "amass_smplx"
                    else "Headless GMR retarget output on HumaSkill G1 23 DoF XML."
                ),
                "limitations": (
                    "AMASS hand and face pose are not consumed by the 23-DoF G1 target."
                    if source_format == "amass_smplx"
                    else "current MDM support is a pose-only HumanML3D bridge with a fixed "
                    "stand-ready warm-start; broader full-body prompt coverage still needs a "
                    "richer representation and tracking validation."
                ),
                "diagnostics": diagnostics,
            },
            tracking=SkillTrackingMeta(
                primary_tracker="gmt_g1",
                recommended_tracker="gmt_g1",
                tracker_spec="configs/trackers/gmt_g1.yaml",
                playability={"status": "not_run"},
            ),
            recovery=SkillRecoveryMeta(enabled=False),
            tracker_audit={"gmt_g1": {"status": "not_run"}},
        )
        return populate_skill_features(motion)

    def _joint_limit_violations(self, dof_pos: np.ndarray) -> Dict[str, Dict[str, float]]:
        offenders: Dict[str, Dict[str, float]] = {}
        for joint_name, idx in G1_DOF_INDICES.items():
            lo, hi = self.joint_limits[joint_name]
            values = dof_pos[:, idx]
            vmin = float(np.min(values))
            vmax = float(np.max(values))
            if vmin < lo - 1e-5 or vmax > hi + 1e-5:
                frames = np.flatnonzero((values < lo - 1e-5) | (values > hi + 1e-5))
                offenders[joint_name] = {
                    "min": vmin,
                    "max": vmax,
                    "lo": float(lo),
                    "hi": float(hi),
                    "frame_count": int(frames.size),
                    "frames": [int(frame) for frame in frames[:50]],
                    "max_excess_rad": float(
                        max(lo - vmin, vmax - hi, 0.0)
                    ),
                }
        return offenders

    def _condition_amass_trajectory(
        self,
        qpos: np.ndarray,
        *,
        fps: float,
        semantic_text: str,
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        """Canonicalize and safely condition only the AMASS route."""
        out = np.asarray(qpos, dtype=np.float32).copy()
        start_xy = out[0, :2].copy()
        rotations = Rotation.from_quat(out[:, 3:7])
        initial_yaw = float(rotations[0].as_euler("xyz")[2])
        heading = Rotation.from_euler("z", -initial_yaw)
        centered = out[:, :3].copy()
        centered[:, :2] -= start_xy
        out[:, :3] = heading.apply(centered).astype(np.float32)
        out[:, 3:7] = (heading * rotations).as_quat().astype(np.float32)

        corrected_frames: set[int] = set()
        corrected_joints: Dict[str, Dict[str, Any]] = {}
        margin = 0.01
        for name, index in G1_DOF_INDICES.items():
            lo, hi = self.joint_limits[name]
            safe_lo, safe_hi = lo + margin, hi - margin
            before = out[:, 7 + index].copy()
            after = np.clip(before, safe_lo, safe_hi)
            changed = np.flatnonzero(np.abs(after - before) > 1e-7)
            if changed.size:
                corrected_frames.update(int(frame) for frame in changed)
                corrected_joints[name] = {
                    "frames": [int(frame) for frame in changed[:50]],
                    "frame_count": int(changed.size),
                    "max_adjustment_rad": float(np.max(np.abs(after - before))),
                    "safe_range": [float(safe_lo), float(safe_hi)],
                }
                out[:, 7 + index] = after

        if out.shape[0] >= 5:
            padded = np.pad(out[:, 7:], ((2, 2), (0, 0)), mode="edge")
            total = np.cumsum(padded, axis=0, dtype=np.float64)
            total = np.vstack([np.zeros((1, out.shape[1] - 7)), total])
            out[:, 7:] = ((total[5:] - total[:-5]) / 5.0).astype(np.float32)

        ground = self._contact_ground_normalize(out, fps)
        low_pose = any(
            token in semantic_text.lower()
            for token in ("crouch", "crawl", "lie", "fall", "get_up", "getup")
        )
        return out, {
            "enabled": True,
            "coordinate_normalization": {
                "initial_xy_m": [float(value) for value in start_xy],
                "initial_yaw_rad": initial_yaw,
                "canonical_initial_xy_m": [float(value) for value in out[0, :2]],
                "canonical_initial_yaw_rad": float(
                    Rotation.from_quat(out[0, 3:7]).as_euler("xyz")[2]
                ),
            },
            "joint_constraint": {
                "margin_rad": margin,
                "corrected_frames": sorted(corrected_frames),
                "corrected_joints": corrected_joints,
            },
            "temporal_smoothing": {
                "window_frames": 5 if out.shape[0] >= 5 else 1,
                "method": "centered_moving_average",
            },
            "ground_normalization": ground,
            "semantic_low_pose": low_pose,
        }

    def _contact_ground_normalize(
        self,
        qpos: np.ndarray,
        fps: float,
    ) -> Dict[str, Any]:
        model = mujoco.MjModel.from_xml_path(str(self.robot_xml_path))
        data = mujoco.MjData(model)
        body_ids = [
            mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link"
            )
            for side in ("left", "right")
        ]
        positions = np.empty((qpos.shape[0], 2, 3), dtype=np.float32)
        for frame_index, frame in enumerate(qpos):
            data.qpos[:] = self._mujoco_qpos(frame)
            mujoco.mj_forward(model, data)
            positions[frame_index] = data.xpos[body_ids]
        speed = np.zeros((qpos.shape[0], 2), dtype=np.float32)
        if qpos.shape[0] > 1:
            speed[1:] = (
                np.linalg.norm(np.diff(positions[:, :, :2], axis=0), axis=2)
                * float(fps)
            )
        low = positions[:, :, 2] <= np.percentile(positions[:, :, 2], 25.0)
        contact = low & (speed <= 0.20)
        if not np.any(contact):
            return {
                "applied": False,
                "reason": "no_contact_candidates",
                "contact_frames": 0,
            }
        measured = float(np.median(positions[:, :, 2][contact]))
        target_ankle_height = 0.06
        requested_shift = target_ankle_height - measured
        shift = float(np.clip(requested_shift, -0.15, 0.15))
        qpos[:, 2] += shift
        return {
            "applied": True,
            "contact_frames": int(np.count_nonzero(contact)),
            "measured_ankle_height_m": measured,
            "target_ankle_height_m": target_ankle_height,
            "requested_root_shift_m": requested_shift,
            "applied_root_shift_m": shift,
            "shift_clamped": bool(abs(shift - requested_shift) > 1e-8),
        }

    def _root_height_diagnostics(
        self, root_height: np.ndarray, expected_min: float = 0.2
    ) -> Dict[str, Any]:
        min_h = float(np.min(root_height))
        max_h = float(np.max(root_height))
        return {
            "min": min_h,
            "max": max_h,
            "expected_min": float(expected_min),
            "expected_max": 1.6,
            "below_min": bool(min_h < expected_min),
            "above_max": bool(max_h > 1.6),
        }

    def _pose_jump_diagnostics(self, qpos: np.ndarray) -> Dict[str, float]:
        if qpos.shape[0] < 2:
            return {
                "root_position_jump_max_m": 0.0,
                "root_quat_step_max": 0.0,
                "dof_position_jump_max_rad": 0.0,
            }
        root_pos_jump = np.linalg.norm(np.diff(qpos[:, 0:3], axis=0), axis=1)
        root_quat_step = np.linalg.norm(np.diff(qpos[:, 3:7], axis=0), axis=1)
        dof_jump = np.max(np.abs(np.diff(qpos[:, 7:], axis=0)))
        return {
            "root_position_jump_max_m": float(np.max(root_pos_jump)),
            "root_quat_step_max": float(np.max(root_quat_step)),
            "dof_position_jump_max_rad": float(dof_jump),
        }

    def _velocity_jump_diagnostics(self, qvel: np.ndarray) -> Dict[str, float]:
        if qvel.shape[0] < 2:
            return {
                "root_velocity_jump_max": 0.0,
                "angular_velocity_jump_max": 0.0,
                "dof_velocity_jump_max": 0.0,
            }
        diff = np.diff(qvel, axis=0)
        return {
            "root_velocity_jump_max": float(np.max(np.linalg.norm(diff[:, 0:3], axis=1))),
            "angular_velocity_jump_max": float(np.max(np.linalg.norm(diff[:, 3:6], axis=1))),
            "dof_velocity_jump_max": float(np.max(np.abs(diff[:, 6:]))),
        }

    def _foot_sliding_diagnostics(self, qpos: np.ndarray, fps: float) -> Dict[str, Any]:
        model = mujoco.MjModel.from_xml_path(str(self.robot_xml_path))
        data = mujoco.MjData(model)
        left_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
        right_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
        feet = {
            "left": np.zeros((qpos.shape[0], 3), dtype=np.float32),
            "right": np.zeros((qpos.shape[0], 3), dtype=np.float32),
        }
        for i, frame in enumerate(qpos):
            data.qpos[:] = self._mujoco_qpos(frame)
            mujoco.mj_forward(model, data)
            feet["left"][i] = data.xpos[left_id].copy()
            feet["right"][i] = data.xpos[right_id].copy()

        out: Dict[str, Any] = {"per_foot": {}}
        planar_speed_scale = max(float(fps), 1.0)
        for foot, pos in feet.items():
            planar_step = np.linalg.norm(np.diff(pos[:, :2], axis=0), axis=1) if pos.shape[0] > 1 else np.zeros(0, dtype=np.float32)
            planar_speed = planar_step * planar_speed_scale
            z = pos[:, 2]
            is_contact = np.zeros(pos.shape[0], dtype=bool)
            if pos.shape[0] > 1:
                is_contact[1:] = (z[1:] <= float(np.min(z)) + 0.04) & (planar_speed <= 0.12)
            sliding = 0.0
            if planar_step.size:
                mask = is_contact[1:] & is_contact[:-1]
                sliding = float(np.sum(planar_step[mask]))
            out["per_foot"][foot] = {
                "min_height": float(np.min(z)),
                "contact_frames": int(np.sum(is_contact)),
                "sliding_m": sliding,
            }
        out["total_sliding_m"] = float(
            sum(item["sliding_m"] for item in out["per_foot"].values())
        )
        return out

    def _replay_check(self, qpos: np.ndarray) -> Dict[str, Any]:
        model = mujoco.MjModel.from_xml_path(str(self.robot_xml_path))
        data = mujoco.MjData(model)
        try:
            for i, frame in enumerate(qpos):
                data.qpos[:] = self._mujoco_qpos(frame)
                mujoco.mj_forward(model, data)
                if not np.all(np.isfinite(data.qpos)) or not np.all(np.isfinite(data.xpos)):
                    return {
                        "passed": False,
                        "frame_index": int(i),
                        "reason": "non_finite_state_after_mj_forward",
                    }
        except Exception as exc:  # noqa: BLE001
            return {
                "passed": False,
                "frame_index": int(i),
                "reason": f"{type(exc).__name__}: {exc}",
            }
        return {
            "passed": True,
            "frames_checked": int(qpos.shape[0]),
            "model_path": str(self.robot_xml_path),
        }

    @staticmethod
    def _finite_check(arrays: Dict[str, np.ndarray]) -> Dict[str, Any]:
        offenders: Dict[str, Dict[str, int]] = {}
        for name, values in arrays.items():
            arr = np.asarray(values)
            bad = ~np.isfinite(arr)
            if np.any(bad):
                first = np.argwhere(bad)[0]
                offenders[name] = {
                    "bad_count": int(np.sum(bad)),
                    "first_bad_flat_index": int(np.ravel_multi_index(first, arr.shape)),
                }
        return {
            "passed": not offenders,
            "checked_arrays": sorted(arrays.keys()),
            "offenders": offenders,
        }

    @staticmethod
    def _normalize_quat(quat: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(quat, axis=1, keepdims=True)
        norm = np.clip(norm, 1e-9, None)
        return (quat / norm).astype(np.float32)

    @staticmethod
    def _mujoco_qpos(frame_xyzw: np.ndarray) -> np.ndarray:
        frame = np.asarray(frame_xyzw, dtype=np.float32).copy()
        frame[3:7] = frame_xyzw[[6, 3, 4, 5]]
        return frame

    def _apply_entry_blend(
        self,
        qpos: np.ndarray,
        *,
        source_format: str,
    ) -> tuple[np.ndarray, Dict[str, Any]]:
        if source_format != "mdm_results_npy":
            return qpos, {"enabled": False, "reason": "not_mdm_results"}
        try:
            from task_plan.skill_registry import SkillRegistry

            registry = SkillRegistry.from_yaml(self.repo_root / "configs" / "skills.yaml")
            stand_asset_id = registry.get(MDM_ENTRY_BLEND_SKILL).asset_id
            if not stand_asset_id:
                raise ValueError(f"{MDM_ENTRY_BLEND_SKILL} has no formal asset")
            stand = load_skill(
                str(self.repo_root / "assets/actions/skills"), stand_asset_id
            )
        except Exception as exc:  # noqa: BLE001
            return qpos, {
                "enabled": False,
                "reason": f"base_pose_unavailable:{type(exc).__name__}",
                "base_pose_skill": MDM_ENTRY_BLEND_SKILL,
            }

        stand_idx = int(
            stand.boundaries.entry_window_start or stand.boundaries.default_start_frame
        )
        stand_idx = max(0, min(stand_idx, stand.num_frames - 1))
        stand_qpos = stand.qpos[stand_idx].astype(np.float32)
        out = np.asarray(qpos, dtype=np.float32).copy()
        alignment = {}
        if self.align_heading_to_stand:
            stand_yaw = float(Rotation.from_quat(stand_qpos[3:7]).as_euler("xyz")[2])
            raw_yaw = float(Rotation.from_quat(out[0, 3:7]).as_euler("xyz")[2])
            delta = float(np.arctan2(np.sin(stand_yaw - raw_yaw), np.cos(stand_yaw - raw_yaw)))
            rotation = Rotation.from_euler("z", delta)
            aligned_quat = (rotation * Rotation.from_quat(out[:, 3:7])).as_quat().astype(np.float32)
            flipped = np.sum(aligned_quat * stand_qpos[3:7], axis=1) < 0
            aligned_quat[flipped] *= -1
            out[:, 3:7] = aligned_quat
            relative_xy = out[:, :2] - out[0, :2].copy()
            c, s = np.cos(delta), np.sin(delta)
            out[:, 0] = c * relative_xy[:, 0] - s * relative_xy[:, 1] + stand_qpos[0]
            out[:, 1] = s * relative_xy[:, 0] + c * relative_xy[:, 1] + stand_qpos[1]
            alignment = {
                "heading_alignment": "fixed_global_yaw_and_xy_to_stand_before_entry_blend",
                "source_yaw_rad": raw_yaw,
                "stand_yaw_rad": stand_yaw,
                "applied_yaw_rad": delta,
                "hemisphere_flipped_frames": int(np.sum(flipped)),
            }
        blend_frames = min(MDM_ENTRY_BLEND_FRAMES, int(out.shape[0]))
        if blend_frames <= 1:
            return out, {
                "enabled": False,
                "reason": "too_short_for_blend",
                "base_pose_skill": MDM_ENTRY_BLEND_SKILL,
                "requested_frames": MDM_ENTRY_BLEND_FRAMES,
            }

        start_dof_delta = float(np.max(np.abs(out[0, 7:] - stand_qpos[7:])))
        for i in range(blend_frames):
            alpha = float(i) / float(blend_frames - 1)
            out[i, 0:3] = (1.0 - alpha) * stand_qpos[0:3] + alpha * out[i, 0:3]
            quat = (1.0 - alpha) * stand_qpos[3:7] + alpha * out[i, 3:7]
            quat /= max(float(np.linalg.norm(quat)), 1e-9)
            out[i, 3:7] = quat.astype(np.float32)
            out[i, 7:] = (1.0 - alpha) * stand_qpos[7:] + alpha * out[i, 7:]
        # ponytail: fixed 1 s warm-start from stand-ready for current MDM full-body
        # clips; make it configurable only if prompt families need different entry timing.
        return out, {
            "enabled": True,
            "reason": "mdm_stand_ready_warm_start",
            "base_pose_skill": MDM_ENTRY_BLEND_SKILL,
            "blend_frames": blend_frames,
            "start_dof_delta_max_rad_before_blend": start_dof_delta,
            "start_dof_delta_max_rad_after_blend": float(
                np.max(np.abs(out[0, 7:] - stand_qpos[7:]))
            ),
            **alignment,
        }

    def _default_gmr_python(self) -> Path | None:
        candidates = [
            self.gmr_root / ".venv" / "bin" / "python",
            self.gmr_root / ".conda311" / "python.exe",
            self.gmr_root / ".venv" / "Scripts" / "python.exe",
        ]
        for candidate in candidates:
            if candidate.exists():
                return candidate
        return None

    def _resolve(self, path: str | Path | None) -> Path:
        if path is None:
            return None
        p = Path(path)
        if not p.is_absolute():
            p = self.repo_root / p
        return p.resolve()

    def _resolve_executable(self, path: str | Path) -> Path:
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = self.repo_root / p
        # POSIX venv launchers are commonly symlinks. Preserve that path so the
        # interpreter discovers pyvenv.cfg and the venv's site-packages.
        return p.absolute()

    def _gmr_revision(self) -> str | None:
        if not (self.gmr_root / ".git").exists():
            return None
        try:
            completed = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=str(self.gmr_root),
                capture_output=True,
                text=True,
                timeout=5.0,
            )
        except Exception:  # noqa: BLE001
            return None
        if completed.returncode != 0:
            return None
        value = (completed.stdout or "").strip()
        return value or None

    @staticmethod
    def _model_joint_order(robot_xml_path: Path) -> list[str]:
        model = mujoco.MjModel.from_xml_path(str(robot_xml_path))
        names = []
        for actuator_id in range(model.nu):
            joint_id = int(model.actuator_trnid[actuator_id][0])
            names.append(
                mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id)
            )
        return names

    def _empty_result(
        self,
        *,
        status: str,
        reason: str,
        source_format: str,
        target_robot: str,
        diagnostics: Dict[str, Any],
    ) -> Dict[str, Any]:
        return {
            "status": status,
            "reason": reason,
            "diagnostics": diagnostics,
            "root_pos": None,
            "root_quat": None,
            "dof_pos": None,
            "dof_vel": None,
            "qpos": None,
            "qvel": None,
            "source_fps": None,
            "target_fps": None,
            "joint_order": "gmt_g1_23",
            "joint_limits": dict(self.joint_limits),
            "source_format": source_format,
            "target_robot": target_robot,
            "skill": None,
        }
