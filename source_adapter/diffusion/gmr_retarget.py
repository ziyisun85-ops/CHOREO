"""Minimal HumaSkill wrapper around upstream GMR for the 23 DoF G1 XML."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import tempfile
from typing import Any, Dict

import mujoco
import numpy as np

from source_adapter.feature_extraction import populate_skill_features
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


class GMRRetargetAdapter:
    def __init__(
        self,
        *,
        repo_root: str | Path = ".",
        gmr_root: str | Path = "third_party/GMR",
        gmr_python: str | Path | None = None,
        robot_xml_path: str | Path = "assets/robots/g1/g1.xml",
    ) -> None:
        self.repo_root = Path(repo_root).resolve()
        self.gmr_root = self._resolve(gmr_root)
        self.gmr_python = (
            self._resolve(gmr_python)
            if gmr_python is not None
            else self._default_gmr_python()
        )
        self.robot_xml_path = self._resolve(robot_xml_path)
        self.helper_script = self._resolve("scripts/gmr/run_headless_retarget.py")
        self.ik_config_by_source_format = {
            "xsens_bvh": self._resolve(
                "third_party/GMR/general_motion_retargeting/ik_configs/bvh_xsens_to_g1_23dof.json"
            ),
            "mdm_results_npy": self._resolve(
                "third_party/GMR/general_motion_retargeting/ik_configs/humanml3d_to_g1_23dof.json"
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
            proc = subprocess.run(
                cmd,
                cwd=str(self.repo_root),
                capture_output=True,
                text=True,
            )
            if proc.returncode != 0:
                return self._empty_result(
                    status="failed",
                    reason="gmr_subprocess_failed",
                    source_format=source_format,
                    target_robot=target_robot,
                    diagnostics={
                        "command": cmd,
                        "returncode": proc.returncode,
                        "stdout_tail": (proc.stdout or "")[-4000:],
                        "stderr_tail": (proc.stderr or "")[-4000:],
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
                "abnormal_root_height": self._root_height_diagnostics(qpos[:, 2]),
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
                "description": "Headless GMR retarget output on HumaSkill G1 23 DoF XML.",
                "limitations": (
                    "current MDM support is a pose-only HumanML3D bridge with a fixed "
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
                offenders[joint_name] = {
                    "min": vmin,
                    "max": vmax,
                    "lo": float(lo),
                    "hi": float(hi),
                }
        return offenders

    def _root_height_diagnostics(self, root_height: np.ndarray) -> Dict[str, Any]:
        min_h = float(np.min(root_height))
        max_h = float(np.max(root_height))
        return {
            "min": min_h,
            "max": max_h,
            "expected_min": 0.2,
            "expected_max": 1.6,
            "below_min": bool(min_h < 0.2),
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
            data.qpos[:] = frame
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
                data.qpos[:] = frame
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
        }

    def _default_gmr_python(self) -> Path | None:
        candidates = [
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
