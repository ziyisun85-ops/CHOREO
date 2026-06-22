"""DiffusionMotionAdapter: general diffusion-generated motion -> CHOREO.

CONSERVATIVE AND OFFLINE-ONLY. The adapter does not assume every diffusion model
outputs human motion. It inspects raw diffusion outputs, parses them into a
canonical human or robot representation, and only exports a SkillMotion when a
known conversion path exists:

  diffusion raw output
  -> format/type detection
  -> parser
  -> canonical motion representation
  -> retargeting or robot qpos normalization
  -> SkillMotion export for diffusion_wave_right_hand

Human outputs still require explicit human-to-G1 retargeting. The only supported
human retarget profile remains `upper_body_wave_v1`. Robot qpos diffusion
outputs can bypass human retargeting when they provide complete G1 qpos metadata.
Unsupported or ambiguous outputs are blocked with a status record. The adapter
NEVER fabricates qpos.npy.

This adapter does not import torch or the diffusion repo: generation runs in a
separate environment (see external/motion_sources/diffusion_models/<model>/README.md)
and this module only orchestrates and ingests the raw output.
"""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import json
import subprocess

import numpy as np
import yaml

from middle_architecture.skill_motion import save_skillmotion
from middle_architecture.source_adapters.diffusion_formats import (
    CanonicalHumanMotion,
    CanonicalRobotMotion,
    DiffusionConversionStatus,
    DiffusionMotionFormatDetector,
    DiffusionMotionType,
    DiffusionRetargetingNotImplemented,
)
from middle_architecture.source_adapters.diffusion_parsers import parse_diffusion_motion
from middle_architecture.source_adapters.diffusion_retarget_registry import (
    RetargeterRegistry,
)
from middle_architecture.source_adapters.humanml3d_retarget import SUPPORTED_PROFILE
from middle_architecture.source_adapters.robot_motion_normalizer import (
    RobotMotionNormalizer,
    RobotMotionNormalizerConfig,
)

SUPPORTED_SKELETONS = {"humanml3d_22", "smpl_24"}
KNOWN_MODELS = {"mdm", "mld"}


def _require(mapping: Dict[str, Any], key: str, config_path: str) -> Any:
    if not isinstance(mapping, dict) or key not in mapping or mapping[key] is None:
        raise ValueError(
            f"Diffusion source config {config_path} is missing required key: {key}"
        )
    return mapping[key]


@dataclass
class DiffusionSourceConfig:
    """Validated view of a configs/sources/diffusion_*.yaml file."""

    config_path: str
    source_name: str
    model_name: str
    repository: str
    repo_dir: str          # local clone of the diffusion repo (may not exist yet)
    checkpoint_path: str    # local checkpoint path (may not exist yet; often gated)
    generate_entrypoint: List[str]  # argv template run inside the model's own env
    prompt: str
    raw_output_dir: str
    raw_output_format: str  # e.g. "mdm_results_npy"
    output_representation: str  # human_joints | robot_qpos | unknown
    skeleton: str           # humanml3d_22 | smpl_24 | "" for robot qpos
    fps: float
    skill_name: str
    target_robot: str
    joint_order: str
    retarget_profile: str
    base_pose_skill: str
    active_side: str
    controlled_joints: List[str]
    output_fps: float
    base_library_root: str
    skill_type: str
    recovery_tag: str
    skillmotion_export_path: str
    license: str
    raw: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_yaml(config_path: str) -> "DiffusionSourceConfig":
        path = Path(config_path)
        if not path.exists():
            raise ValueError(f"Diffusion source config not found: {config_path}")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Diffusion source config {config_path} must be a mapping")

        source_type = data.get("source_type")
        if source_type != "diffusion_generated":
            raise ValueError(
                f"Diffusion source config {config_path} key source_type must be "
                f"'diffusion_generated', got: {source_type}"
            )
        model = _require(data, "model", config_path)
        generation = _require(data, "generation", config_path)
        output = _require(data, "output", config_path)
        role = _require(data, "role", config_path)
        retargeting = data.get("retargeting", "not_implemented")

        model_name = str(_require(model, "name", config_path)).lower()
        output_representation = str(
            output.get("representation")
            or output.get("motion_type")
            or output.get("detected_type")
            or ""
        )
        raw_output_format = str(output.get("raw_output_format", "mdm_results_npy"))
        skeleton = str(output.get("skeleton", ""))
        if not output_representation:
            if skeleton in SUPPORTED_SKELETONS or raw_output_format == "mdm_results_npy":
                output_representation = "human_joints"
            elif raw_output_format in {"robot_qpos_npz", "robot_qpos_npy"}:
                output_representation = "robot_qpos"
            else:
                output_representation = "unknown"
        if output_representation in {"human_joints", "smpl_or_body_params"}:
            if not skeleton:
                raise ValueError(
                    f"Diffusion source config {config_path} key output.skeleton is "
                    "required for human diffusion outputs"
                )
            if skeleton not in SUPPORTED_SKELETONS:
                raise ValueError(
                    f"Diffusion source config {config_path} key output.skeleton must be one "
                    f"of {sorted(SUPPORTED_SKELETONS)}, got: {skeleton}"
                )
        elif skeleton and skeleton not in SUPPORTED_SKELETONS and output_representation != "robot_qpos":
            raise ValueError(
                f"Diffusion source config {config_path} key output.skeleton must be one "
                f"of {sorted(SUPPORTED_SKELETONS)}, got: {skeleton}"
            )
        entrypoint = generation.get("entrypoint")
        if not isinstance(entrypoint, list) or not entrypoint:
            raise ValueError(
                f"Diffusion source config {config_path} key generation.entrypoint must "
                f"be a non-empty list (argv template)"
            )
        if isinstance(retargeting, dict):
            retarget_profile = str(
                retargeting.get("retarget_profile")
                or retargeting.get("profile")
                or "not_implemented"
            )
            base_pose_skill = str(retargeting.get("base_pose_skill", "stable_stand_bridge"))
            active_side = str(retargeting.get("active_side", "right"))
            controlled_joints = [
                str(v) for v in (retargeting.get("controlled_joints") or [])
            ]
            output_fps = float(retargeting.get("output_fps", output.get("fps", 20.0)))
            base_library_root = str(retargeting.get("base_library_root", "skillmotion_library"))
        else:
            retarget_profile = str(retargeting)
            base_pose_skill = "stable_stand_bridge"
            active_side = "right"
            controlled_joints = []
            output_fps = float(output.get("fps", 20.0))
            base_library_root = "skillmotion_library"

        return DiffusionSourceConfig(
            config_path=str(config_path),
            source_name=str(_require(data, "source_name", config_path)),
            model_name=model_name,
            repository=str(_require(model, "repository", config_path)),
            repo_dir=str(model.get("repo_dir", "")),
            checkpoint_path=str(model.get("checkpoint_path", "")),
            generate_entrypoint=[str(tok) for tok in entrypoint],
            prompt=str(_require(generation, "prompt", config_path)),
            raw_output_dir=str(_require(output, "raw_output_dir", config_path)),
            raw_output_format=raw_output_format,
            output_representation=output_representation,
            skeleton=skeleton,
            fps=float(output.get("fps", 20.0)),
            skill_name=str(_require(output, "skill_name", config_path)),
            target_robot=str(
                output.get("robot") or data.get("target_robot") or "g1"
            ).replace("unitree_", ""),
            joint_order=str(output.get("joint_order", "gmt_g1_23")),
            retarget_profile=retarget_profile,
            base_pose_skill=base_pose_skill,
            active_side=active_side,
            controlled_joints=controlled_joints,
            output_fps=output_fps,
            base_library_root=base_library_root,
            skill_type=str(role.get("skill_type", "full_body")),
            recovery_tag=str(role.get("recovery_tag", "normal")),
            skillmotion_export_path=str(
                output.get("skillmotion_export_path",
                           f"skillmotion_library/diffusion_{output.get('skill_name', 'motion')}")
            ),
            license=str(data.get("license", "unknown")),
            raw=data,
        )


@dataclass
class RawDiffusionMotion:
    """Raw generated human motion (NOT G1 qpos)."""

    joints: np.ndarray   # (frames, njoints, 3) world joint positions
    skeleton: str        # humanml3d_22 | smpl_24
    fps: float
    text: Optional[str] = None
    source_path: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class DiffusionMotionAdapter:
    """Offline orchestration + raw ingestion for a diffusion motion source.

    Implements the SourceAdapter contract shape. `convert()` is intentionally
    narrow: only explicitly supported MVP profiles convert; full-body diffusion
    retargeting remains unsupported.
    """

    conversion_supported = True
    supported_retarget_profiles = {SUPPORTED_PROFILE}

    def __init__(self, config: DiffusionSourceConfig) -> None:
        self.config = config
        self.detector = DiffusionMotionFormatDetector()
        self.retargeters = RetargeterRegistry()

    # -- model presence --------------------------------------------------
    def _resolve(self, rel: str) -> Optional[Path]:
        if not rel:
            return None
        path = Path(rel)
        if not path.is_absolute():
            path = Path.cwd() / path
        return path

    def model_available(self) -> Dict[str, Any]:
        repo = self._resolve(self.config.repo_dir)
        ckpt = self._resolve(self.config.checkpoint_path)
        repo_ok = repo is not None and repo.exists()
        ckpt_ok = ckpt is not None and ckpt.exists()
        return {
            "available": bool(repo_ok and ckpt_ok),
            "repo_dir": str(repo) if repo else None,
            "repo_present": repo_ok,
            "checkpoint_path": str(ckpt) if ckpt else None,
            "checkpoint_present": ckpt_ok,
        }

    # -- generation ------------------------------------------------------
    def generate(self, execute: bool = False) -> Dict[str, Any]:
        """Invoke the model's own generation entrypoint (offline).

        Returns a status dict. Never fabricates motion: if the model is not
        present, returns status 'blocked' with a clear reason instead of
        producing output.
        """
        availability = self.model_available()
        out_dir = self._resolve(self.config.raw_output_dir)
        argv = list(self.config.generate_entrypoint)
        status = {
            "model": self.config.model_name,
            "prompt": self.config.prompt,
            "entrypoint": argv,
            "raw_output_dir": str(out_dir) if out_dir else None,
            "model_availability": availability,
        }
        if not execute:
            status["status"] = "dry_run"
            status["reason"] = "dry run; pass execute=True to invoke the generator"
            return status
        if not availability["available"]:
            status["status"] = "blocked"
            status["reason"] = (
                "diffusion model not present locally (clone the repo and obtain the "
                "checkpoint + SMPL/HumanML3D deps in an isolated env first; see the "
                "model README). No motion was generated and nothing was fabricated."
            )
            return status
        # Model present: run its generator in its own environment. We do not
        # capture stdout/stderr semantics here beyond return code.
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
        completed = subprocess.run(argv, cwd=availability["repo_dir"])
        status["status"] = "ran" if completed.returncode == 0 else "failed"
        status["returncode"] = completed.returncode
        return status

    # -- raw ingestion ---------------------------------------------------
    def _detection_metadata(self) -> Dict[str, Any]:
        return {
            "robot": self.config.target_robot,
            "joint_order": self.config.joint_order,
            "output_representation": self.config.output_representation,
        }

    def load_canonical_motion(self, path: str):
        """Detect and parse raw diffusion output into a canonical motion object."""
        detection = self.detector.detect(path, metadata=self._detection_metadata())
        if detection.detected_type == DiffusionMotionType.UNKNOWN:
            raise ValueError(
                f"{path}: unknown diffusion motion format; missing={detection.missing_fields}"
            )
        if detection.required_conversion_path.startswith("blocked_"):
            raise ValueError(
                f"{path}: diffusion motion blocked before parsing: "
                f"{detection.required_conversion_path}; missing={detection.missing_fields}"
            )
        return parse_diffusion_motion(path, detection=detection, config=self.config)

    def load_raw_motion(self, path: str) -> RawDiffusionMotion:
        """Backward-compatible loader for human-joint raw diffusion motion."""
        canonical = self.load_canonical_motion(path)
        if not isinstance(canonical, CanonicalHumanMotion):
            raise ValueError(
                f"{path}: load_raw_motion only supports human joint outputs; "
                f"detected {canonical.motion_type}"
            )
        return RawDiffusionMotion(
            joints=np.asarray(canonical.joint_positions, dtype=np.float32),
            skeleton=canonical.skeleton_type,
            fps=float(canonical.fps),
            text=canonical.prompt or self.config.prompt,
            source_path=canonical.source_path,
            metadata={
                **dict(canonical.metadata or {}),
                "raw_output_format": self.config.raw_output_format,
                "synthetic_fixture": bool(
                    dict(canonical.metadata or {}).get("synthetic_fixture", False)
                ),
            },
        )

    def export_raw(self, raw: RawDiffusionMotion, out_dir: Optional[str] = None) -> Dict[str, Any]:
        """Persist raw generated motion + a status record without SkillMotion export."""
        target = self._resolve(out_dir or self.config.raw_output_dir)
        target.mkdir(parents=True, exist_ok=True)
        joints_path = target / f"{self.config.skill_name}_raw_joints.npy"
        np.save(joints_path, raw.joints)
        status = {
            "source_name": self.config.source_name,
            "model": self.config.model_name,
            "skeleton": raw.skeleton,
            "fps": raw.fps,
            "text": raw.text,
            "frames": int(raw.joints.shape[0]),
            "njoints": int(raw.joints.shape[1]),
            "raw_joints_path": str(joints_path),
            "skillmotion_export": "blocked",
            "blocked_reason": (
                "export_raw is intentionally raw-only and never writes SkillMotion. "
                "Use export_skillmotion() only for explicitly supported retarget "
                "profiles such as upper_body_wave_v1."
            ),
            "todo": (
                "Implement full-body HumanML3D/SMPL -> gmt_g1_23 retargeting "
                "before enabling whole-body diffusion SkillMotion export."
            ),
        }
        (target / f"{self.config.skill_name}_status.json").write_text(
            json.dumps(status, indent=2), encoding="utf-8"
        )
        return status

    # -- SkillMotion conversion -----------------------------------------
    def _source_metadata(self, extra: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        metadata = {
            "model": self.config.model_name,
            "source_name": self.config.source_name,
            "license": self.config.license,
            "config_path": self.config.config_path,
            "repository": self.config.repository,
            "checkpoint_path": self.config.checkpoint_path,
        }
        metadata.update(dict(extra or {}))
        return metadata

    def _canonical_from_raw(self, raw_motion: RawDiffusionMotion) -> CanonicalHumanMotion:
        return CanonicalHumanMotion(
            motion_type="human_joints",
            fps=float(raw_motion.fps),
            num_frames=int(raw_motion.joints.shape[0]),
            source_path=str(raw_motion.source_path or self.config.raw_output_dir),
            source_model=self.config.model_name,
            prompt=raw_motion.text or self.config.prompt,
            metadata=dict(raw_motion.metadata or {}),
            joint_positions=np.asarray(raw_motion.joints, dtype=np.float32),
            joint_names=[],
            root_trajectory=np.asarray(raw_motion.joints, dtype=np.float32)[:, 0, :].copy(),
            skeleton_type=raw_motion.skeleton,
        )

    def convert(self, raw_motion: Any, *args: Any, **kwargs: Any):
        """Convert supported canonical diffusion motion into a SkillMotion.

        Human motion goes through the retargeter registry. Robot qpos motion goes
        through RobotMotionNormalizer and does not require human retargeting.
        Unsupported or ambiguous inputs raise explicit errors; no qpos is
        fabricated.
        """
        export_name = Path(self.config.skillmotion_export_path).name or self.config.skill_name
        if isinstance(raw_motion, RawDiffusionMotion):
            canonical = self._canonical_from_raw(raw_motion)
        else:
            canonical = raw_motion

        if isinstance(canonical, CanonicalHumanMotion):
            source_asset = canonical.source_path or self.config.raw_output_dir
            return self.retargeters.convert(
                canonical,
                config=self.config,
                name=export_name,
                source_asset=str(source_asset),
                source_metadata=self._source_metadata(
                    {
                        "detected_type": canonical.metadata.get("detected_type", "human_joints"),
                        "conversion_path": canonical.metadata.get(
                            "conversion_path", "human_to_g1_retarget"
                        ),
                    }
                ),
            )
        if isinstance(canonical, CanonicalRobotMotion):
            normalizer = RobotMotionNormalizer(
                RobotMotionNormalizerConfig(
                    robot="g1",
                    dof=23,
                    joint_order="gmt_g1_23",
                )
            )
            return normalizer.normalize(
                canonical,
                name=export_name,
                source_metadata=self._source_metadata(canonical.metadata),
                skill_type=self.config.skill_type,
                recovery_tag=self.config.recovery_tag,
            )
        raise ValueError(
            "DiffusionMotionAdapter.convert expected RawDiffusionMotion, "
            "CanonicalHumanMotion, or CanonicalRobotMotion"
        )

    def export_skillmotion(
        self,
        raw_motion: RawDiffusionMotion,
        library_root: Optional[str] = None,
    ) -> Path:
        """Convert and save a supported diffusion SkillMotion profile."""
        motion = self.convert(raw_motion)
        target_root = library_root
        if target_root is None:
            export_path = Path(self.config.skillmotion_export_path)
            target_root = str(export_path.parent if export_path.parent != Path("") else "skillmotion_library")
        return SkillMotionExporter().export(motion, target_root)

    def status_path(self, status_dir: Optional[str] = None) -> Path:
        target = self._resolve(status_dir or self.config.raw_output_dir)
        return target / f"{self.config.skill_name}_conversion_status.json"

    def write_status(
        self,
        status: DiffusionConversionStatus,
        status_dir: Optional[str] = None,
    ) -> Path:
        return status.write(self.status_path(status_dir=status_dir))

    def convert_file(
        self,
        path: str,
        library_root: Optional[str] = None,
        status_dir: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Detect, parse, convert, export, and record a conversion status.

        Blocked cases return a status dict instead of raising, so batch
        conversion can record why a candidate was refused.
        """
        detection = self.detector.detect(path, metadata=self._detection_metadata())
        if detection.detected_type == DiffusionMotionType.UNKNOWN:
            status = DiffusionConversionStatus(
                status="blocked_unknown_format",
                detected_type=detection.detected_type.value,
                confidence=float(detection.confidence),
                parser=detection.required_parser,
                conversion_path=detection.required_conversion_path,
                retarget_profile=self.config.retarget_profile,
                output_skillmotion=None,
                warnings=list(detection.warnings),
                errors=list(detection.missing_fields),
                reason="unknown_or_low_confidence_motion_format",
            )
            self.write_status(status, status_dir=status_dir)
            return status.to_dict()
        if detection.required_conversion_path.startswith("blocked_"):
            status = DiffusionConversionStatus(
                status=detection.required_conversion_path,
                detected_type=detection.detected_type.value,
                confidence=float(detection.confidence),
                parser=detection.required_parser,
                conversion_path=detection.required_conversion_path,
                retarget_profile=self.config.retarget_profile,
                output_skillmotion=None,
                warnings=list(detection.warnings),
                errors=list(detection.missing_fields),
                reason="required_fields_or_conversion_path_missing",
            )
            self.write_status(status, status_dir=status_dir)
            return status.to_dict()

        try:
            canonical = parse_diffusion_motion(path, detection=detection, config=self.config)
            motion = self.convert(canonical)
            target_root = library_root
            if target_root is None:
                export_path = Path(self.config.skillmotion_export_path)
                target_root = str(
                    export_path.parent
                    if export_path.parent != Path("")
                    else "skillmotion_library"
                )
            output = SkillMotionExporter().export(motion, target_root)
            status = DiffusionConversionStatus(
                status="converted",
                detected_type=detection.detected_type.value,
                confidence=float(detection.confidence),
                parser=detection.required_parser,
                conversion_path=detection.required_conversion_path,
                retarget_profile=self.config.retarget_profile,
                output_skillmotion=str(output),
                warnings=list(detection.warnings),
                errors=[],
            )
        except DiffusionRetargetingNotImplemented as exc:
            status = DiffusionConversionStatus(
                status="blocked_retarget_not_implemented",
                detected_type=detection.detected_type.value,
                confidence=float(detection.confidence),
                parser=detection.required_parser,
                conversion_path=detection.required_conversion_path,
                retarget_profile=self.config.retarget_profile,
                output_skillmotion=None,
                warnings=list(detection.warnings),
                errors=[str(exc)],
                reason="retargeter_not_available",
            )
        except ValueError as exc:
            status = DiffusionConversionStatus(
                status="blocked_invalid_motion",
                detected_type=detection.detected_type.value,
                confidence=float(detection.confidence),
                parser=detection.required_parser,
                conversion_path=detection.required_conversion_path,
                retarget_profile=self.config.retarget_profile,
                output_skillmotion=None,
                warnings=list(detection.warnings),
                errors=[str(exc)],
                reason="motion_validation_failed",
            )
        self.write_status(status, status_dir=status_dir)
        return status.to_dict()


class SkillMotionExporter:
    """Export final qpos/qvel motion through the SkillMotion storage boundary."""

    def export(self, motion: Any, library_root: str) -> Path:
        return save_skillmotion(motion, library_root)
