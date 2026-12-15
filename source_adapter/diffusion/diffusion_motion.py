"""DiffusionMotionAdapter: general diffusion-generated motion -> CHOREO.

CONSERVATIVE AND OFFLINE-ONLY. The adapter does not assume every diffusion model
outputs human motion. It inspects raw diffusion outputs, parses them into a
canonical human or robot representation, and only exports a Skill when a
known conversion path exists:

  diffusion raw output
  -> format/type detection
  -> parser
  -> canonical motion representation
  -> retargeting or robot qpos normalization
  -> Skill export for diffusion_wave_right_hand

Human outputs still require explicit human-to-G1 retargeting. Supported paths
are the narrow `upper_body_wave_v1` MVP and the opt-in
`full_body_humanml3d_gmr_v1` file-based GMR path. Robot qpos diffusion outputs
can bypass human retargeting when they provide complete G1 qpos metadata.
Unsupported or ambiguous outputs are blocked with a status record. The adapter
NEVER fabricates qpos.npy. The full-body GMR path is also tracker-audit gated:
retarget success alone is not enough to report a converted Skill.

This adapter does not import torch or the diffusion repo: generation runs in a
separate environment (see external/motion_sources/diffusion_models/<model>/README.md)
and this module only orchestrates and ingests the raw output.
"""
from dataclasses import dataclass, field
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional

import json
import os
import subprocess

import numpy as np
import yaml

from source_adapter.generation.tracker_audit import gmt_tracker_audit
from source_adapter.skill import save_skill
from source_adapter.diffusion.diffusion_formats import (
    CanonicalHumanMotion,
    CanonicalRobotMotion,
    DiffusionConversionStatus,
    DiffusionMotionDetection,
    DiffusionMotionFormatDetector,
    DiffusionMotionType,
    DiffusionRetargetingNotImplemented,
)
from source_adapter.diffusion.diffusion_parsers import parse_diffusion_motion
from source_adapter.diffusion.diffusion_retarget_registry import (
    GMR_FULL_BODY_PROFILES,
    RetargeterRegistry,
    UNSUPPORTED_FULL_BODY_PROFILES,
)
from source_adapter.diffusion.gmr_retarget import GMRRetargetAdapter
from source_adapter.diffusion.humanml3d_retarget import SUPPORTED_PROFILE
from source_adapter.qpos.robot_motion_normalizer import (
    RobotMotionNormalizer,
    RobotMotionNormalizerConfig,
)

SUPPORTED_SKELETONS = {"humanml3d_22", "smpl_24"}
KNOWN_MODELS = {"mdm", "mld"}
RAW_OUTPUT_FORMAT_ALIASES = {
    "humanml3d_joint_positions_npy": "joint_positions_array",
}
REPO_ROOT = Path(__file__).resolve().parents[2]


def _repo_path(value: Any) -> str:
    if value is None or str(value) == "":
        return ""
    path = Path(os.path.expandvars(str(value)))
    return str(path if path.is_absolute() else REPO_ROOT / path)


def _require(mapping: Dict[str, Any], key: str, config_path: str) -> Any:
    if not isinstance(mapping, dict) or key not in mapping or mapping[key] is None:
        raise ValueError(
            f"Diffusion source config {config_path} is missing required key: {key}"
        )
    return mapping[key]


def _optional_non_negative_int(
    value: Any,
    *,
    config_path: str,
    key: str,
) -> Optional[int]:
    if value is None or value == "":
        return None
    try:
        out = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Diffusion source config {config_path} key {key} must be an integer or null"
        ) from exc
    if out < 0:
        raise ValueError(
            f"Diffusion source config {config_path} key {key} must be >= 0"
        )
    return out


def _preferred_generation_cwd(argv: List[str], repo_dir: Optional[str]) -> str:
    repo_root = REPO_ROOT
    model_root = Path(repo_dir) if repo_dir else None
    for tok in argv:
        if not tok or tok.startswith("-"):
            continue
        repo_tok = repo_root / tok
        model_tok = (model_root / tok) if model_root is not None else None
        if repo_tok.exists() and (model_tok is None or not model_tok.exists()):
            return str(repo_root)
    return str(model_root or repo_root)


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
    start_frame: Optional[int]
    end_frame: Optional[int]
    skill_type: str
    recovery_tag: str
    skill_export_path: str
    license: str
    raw: Dict[str, Any] = field(default_factory=dict)

    @staticmethod
    def from_yaml(config_path: str) -> "DiffusionSourceConfig":
        path = Path(config_path)
        if not path.is_absolute():
            path = REPO_ROOT / path
        if not path.exists():
            raise ValueError(f"Diffusion source config not found: {config_path}")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError(f"Diffusion source config {config_path} must be a mapping")

        source_type = data.get("source_type")
        if source_type not in {"diffusion_generated", "text_motion_generated", "style_motion_generated"}:
            raise ValueError(
                f"Diffusion source config {config_path} key source_type must be "
                f"'diffusion_generated', 'text_motion_generated' or 'style_motion_generated', got: {source_type}"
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
        raw_output_format = RAW_OUTPUT_FORMAT_ALIASES.get(raw_output_format, raw_output_format)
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
            base_library_root = str(retargeting.get("base_library_root", "assets/actions/skills"))
            start_frame = _optional_non_negative_int(
                retargeting.get("start_frame"),
                config_path=config_path,
                key="retargeting.start_frame",
            )
            end_frame = _optional_non_negative_int(
                retargeting.get("end_frame"),
                config_path=config_path,
                key="retargeting.end_frame",
            )
        else:
            retarget_profile = str(retargeting)
            base_pose_skill = "stable_stand_bridge"
            active_side = "right"
            controlled_joints = []
            output_fps = float(output.get("fps", 20.0))
            base_library_root = "assets/actions/skills"
            start_frame = None
            end_frame = None
        if (
            start_frame is not None
            and end_frame is not None
            and end_frame <= start_frame
        ):
            raise ValueError(
                f"Diffusion source config {config_path} requires retargeting.end_frame > retargeting.start_frame"
            )

        return DiffusionSourceConfig(
            config_path=str(path),
            source_name=str(_require(data, "source_name", config_path)),
            model_name=model_name,
            repository=str(_require(model, "repository", config_path)),
            repo_dir=_repo_path(model.get("repo_dir", "")),
            checkpoint_path=_repo_path(model.get("checkpoint_path", "")),
            generate_entrypoint=[os.path.expandvars(str(tok)) for tok in entrypoint],
            prompt=str(_require(generation, "prompt", config_path)),
            raw_output_dir=_repo_path(_require(output, "raw_output_dir", config_path)),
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
            base_library_root=_repo_path(base_library_root),
            start_frame=start_frame,
            end_frame=end_frame,
            skill_type=str(role.get("skill_type", "full_body")),
            recovery_tag=str(role.get("recovery_tag", "normal")),
            skill_export_path=_repo_path(
                output.get("skill_export_path",
                           f"assets/actions/skills/diffusion_{output.get('skill_name', 'motion')}")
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
    narrow: only explicitly supported profiles convert; other full-body diffusion
    requests stay blocked.
    """

    conversion_supported = True
    supported_retarget_profiles = {SUPPORTED_PROFILE, *GMR_FULL_BODY_PROFILES}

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
            path = REPO_ROOT / path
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
    def generate(self, execute: bool = False, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Invoke the model's own generation entrypoint (offline).

        Returns a status dict. Never fabricates motion: if the model is not
        present, returns status 'blocked' with a clear reason instead of
        producing output.

        ``overrides`` substitutes request fields in the argv template so one
        source profile can serve different semantic and completion contracts.
        """
        availability = self.model_available()
        argv = list(self.config.generate_entrypoint)
        out_dir = self._resolve(self.config.raw_output_dir)
        if overrides:
            repl = {
                "{prompt}": str(overrides.get("prompt", self.config.prompt)),
                "{seed}": str(overrides.get("seed", "")),
                "{output_dir}": str(overrides.get("output_dir", out_dir or "")),
                "{duration}": str(overrides.get("duration", "")),
                "{cycle_count}": str(overrides.get("cycle_count", "")),
                "{target_angle_deg}": str(overrides.get("target_angle_deg", "")),
            }
            argv = [
                tok if tok in repl else "".join(
                    repl.get(part, part) for part in [tok]
                )
                for tok in argv
            ]
            argv = [
                tok.replace("{prompt}", repl["{prompt}"])
                   .replace("{seed}", repl["{seed}"])
                   .replace("{output_dir}", repl["{output_dir}"])
                   .replace("{duration}", repl["{duration}"])
                   .replace("{cycle_count}", repl["{cycle_count}"])
                   .replace("{target_angle_deg}", repl["{target_angle_deg}"])
                for tok in argv
            ]
            if overrides.get("output_dir"):
                out_dir = self._resolve(str(overrides["output_dir"]))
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
                "diffusion source or checkpoint missing locally; see the model README. "
                "No motion was generated."
            )
            return status
        # Model present: run its generator in its own environment. We do not
        # capture stdout/stderr semantics here beyond return code.
        if out_dir is not None:
            out_dir.mkdir(parents=True, exist_ok=True)
        run_cwd = _preferred_generation_cwd(argv, availability["repo_dir"])
        env = os.environ.copy()
        if (self.config.raw.get("generation") or {}).get("clear_pythonpath"):
            env.pop("PYTHONPATH", None)
        completed = subprocess.run(argv, cwd=run_cwd, capture_output=True, text=True, env=env)
        if out_dir is not None:
            (out_dir / "generation.stdout").write_text(completed.stdout or "", encoding="utf-8")
            (out_dir / "generation.stderr").write_text(completed.stderr or "", encoding="utf-8")
            status["stdout_path"] = str(out_dir / "generation.stdout")
            status["stderr_path"] = str(out_dir / "generation.stderr")
        status["status"] = "ran" if completed.returncode == 0 else (
            "blocked" if completed.returncode == 3 and "KIMODO_RESOURCE_BLOCKED:" in completed.stderr else "failed"
        )
        if status["status"] == "blocked":
            status["failure_category"] = "resource"
            status["reason"] = completed.stderr.strip()
        status["returncode"] = completed.returncode
        status["cwd"] = run_cwd
        if completed.returncode != 0:
            status["stdout_tail"] = (completed.stdout or "")[-2000:]
            status["stderr_tail"] = (completed.stderr or "")[-2000:]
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
        """Persist raw generated motion + a status record without Skill export."""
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
            "skill_export": "blocked",
            "blocked_reason": (
                "export_raw is intentionally raw-only and never writes Skill. "
                "Use export_skill() only for explicitly supported retarget "
                "profiles such as upper_body_wave_v1."
            ),
            "todo": (
                "Implement full-body HumanML3D/SMPL -> gmt_g1_23 retargeting "
                "before enabling whole-body diffusion Skill export."
            ),
        }
        (target / f"{self.config.skill_name}_status.json").write_text(
            json.dumps(status, indent=2), encoding="utf-8"
        )
        return status

    # -- Skill conversion -----------------------------------------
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
        """Convert supported canonical diffusion motion into a Skill.

        Human motion goes through the retargeter registry. Robot qpos motion goes
        through RobotMotionNormalizer and does not require human retargeting.
        Unsupported or ambiguous inputs raise explicit errors; no qpos is
        fabricated.
        """
        export_name = Path(self.config.skill_export_path).name or self.config.skill_name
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
                source_type=str(self.config.raw.get("source_type") or "diffusion_generated"),
            )
        raise ValueError(
            "DiffusionMotionAdapter.convert expected RawDiffusionMotion, "
            "CanonicalHumanMotion, or CanonicalRobotMotion"
        )

    def export_skill(
        self,
        raw_motion: RawDiffusionMotion,
        library_root: Optional[str] = None,
    ) -> Path:
        """Convert and save a supported diffusion Skill profile."""
        motion = self.convert(raw_motion)
        target_root = library_root
        if target_root is None:
            export_path = Path(self.config.skill_export_path)
            target_root = str(export_path.parent if export_path.parent != Path("") else "assets/actions/skills")
        return SkillExporter().export(motion, target_root)

    def status_path(self, status_dir: Optional[str] = None) -> Path:
        target = self._resolve(status_dir or self.config.raw_output_dir)
        return target / f"{self.config.skill_name}_conversion_status.json"

    def write_status(
        self,
        status: DiffusionConversionStatus,
        status_dir: Optional[str] = None,
    ) -> Path:
        return status.write(self.status_path(status_dir=status_dir))

    def _gmr_full_body_status(
        self,
        path: str,
        detection: DiffusionMotionDetection,
        library_root: Optional[str],
        tracker_audit: bool = True,
    ) -> Optional[DiffusionConversionStatus]:
        profile = str(self.config.retarget_profile or "")
        if detection.detected_type != DiffusionMotionType.HUMAN_JOINTS:
            return None
        if self.config.raw_output_format != "mdm_results_npy":
            return None
        if profile in GMR_FULL_BODY_PROFILES:
            adapter = GMRRetargetAdapter(
                repo_root=REPO_ROOT,
                align_heading_to_stand=bool(
                    (self.config.raw.get("retargeting") or {}).get("align_heading_to_stand", False)
                ),
            )
            route_evidence = adapter.route_evidence(retarget_profile=profile)
            result = adapter.retarget(
                source_motion=path,
                source_format=self.config.raw_output_format,
                target_robot="g1_23dof",
                output_fps=self.config.output_fps,
                skill_name=self.config.skill_name,
                start_frame=self.config.start_frame,
                end_frame=self.config.end_frame,
            )
            if result["status"] == "ok":
                diagnostics = dict(result["diagnostics"] or {})
                diagnostics["source_frame_window"] = {
                    "start_frame": self.config.start_frame,
                    "end_frame": self.config.end_frame,
                }
                diagnostics["route_evidence"] = dict(route_evidence)
                if tracker_audit:
                    with tempfile.TemporaryDirectory(prefix="diffusion_gmr_audit_") as td:
                        tmp_library = Path(td) / "library"
                        tmp_asset = SkillExporter().export(result["skill"], str(tmp_library))
                        audit = gmt_tracker_audit(
                            str(tmp_library),
                            tmp_asset.name,
                            repo_root=REPO_ROOT,
                            skill=self.config.skill_name,
                            source_type=str(self.config.raw.get("source_type") or "diffusion_generated"),
                            fps=float(result["skill"].fps),
                        )
                    diagnostics["tracker_audit"] = audit
                    if not audit.get("passed", False):
                        return DiffusionConversionStatus(
                            status="failed_tracker_audit",
                            detected_type=detection.detected_type.value,
                            confidence=float(detection.confidence),
                            parser=detection.required_parser,
                            conversion_path="gmr_full_body_retarget",
                            retarget_profile=profile,
                            output_skill=None,
                            warnings=list(detection.warnings),
                            errors=[],
                            reason="tracker_audit_failed",
                            diagnostics=diagnostics,
                        )
                target_root = library_root
                if target_root is None:
                    export_path = Path(self.config.skill_export_path)
                    target_root = str(
                        export_path.parent
                        if export_path.parent != Path("")
                        else "assets/actions/skills"
                    )
                result["skill"].source.type = str(
                    self.config.raw.get("source_type") or "diffusion_generated"
                )
                result["skill"].source.original_asset = str(path)
                result["skill"].source.adapter = "GMRRetargetAdapter"
                result["skill"].source.metadata = {
                    **dict(result["skill"].source.metadata or {}),
                    **self._source_metadata(
                        {
                            "detected_type": detection.detected_type.value,
                            "conversion_path": "gmr_full_body_retarget",
                            "raw_output_format": self.config.raw_output_format,
                            "source_frame_window": diagnostics["source_frame_window"],
                        }
                    ),
                    **route_evidence,
                }
                output = SkillExporter().export(result["skill"], target_root)
                return DiffusionConversionStatus(
                    status="converted",
                    detected_type=detection.detected_type.value,
                    confidence=float(detection.confidence),
                    parser=detection.required_parser,
                    conversion_path="gmr_full_body_retarget",
                    retarget_profile=profile,
                    output_skill=str(output),
                    warnings=list(detection.warnings),
                    errors=[],
                    reason="gmr_retarget_ok",
                    diagnostics=diagnostics,
                )
            return DiffusionConversionStatus(
                status=str(result["status"]),
                detected_type=detection.detected_type.value,
                confidence=float(detection.confidence),
                parser=detection.required_parser,
                conversion_path="gmr_full_body_retarget",
                retarget_profile=profile,
                output_skill=None,
                warnings=list(detection.warnings),
                errors=[],
                reason=str(result["reason"]),
                diagnostics={
                    **dict(result["diagnostics"] or {}),
                    "route_evidence": dict(route_evidence),
                },
            )
        if profile not in UNSUPPORTED_FULL_BODY_PROFILES:
            return None
        return DiffusionConversionStatus(
            status="blocked_retarget_not_implemented",
            detected_type=detection.detected_type.value,
            confidence=float(detection.confidence),
            parser=detection.required_parser,
            conversion_path="gmr_full_body_retarget",
            retarget_profile=profile,
            output_skill=None,
            warnings=list(detection.warnings),
            errors=[],
            reason="retarget_profile_not_supported",
            diagnostics={
                "requested_retarget_profile": profile,
                "supported_full_body_profiles": sorted(GMR_FULL_BODY_PROFILES),
                "bridge_available_for_raw_output_format": "mdm_results_npy",
            },
        )

    def convert_file(
        self,
        path: str,
        library_root: Optional[str] = None,
        status_dir: Optional[str] = None,
        tracker_audit: bool = True,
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
                output_skill=None,
                warnings=list(detection.warnings),
                errors=list(detection.missing_fields),
                reason="unknown_or_low_confidence_motion_format",
            )
            self.write_status(status, status_dir=status_dir)
            return status.to_dict()
        gmr_status = self._gmr_full_body_status(
            path, detection, library_root, tracker_audit=tracker_audit
        )
        if gmr_status is not None:
            self.write_status(gmr_status, status_dir=status_dir)
            return gmr_status.to_dict()
        if detection.required_conversion_path.startswith("blocked_"):
            status = DiffusionConversionStatus(
                status=detection.required_conversion_path,
                detected_type=detection.detected_type.value,
                confidence=float(detection.confidence),
                parser=detection.required_parser,
                conversion_path=detection.required_conversion_path,
                retarget_profile=self.config.retarget_profile,
                output_skill=None,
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
                export_path = Path(self.config.skill_export_path)
                target_root = str(
                    export_path.parent
                    if export_path.parent != Path("")
                    else "assets/actions/skills"
                )
            output = SkillExporter().export(motion, target_root)
            status = DiffusionConversionStatus(
                status="converted",
                detected_type=detection.detected_type.value,
                confidence=float(detection.confidence),
                parser=detection.required_parser,
                conversion_path=detection.required_conversion_path,
                retarget_profile=self.config.retarget_profile,
                output_skill=str(output),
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
                output_skill=None,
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
                output_skill=None,
                warnings=list(detection.warnings),
                errors=[str(exc)],
                reason="motion_validation_failed",
            )
        self.write_status(status, status_dir=status_dir)
        return status.to_dict()


class SkillExporter:
    """Export final qpos/qvel motion through the Skill storage boundary."""

    def export(self, motion: Any, library_root: str) -> Path:
        return save_skill(motion, library_root)
