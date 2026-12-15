"""Descriptor-driven validation for diffusion motion sources.

This is a thin integration layer over the existing diffusion adapter, source
selector, candidate generator, and GMT tracker audit. It does not introduce a
new motion path; it makes the current path inspectable and classifies a source
as ready / partial / blocked / failed with concrete diagnostics.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional

import yaml

from source_adapter.generation.candidate_generator import CandidateGenerator
from source_adapter.generation.missing_skill import (
    GenerationConstraints,
    MissingSkillRequest,
    TaskContext,
)
from source_adapter.generation.source_selector import (
    MotionSource,
    RuleBasedSourceSelector,
)
from source_adapter.generation.tracker_audit import gmt_tracker_audit
from source_adapter.diffusion.diffusion_motion import (
    DiffusionMotionAdapter,
    DiffusionSourceConfig,
)


_RAW_OUTPUT_FORMAT_ALIASES = {
    "humanml3d_joint_positions_npy": "joint_positions_array",
}


class DiffusionOnboardingStatus(str, Enum):
    READY = "ready"
    PARTIAL = "partial"
    BLOCKED = "blocked"
    FAILED = "failed"


@dataclass(frozen=True)
class DiffusionSourceDescriptor:
    source_id: str
    upstream_location: str
    version_or_commit: str
    license: str
    dependencies: List[str]
    entry_point: List[str]
    prompt_inputs: List[str]
    conditioning_inputs: List[str]
    native_output_format: str
    output_representation: str
    body_coverage: str
    fps: float
    coordinate_conventions: str
    root_pose_convention: str
    retargeting_requirement: str
    target_robot_compatibility: Dict[str, Any]
    tracker_compatibility: List[str]
    validation_commands: List[str]
    known_limitations: List[str]
    action_categories: List[str]
    config_path: str
    model_name: str
    skill_name: str
    raw_output_dir: str
    retarget_profile: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class DiffusionOnboardingResult:
    source_id: str
    config_path: str
    status: DiffusionOnboardingStatus
    descriptor: Dict[str, Any]
    descriptor_validation: Dict[str, Any]
    environment_check: Dict[str, Any]
    output_classification: Dict[str, Any]
    adapter_validation: Dict[str, Any]
    source_selection: Dict[str, Any]
    candidate_generation: Dict[str, Any]
    tracker_audit: Dict[str, Any]
    missing_bridges: List[str] = field(default_factory=list)
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    next_required_step: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        payload = asdict(self)
        payload["status"] = self.status.value
        return payload


def _load_raw_yaml(config_path: str | Path) -> Dict[str, Any]:
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}


def _repo_commit(repo_dir: str) -> str:
    if not repo_dir:
        return ""
    path = Path(repo_dir)
    if not path.is_absolute():
        path = Path.cwd() / path
    if not path.exists():
        return ""
    try:
        proc = subprocess.run(
            ["git", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
    except Exception:
        return ""
    return proc.stdout.strip() if proc.returncode == 0 else ""


def _raw_output_format_alias(value: str) -> str:
    text = str(value or "").strip()
    return _RAW_OUTPUT_FORMAT_ALIASES.get(text, text)


def _declared_action_categories(raw: Dict[str, Any], config: DiffusionSourceConfig) -> List[str]:
    categories = raw.get("supported_action_categories") or []
    out = [str(item).strip() for item in categories if str(item).strip()]
    if out:
        return out
    return [str(config.skill_type).strip()] if str(config.skill_type).strip() else []


def _infer_body_coverage(config: DiffusionSourceConfig, raw: Dict[str, Any]) -> str:
    desc = raw.get("descriptor") or {}
    if isinstance(desc, dict) and str(desc.get("body_coverage", "")).strip():
        return str(desc["body_coverage"]).strip()
    skill_type = str(config.skill_type or "")
    if "upper_body" in skill_type:
        return "upper_body"
    if config.output_representation == "robot_qpos":
        return "full_body"
    return "full_body"


def _infer_coordinate_conventions(config: DiffusionSourceConfig, raw: Dict[str, Any]) -> str:
    desc = raw.get("descriptor") or {}
    if isinstance(desc, dict) and str(desc.get("coordinate_conventions", "")).strip():
        return str(desc["coordinate_conventions"]).strip()
    if config.output_representation == "robot_qpos":
        return "root translation meters + root quaternion xyzw + gmt_g1_23 dof radians"
    return "HumanML3D joint xyz positions by frame; pelvis/root inferred from joint 0"


def _infer_root_pose_convention(config: DiffusionSourceConfig, raw: Dict[str, Any]) -> str:
    desc = raw.get("descriptor") or {}
    if isinstance(desc, dict) and str(desc.get("root_pose_convention", "")).strip():
        return str(desc["root_pose_convention"]).strip()
    if config.output_representation == "robot_qpos":
        return "explicit robot root pose in qpos: xyz + quaternion xyzw"
    return "no explicit robot root pose; human root inferred from pelvis trajectory"


def _infer_known_limitations(config: DiffusionSourceConfig, raw: Dict[str, Any]) -> List[str]:
    desc = raw.get("descriptor") or {}
    items = desc.get("known_limitations") if isinstance(desc, dict) else None
    if isinstance(items, list) and items:
        return [str(item) for item in items if str(item).strip()]
    limitations: List[str] = []
    if config.output_representation in {"human_joints", "smpl_or_body_params"}:
        limitations.append("human diffusion outputs require retargeting before G1 replay")
    if str(config.skill_type or "").startswith("upper_body"):
        limitations.append("validated path is upper-body focused and preserves a standing base pose")
    else:
        limitations.append("full-body human-motion onboarding remains gated on a verified retarget backend")
    return limitations


def _infer_validation_commands(raw: Dict[str, Any]) -> List[str]:
    desc = raw.get("descriptor") or {}
    items = desc.get("validation_commands") if isinstance(desc, dict) else None
    if isinstance(items, list) and items:
        return [str(item) for item in items if str(item).strip()]
    return [
        "python scripts/validation/validate_diffusion_adapter_smoke.py",
        "python scripts/validation/validate_source_adapter_agent.py",
    ]


def load_diffusion_source_descriptor(config_path: str | Path) -> DiffusionSourceDescriptor:
    config = DiffusionSourceConfig.from_yaml(str(config_path))
    raw = _load_raw_yaml(config_path)
    desc = raw.get("descriptor") or {}
    if not isinstance(desc, dict):
        desc = {}
    prompt_inputs = desc.get("prompt_inputs") or ["prompt"]
    conditioning_inputs = desc.get("conditioning_inputs") or []
    entry_text = " ".join(config.generate_entrypoint)
    if "{seed}" in entry_text and "seed" not in conditioning_inputs:
        conditioning_inputs.append("seed")
    if "{output_dir}" in entry_text and "output_dir" not in conditioning_inputs:
        conditioning_inputs.append("output_dir")
    dependencies = desc.get("dependencies") or []
    tracker_compatibility = desc.get("tracker_compatibility") or ["gmt_g1"]
    version = (
        str(desc.get("version_or_commit") or "").strip()
        or str((raw.get("model") or {}).get("version_or_commit") or "").strip()
        or _repo_commit(config.repo_dir)
    )
    target_robot = str(config.target_robot or "").replace("unitree_", "")
    action_categories = _declared_action_categories(raw, config)
    return DiffusionSourceDescriptor(
        source_id=str(desc.get("source_id") or config.source_name),
        upstream_location=str(desc.get("upstream_location") or config.repository),
        version_or_commit=version,
        license=str(raw.get("license") or config.license or ""),
        dependencies=[str(item) for item in dependencies if str(item).strip()],
        entry_point=list(config.generate_entrypoint),
        prompt_inputs=[str(item) for item in prompt_inputs if str(item).strip()],
        conditioning_inputs=[str(item) for item in conditioning_inputs if str(item).strip()],
        native_output_format=_raw_output_format_alias(config.raw_output_format),
        output_representation=str(config.output_representation),
        body_coverage=_infer_body_coverage(config, raw),
        fps=float(config.fps),
        coordinate_conventions=_infer_coordinate_conventions(config, raw),
        root_pose_convention=_infer_root_pose_convention(config, raw),
        retargeting_requirement=(
            "not_required_robot_qpos"
            if config.output_representation == "robot_qpos"
            else str(config.retarget_profile or "retarget_backend_required")
        ),
        target_robot_compatibility={
            "robot": target_robot,
            "joint_order": str(config.joint_order or ""),
        },
        tracker_compatibility=[str(item) for item in tracker_compatibility if str(item).strip()],
        validation_commands=_infer_validation_commands(raw),
        known_limitations=_infer_known_limitations(config, raw),
        action_categories=action_categories,
        config_path=str(config_path),
        model_name=str(config.model_name),
        skill_name=str(config.skill_name),
        raw_output_dir=str(config.raw_output_dir),
        retarget_profile=str(config.retarget_profile),
    )


def _validate_descriptor(descriptor: DiffusionSourceDescriptor) -> Dict[str, Any]:
    missing = []
    scalar_fields = {
        "source_id": descriptor.source_id,
        "upstream_location": descriptor.upstream_location,
        "version_or_commit": descriptor.version_or_commit,
        "license": descriptor.license,
        "native_output_format": descriptor.native_output_format,
        "body_coverage": descriptor.body_coverage,
        "coordinate_conventions": descriptor.coordinate_conventions,
        "root_pose_convention": descriptor.root_pose_convention,
        "retargeting_requirement": descriptor.retargeting_requirement,
    }
    for key, value in scalar_fields.items():
        if not str(value or "").strip():
            missing.append(key)
    if not descriptor.entry_point:
        missing.append("entry_point")
    if not descriptor.prompt_inputs:
        missing.append("prompt_inputs")
    if not descriptor.tracker_compatibility:
        missing.append("tracker_compatibility")
    if not descriptor.validation_commands:
        missing.append("validation_commands")
    target = descriptor.target_robot_compatibility
    if not str(target.get("robot", "")).strip():
        missing.append("target_robot_compatibility.robot")
    if descriptor.output_representation == "robot_qpos" and not str(target.get("joint_order", "")).strip():
        missing.append("target_robot_compatibility.joint_order")
    return {"valid": not missing, "missing_fields": missing}


def _expected_conversion_path(config: DiffusionSourceConfig) -> str:
    rep = str(config.output_representation or "")
    if rep == "robot_qpos":
        return "robot_qpos_normalize"
    if rep in {"human_joints", "smpl_or_body_params"}:
        return "human_to_g1_retarget"
    return "blocked_unknown_format"


def _resolve_sample_output(config: DiffusionSourceConfig) -> Optional[Path]:
    root = Path(config.raw_output_dir)
    if not root.is_absolute():
        root = Path.cwd() / root
    fmt = _raw_output_format_alias(config.raw_output_format)
    if fmt == "mdm_results_npy":
        path = root / "results.npy"
        return path if path.exists() else None
    if fmt == "joint_positions_array":
        hits = sorted(root.glob("*.npy"))
        return hits[0] if len(hits) == 1 else None
    if fmt == "robot_qpos_npz":
        hits = sorted(root.glob("*.npz"))
        return hits[0] if len(hits) == 1 else None
    if fmt == "robot_qpos_npy":
        hits = sorted(root.glob("*.npy"))
        return hits[0] if len(hits) == 1 else None
    return None


def _request_for_descriptor(descriptor: DiffusionSourceDescriptor) -> MissingSkillRequest:
    category = descriptor.action_categories[0] if descriptor.action_categories else ""
    return MissingSkillRequest(
        intent=f"onboard {descriptor.source_id}",
        canonical_skill=descriptor.skill_name,
        params={},
        task_context=TaskContext(
            previous_skill="stable_stand_bridge",
            next_skill="stable_stand_bridge",
            requires_locomotion=(category == "locomotion"),
            requires_contact_change=(category in {"upper_body_strike", "high_dynamics_contact"}),
        ),
        constraints=GenerationConstraints(must_return_to_stand=True),
        library_matches=[],
        action_category=category,
        motion_semantics=descriptor.skill_name,
        semantic_category=category,
        complete_event=True,
    )


def _source_motion_source(descriptor: DiffusionSourceDescriptor) -> MotionSource:
    if descriptor.output_representation == "robot_qpos":
        return MotionSource.DIFFUSION_FULL_BODY
    return (
        MotionSource.DIFFUSION_UPPER_BODY
        if descriptor.body_coverage == "upper_body"
        else MotionSource.DIFFUSION_FULL_BODY
    )


def _validate_source_selection_and_candidate_generation(
    config_path: Path,
    descriptor: DiffusionSourceDescriptor,
    runtime_config_path: str | Path,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    request = _request_for_descriptor(descriptor)
    with tempfile.TemporaryDirectory(prefix="diffusion_onboarding_selector_") as tmp:
        tmp_root = Path(tmp)
        selector_dir = tmp_root / "sources"
        selector_dir.mkdir(parents=True, exist_ok=True)
        copied = selector_dir / config_path.name
        shutil.copy2(config_path, copied)
        selector = RuleBasedSourceSelector(
            source_config_dir=selector_dir,
            planner_skills_config=Path.cwd() / "configs" / "skills.yaml",
        )
        decision = selector.select(request)
        selected = str(decision.metadata.get("source_config") or "")
        source_selection = {
            "compatible": selected == str(copied),
            "selected_source_config": selected or None,
            "source_type": decision.source_type.value,
        }
        if not source_selection["compatible"]:
            manual_decision = decision
            manual_decision = type(decision)(
                source_type=_source_motion_source(descriptor),
                confidence=1.0,
                risk_level="low",
                reason="manual onboarding descriptor validation",
                required_pipeline=list(decision.required_pipeline),
                fallback_source=decision.fallback_source,
                metadata={"source_config": str(copied)},
            )
        else:
            manual_decision = decision
        generator = CandidateGenerator(
            candidate_root=tmp_root / "pending",
            runtime_config_path=runtime_config_path,
        )
        generated = generator.generate(request, manual_decision, execute=False)
        candidate_generation = {
            "compatible": generated.status == "dry_run",
            "status": generated.status,
            "errors": list(generated.errors),
            "metadata": dict(generated.metadata or {}),
        }
        return source_selection, candidate_generation


def run_diffusion_source_onboarding(
    config_path: str | Path,
    *,
    sample_output_path: Optional[str | Path] = None,
    runtime_config_path: str | Path = "configs/harness.yaml",
    run_tracker_audit: bool = False,
) -> DiffusionOnboardingResult:
    config_path = Path(config_path)
    if not config_path.exists():
        return DiffusionOnboardingResult(
            source_id=config_path.stem,
            config_path=str(config_path),
            status=DiffusionOnboardingStatus.FAILED,
            descriptor={},
            descriptor_validation={"valid": False, "missing_fields": ["config_path"]},
            environment_check={},
            output_classification={},
            adapter_validation={},
            source_selection={},
            candidate_generation={},
            tracker_audit={},
            diagnostics={"exception": f"config not found: {config_path}"},
            next_required_step="provide a valid diffusion source config path",
        )
    try:
        descriptor = load_diffusion_source_descriptor(config_path)
        config = DiffusionSourceConfig.from_yaml(str(config_path))
    except Exception as exc:  # noqa: BLE001
        return DiffusionOnboardingResult(
            source_id=config_path.stem,
            config_path=str(config_path),
            status=DiffusionOnboardingStatus.FAILED,
            descriptor={},
            descriptor_validation={"valid": False, "missing_fields": [], "error": str(exc)},
            environment_check={},
            output_classification={},
            adapter_validation={},
            source_selection={},
            candidate_generation={},
            tracker_audit={},
            diagnostics={"exception": str(exc)},
            next_required_step="fix the diffusion source descriptor/config and rerun onboarding",
        )

    descriptor_validation = _validate_descriptor(descriptor)
    adapter = DiffusionMotionAdapter(config)
    environment_check = adapter.model_available()
    environment_check["entrypoint_declared"] = bool(config.generate_entrypoint)
    environment_check["entrypoint_executable_present"] = bool(
        config.generate_entrypoint
        and (
            Path(config.generate_entrypoint[0]).exists()
            or shutil.which(config.generate_entrypoint[0]) is not None
        )
    )

    sample = Path(sample_output_path) if sample_output_path is not None else _resolve_sample_output(config)
    detection = (
        adapter.detector.detect(str(sample), metadata=adapter._detection_metadata())
        if sample is not None and sample.exists()
        else None
    )
    output_classification = {
        "representation": descriptor.output_representation,
        "native_output_format": descriptor.native_output_format,
        "body_coverage": descriptor.body_coverage,
        "requires_retargeting": descriptor.output_representation != "robot_qpos",
        "retarget_profile": descriptor.retarget_profile,
        "expected_conversion_path": _expected_conversion_path(config),
        "sample_output_path": str(sample) if sample is not None else None,
        "sample_observed": bool(sample is not None and sample.exists()),
        "sample_detection": detection.to_status_dict() if detection is not None else None,
    }

    supported_retarget = (
        config.output_representation == "robot_qpos"
        or config.retarget_profile in adapter.supported_retarget_profiles
    )
    adapter_validation = {
        "config_loadable": True,
        "adapter_class": type(adapter).__name__,
        "supported_retarget_profiles": sorted(adapter.supported_retarget_profiles),
        "requested_retarget_profile": config.retarget_profile,
        "retarget_profile_supported": supported_retarget,
        "expected_conversion_path": _expected_conversion_path(config),
    }

    source_selection, candidate_generation = _validate_source_selection_and_candidate_generation(
        config_path,
        descriptor,
        runtime_config_path,
    )

    missing_bridges: List[str] = []
    tracker_audit = {"status": "not_run"}
    diagnostics: Dict[str, Any] = {}

    if not descriptor_validation["valid"]:
        return DiffusionOnboardingResult(
            source_id=descriptor.source_id,
            config_path=str(config_path),
            status=DiffusionOnboardingStatus.FAILED,
            descriptor=descriptor.to_dict(),
            descriptor_validation=descriptor_validation,
            environment_check=environment_check,
            output_classification=output_classification,
            adapter_validation=adapter_validation,
            source_selection=source_selection,
            candidate_generation=candidate_generation,
            tracker_audit=tracker_audit,
            diagnostics=diagnostics,
            next_required_step="fill the missing descriptor fields and rerun onboarding",
        )

    if descriptor.output_representation in {"human_joints", "smpl_or_body_params"} and not supported_retarget:
        missing_bridges.append(f"verified_retarget_backend:{config.retarget_profile}")
        return DiffusionOnboardingResult(
            source_id=descriptor.source_id,
            config_path=str(config_path),
            status=DiffusionOnboardingStatus.BLOCKED,
            descriptor=descriptor.to_dict(),
            descriptor_validation=descriptor_validation,
            environment_check=environment_check,
            output_classification=output_classification,
            adapter_validation=adapter_validation,
            source_selection=source_selection,
            candidate_generation=candidate_generation,
            tracker_audit=tracker_audit,
            missing_bridges=missing_bridges,
            diagnostics={
                "reason": "human motion source requires a verified retarget backend that is not admitted here",
            },
            next_required_step="implement or admit a verified human-motion retarget backend for this profile",
        )

    if not environment_check.get("available", False):
        return DiffusionOnboardingResult(
            source_id=descriptor.source_id,
            config_path=str(config_path),
            status=DiffusionOnboardingStatus.PARTIAL,
            descriptor=descriptor.to_dict(),
            descriptor_validation=descriptor_validation,
            environment_check=environment_check,
            output_classification=output_classification,
            adapter_validation=adapter_validation,
            source_selection=source_selection,
            candidate_generation=candidate_generation,
            tracker_audit=tracker_audit,
            diagnostics={"reason": "model environment or checkpoint is not fully available"},
            next_required_step="make the declared repo + checkpoint available locally",
        )

    if sample is None or not sample.exists():
        return DiffusionOnboardingResult(
            source_id=descriptor.source_id,
            config_path=str(config_path),
            status=DiffusionOnboardingStatus.PARTIAL,
            descriptor=descriptor.to_dict(),
            descriptor_validation=descriptor_validation,
            environment_check=environment_check,
            output_classification=output_classification,
            adapter_validation=adapter_validation,
            source_selection=source_selection,
            candidate_generation=candidate_generation,
            tracker_audit=tracker_audit,
            diagnostics={"reason": "no sample raw output was found for adapter validation"},
            next_required_step="generate one real raw output sample and rerun onboarding",
        )

    with tempfile.TemporaryDirectory(prefix="diffusion_onboarding_convert_") as tmp:
        tmp_root = Path(tmp)
        tmp_library = tmp_root / "library"
        tmp_status = tmp_root / "status"
        conversion_status = adapter.convert_file(
            str(sample),
            library_root=str(tmp_library),
            status_dir=str(tmp_status),
        )
        diagnostics["conversion_status"] = conversion_status
        status_text = str(conversion_status.get("status", "failed"))
        if status_text != "converted":
            if status_text.startswith("blocked_"):
                missing_bridges.append(str(conversion_status.get("retarget_profile") or config.retarget_profile))
                return DiffusionOnboardingResult(
                    source_id=descriptor.source_id,
                    config_path=str(config_path),
                    status=DiffusionOnboardingStatus.BLOCKED,
                    descriptor=descriptor.to_dict(),
                    descriptor_validation=descriptor_validation,
                    environment_check=environment_check,
                    output_classification=output_classification,
                    adapter_validation=adapter_validation,
                    source_selection=source_selection,
                    candidate_generation=candidate_generation,
                    tracker_audit=tracker_audit,
                    missing_bridges=missing_bridges,
                    diagnostics=diagnostics,
                    next_required_step="add the missing parser or retarget bridge and rerun onboarding",
                )
            return DiffusionOnboardingResult(
                source_id=descriptor.source_id,
                config_path=str(config_path),
                status=DiffusionOnboardingStatus.FAILED,
                descriptor=descriptor.to_dict(),
                descriptor_validation=descriptor_validation,
                environment_check=environment_check,
                output_classification=output_classification,
                adapter_validation=adapter_validation,
                source_selection=source_selection,
                candidate_generation=candidate_generation,
                tracker_audit=tracker_audit,
                diagnostics=diagnostics,
                next_required_step="fix the raw output or conversion path and rerun onboarding",
            )

        if run_tracker_audit:
            tracker_audit = gmt_tracker_audit(
                str(tmp_library),
                config.skill_name,
                repo_root=Path.cwd(),
                skill=config.skill_name,
                source_type="diffusion_generated",
                fps=float(config.output_fps),
            )
            diagnostics["tracker_audit"] = tracker_audit
            if tracker_audit.get("status") != "tracked" or not tracker_audit.get("passed", False):
                return DiffusionOnboardingResult(
                    source_id=descriptor.source_id,
                    config_path=str(config_path),
                    status=DiffusionOnboardingStatus.FAILED,
                    descriptor=descriptor.to_dict(),
                    descriptor_validation=descriptor_validation,
                    environment_check=environment_check,
                    output_classification=output_classification,
                    adapter_validation=adapter_validation,
                    source_selection=source_selection,
                    candidate_generation=candidate_generation,
                    tracker_audit=tracker_audit,
                    diagnostics=diagnostics,
                    next_required_step="fix the converted motion or tracker path until GMT audit passes",
                )

    return DiffusionOnboardingResult(
        source_id=descriptor.source_id,
        config_path=str(config_path),
        status=DiffusionOnboardingStatus.READY,
        descriptor=descriptor.to_dict(),
        descriptor_validation=descriptor_validation,
        environment_check=environment_check,
        output_classification=output_classification,
        adapter_validation=adapter_validation,
        source_selection=source_selection,
        candidate_generation=candidate_generation,
        tracker_audit=tracker_audit,
        missing_bridges=missing_bridges,
        diagnostics=diagnostics,
        next_required_step=None,
    )


def write_onboarding_result(
    result: DiffusionOnboardingResult,
    output_path: str | Path,
) -> Path:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result.to_dict(), indent=2), encoding="utf-8")
    return path
