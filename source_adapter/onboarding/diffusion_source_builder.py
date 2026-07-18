"""Author a configs/sources/diffusion_<name>.yaml from diffusion-model info.

Generalizes configs/sources/diffusion_mdm_wave_real.yaml: nothing is hardcoded to
MDM or to a wave prompt. The generation entrypoint keeps literal `{prompt}`,
`{seed}`, `{output_dir}` tokens so the CandidateGenerator can substitute the
missing-skill intent/seed/output dir at generation time (see
DiffusionMotionAdapter.generate(overrides=...)).

The written file is round-trip validated through DiffusionSourceConfig.from_yaml,
so an unusable config fails loudly instead of silently registering a dead source.
"""
from __future__ import annotations

from pathlib import Path
import shlex
from typing import Any, Dict, List, Optional, Sequence

import yaml

from source_adapter.diffusion.diffusion_motion import DiffusionSourceConfig

HUMAN_FORMATS = {"mdm_results_npy", "joint_positions_array"}
ROBOT_FORMATS = {"robot_qpos_npz", "robot_qpos_npy"}
KNOWN_FORMATS = HUMAN_FORMATS | ROBOT_FORMATS


def _slug(value: str) -> str:
    keep = [c if (c.isalnum() or c in {"_", "-"}) else "_" for c in str(value).lower()]
    slug = "".join(keep).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "model"


def build_diffusion_source(
    model_name: str,
    model_dir: str,
    checkpoint_path: str,
    generation_command: str,
    raw_output_format: str,
    supported_action_categories: Sequence[str],
    retarget_profile: str,
    example_prompt: str,
    *,
    skeleton: Optional[str] = None,
    skill_type: Optional[str] = None,
    recovery_tag: str = "normal",
    fps: float = 20.0,
    output_fps: Optional[float] = None,
    repository: str = "",
    license: str = "unknown",
    base_pose_skill: str = "stable_stand_bridge",
    controlled_joints: Optional[List[str]] = None,
    raw_output_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the diffusion source YAML mapping (not written yet)."""
    if raw_output_format not in KNOWN_FORMATS:
        raise ValueError(
            f"unsupported raw_output_format {raw_output_format!r}; "
            f"expected one of {sorted(KNOWN_FORMATS)}"
        )
    categories = [str(c).strip() for c in supported_action_categories if str(c).strip()]
    if not categories:
        raise ValueError("supported_action_categories must be non-empty")
    name = _slug(model_name)
    source_name = f"diffusion_{name}"

    entrypoint = shlex.split(str(generation_command))
    if not entrypoint:
        raise ValueError("generation_command must be a non-empty command string")

    representation = "human_joints" if raw_output_format in HUMAN_FORMATS else "robot_qpos"
    if representation == "human_joints" and not skeleton:
        skeleton = "humanml3d_22"
    resolved_skill_type = skill_type or categories[0]
    resolved_output_fps = float(output_fps if output_fps is not None else 50.0)

    spec: Dict[str, Any] = {
        "schema_version": 1,
        "source_name": source_name,
        "source_type": "diffusion_generated",
        "license": license,
        "descriptor": {
            "source_id": source_name,
            "upstream_location": repository or str(model_dir),
            "version_or_commit": "",
            "dependencies": [],
            "prompt_inputs": ["prompt"],
            "conditioning_inputs": ["seed", "output_dir"],
            "body_coverage": "upper_body" if resolved_skill_type.startswith("upper_body") else "full_body",
            "coordinate_conventions": (
                "HumanML3D joint xyz positions by frame; pelvis/root inferred from joint 0"
                if representation == "human_joints"
                else "root translation meters + root quaternion xyzw + gmt_g1_23 dof radians"
            ),
            "root_pose_convention": (
                "no explicit robot root pose; human root inferred from pelvis trajectory"
                if representation == "human_joints"
                else "explicit robot root pose in qpos: xyz + quaternion xyzw"
            ),
            "tracker_compatibility": ["gmt_g1"],
            "validation_commands": [
                "python scripts/validation/validate_diffusion_adapter_smoke.py",
                "python scripts/validation/validate_source_adapter_agent.py",
            ],
            "known_limitations": (
                ["human diffusion outputs require retargeting before G1 replay"]
                if representation == "human_joints"
                else ["planner eligibility remains gated on tracker validation"]
            ),
        },
        "supported_action_categories": categories,
        "model": {
            "name": name,
            "repository": repository,
            "repo_dir": str(model_dir),
            "checkpoint_path": str(checkpoint_path),
        },
        "generation": {
            "entrypoint": entrypoint,
            "prompt": str(example_prompt),
        },
        "output": {
            "skeleton": str(skeleton or ""),
            "representation": representation,
            "fps": float(fps),
            "raw_output_dir": str(raw_output_dir or f"assets/actions/candidates/generated/diffusion/{name}"),
            "raw_output_format": raw_output_format,
            "skill_name": f"{source_name}_motion",
            "skill_export_path": f"assets/actions/skills/{source_name}",
        },
        "role": {
            "skill_type": resolved_skill_type,
            "recovery_tag": recovery_tag,
        },
        "target_robot": "unitree_g1",
        "qpos_conversion": retarget_profile,
        "retargeting": {
            "retarget_profile": retarget_profile,
            "base_pose_skill": base_pose_skill,
            "base_library_root": "assets/actions/skills",
            "active_side": "right",
            "controlled_joints": list(controlled_joints or []),
            "output_fps": resolved_output_fps,
        },
    }
    return spec


def write_diffusion_source(
    spec: Dict[str, Any],
    output_dir: str | Path = "configs/sources",
) -> Path:
    """Write the spec to configs/sources/<source_name>.yaml and validate it loads."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{spec['source_name']}.yaml"
    path.write_text(yaml.safe_dump(spec, sort_keys=False), encoding="utf-8")
    # Round-trip validation: a config that DiffusionSourceConfig cannot parse is
    # useless to the selector/generator, so fail here rather than register it.
    DiffusionSourceConfig.from_yaml(str(path))
    return path


def author_diffusion_source(output_dir: str | Path = "configs/sources", **kwargs: Any) -> Path:
    """Convenience: build + write + validate in one call. Returns the file path."""
    return write_diffusion_source(build_diffusion_source(**kwargs), output_dir=output_dir)
