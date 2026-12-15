"""Inspect a raw motion file and produce a deterministic type classification.

Format detection mirrors scripts/tools/inspect_external_motion_source.py; motion typing
reuses the coarse kinematic labeler in motion_segmentation. This is the
deterministic prior the LLM later refines; it never fabricates data.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np

# Map the file suffix to a Skill SOURCE_TYPE / conversion family.
SUFFIX_SOURCE_TYPE = {
    ".pkl": "qpos_clip",
    ".csv": "motion_dataset",
    ".npy": "diffusion_generated",
    ".npz": "diffusion_generated",
    ".pt": "rl_rollout",
    ".pth": "rl_rollout",
    ".onnx": "rl_rollout",
}

# Source types with a real offline conversion adapter in this repo today
# (qpos_clip = GMT pkl; motion_dataset = LAFAN1 Unitree-G1 CSV; robot_qpos = G1
# qpos .npz/.npy). Conversion is only confirmed once the file actually loads.
OFFLINE_CONVERTIBLE = {"qpos_clip", "motion_dataset", "robot_qpos", "openhe_qpos"}

# coarse motion label -> (skill_type in SKILL_TYPES, action_category, recovery_tag)
LABEL_TO_TYPE = {
    "walk": ("locomotion", "locomotion", "normal"),
    "run": ("locomotion", "locomotion", "dynamic"),
    "dance": ("full_body", "full_body_expressive", "normal"),
    "jump": ("full_body", "high_dynamics_contact", "dynamic"),
    "fight": ("full_body", "high_dynamics_contact", "dynamic"),
    "kick": ("full_body", "full_body_expressive", "dynamic"),
    "fall": ("recovery", "high_dynamics_contact", "high_risk"),
    "get_up": ("recovery", "full_body_expressive", "safe_reentry"),
    "stand": ("stabilization", "locomotion", "normal"),
    "unknown": ("full_body", "full_body_expressive", "normal"),
}


@dataclass
class AssetInspection:
    path: str
    name: str
    suffix: str
    source_type: str
    offline_convertible: bool
    loadable_qpos: bool
    num_frames: Optional[int] = None
    dof: Optional[int] = None
    fps_hint: Optional[float] = None
    coarse_label: str = "unknown"
    coarse_confidence: float = 0.0
    skill_type_guess: str = "full_body"
    action_category_guess: str = "full_body_expressive"
    recovery_tag_guess: str = "normal"
    kinematics: Dict[str, Any] = field(default_factory=dict)
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _slug(value: str) -> str:
    keep = [c if (c.isalnum() or c in {"_", "-"}) else "_" for c in str(value).lower()]
    slug = "".join(keep).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug or "asset"


def inspect_asset(path: str | Path, motions_root: str | Path = ".") -> AssetInspection:
    p = Path(path)
    suffix = p.suffix.lower()
    if "amass" in {part.lower() for part in p.parts} and (
        p.name.lower().endswith((".npz", ".tar.bz2", ".zip"))
    ):
        convertible = p.name.lower().endswith(".npz")
        return AssetInspection(
            path=str(p),
            name=_slug(p.stem),
            suffix=suffix,
            source_type="amass_smplx",
            offline_convertible=convertible,
            loadable_qpos=False,
            notes=(
                "AMASS SMPL-X parameters identified; use the official GMR SMPL-X route."
                if convertible
                else "AMASS archive identified; extract it before retargeting."
            ),
        )
    if suffix in {".npy", ".npz"}:
        return _inspect_robot_qpos(p)
    source_type = SUFFIX_SOURCE_TYPE.get(suffix, "manual_clip")
    inspection = AssetInspection(
        path=str(p),
        name=_slug(p.stem),
        suffix=suffix,
        source_type=source_type,
        offline_convertible=source_type in OFFLINE_CONVERTIBLE,
        loadable_qpos=False,
    )

    if source_type not in OFFLINE_CONVERTIBLE:
        inspection.notes = (
            f"no offline conversion path for {suffix or 'unknown'} ({source_type}); "
            "classification is filename/format only"
        )
        return inspection

    try:
        if source_type == "qpos_clip":
            if "openhe_g1" in {part.lower() for part in p.parts}:
                qpos, qvel, fps, dof, local = _load_openhe_pkl(p)
                inspection.source_type = "openhe_qpos"
            else:
                try:
                    qpos, qvel, fps, dof, local = _load_pkl(p, motions_root)
                except Exception:
                    qpos, qvel, fps, dof, local = _load_openhe_pkl(p)
                    inspection.source_type = "openhe_qpos"
        else:  # motion_dataset (LAFAN1 CSV)
            qpos, qvel, fps, dof, local = _load_lafan_csv(p, motions_root)
    except Exception as exc:  # noqa: BLE001 — inspection must never crash onboarding
        inspection.offline_convertible = False
        inspection.notes = f"{source_type} inspection failed: {type(exc).__name__}: {exc}"
        return inspection

    # ponytail: include the parent path because official datasets often put the
    # semantic label in a category directory (for example karate/M_Move1.pkl).
    _classify_from_qpos(inspection, qpos, qvel, fps, dof, local, str(p))
    return inspection


def _inspect_robot_qpos(p: Path) -> AssetInspection:
    """Classify a .npy/.npz: convertible only when it holds complete G1 qpos;
    otherwise blocked with the parser/retarget_profile it would need."""
    from source_adapter.diffusion.diffusion_formats import (
        DiffusionMotionFormatDetector,
        DiffusionMotionType,
    )
    from source_adapter.diffusion.diffusion_parsers import parse_diffusion_motion

    inspection = AssetInspection(
        path=str(p), name=_slug(p.stem), suffix=p.suffix.lower(),
        source_type="robot_qpos", offline_convertible=False, loadable_qpos=False,
    )
    detection = DiffusionMotionFormatDetector().detect(
        str(p), metadata={"robot": "g1", "joint_order": "gmt_g1_23"}
    )
    if (
        detection.detected_type != DiffusionMotionType.ROBOT_QPOS
        or detection.required_conversion_path != "robot_qpos_normalize"
    ):
        inspection.source_type = "diffusion_generated"
        inspection.notes = (
            f"unknown {p.suffix.lower()}: needs parser/retarget_profile "
            f"(detected={detection.detected_type.value}, "
            f"conversion={detection.required_conversion_path}, "
            f"missing={detection.missing_fields})"
        )
        return inspection
    try:
        canonical = parse_diffusion_motion(str(p), detection=detection, config=None)
        qpos = np.asarray(canonical.qpos, dtype=np.float32)
        qvel = (
            np.asarray(canonical.qvel, dtype=np.float32)
            if canonical.qvel is not None
            else np.zeros((qpos.shape[0], 6 + 23), dtype=np.float32)
        )
    except Exception as exc:  # noqa: BLE001
        inspection.source_type = "diffusion_generated"
        inspection.notes = f"robot_qpos inspection failed: {type(exc).__name__}: {exc}"
        return inspection
    inspection.offline_convertible = True
    _classify_from_qpos(inspection, qpos, qvel, float(canonical.fps), 23, None, str(p))
    return inspection


def _load_pkl(p: Path, motions_root):
    from execution_runtime.gmt_motion_adapter import GmtMotionAdapter
    from source_adapter.qpos.qpos_clip import (
        qpos_from_gmt_motion,
        qvel_from_gmt_motion,
    )

    motion = GmtMotionAdapter(str(motions_root)).load(str(p))
    local = (
        np.asarray(motion.local_body_pos, dtype=np.float32)
        if getattr(motion, "local_body_pos", None) is not None
        else None
    )
    return (qpos_from_gmt_motion(motion), qvel_from_gmt_motion(motion),
            float(motion.fps), int(motion.dof_pos.shape[1]), local)


def _load_openhe_pkl(p: Path):
    import tempfile

    from execution_runtime.gmt_motion_adapter import GMTMotion
    from source_adapter.qpos.openhe_g1_onboardbench import normalize_openhe_clip
    from source_adapter.qpos.qpos_clip import qvel_from_gmt_motion

    with tempfile.TemporaryDirectory() as tmp:
        result = normalize_openhe_clip(p, normalized_root=tmp)
        if result.get("status") != "normalized":
            raise ValueError(result.get("failure_reason") or "OpenHE normalization failed")
        with np.load(result["normalized_path"], allow_pickle=True) as payload:
            qpos = np.asarray(payload["qpos"], dtype=np.float32)
            fps = float(np.asarray(payload["fps"]).reshape(()).item())
    motion = GMTMotion(
        name=p.stem,
        path=str(p),
        fps=fps,
        root_pos=qpos[:, :3],
        root_rot=qpos[:, 3:7],
        dof_pos=qpos[:, 7:],
        local_body_pos=None,
        num_frames=int(qpos.shape[0]),
    )
    return qpos, qvel_from_gmt_motion(motion), fps, 23, None


def _load_lafan_csv(p: Path, motions_root):
    from source_adapter.qpos.lafan1_csv_clip import (
        load_lafan1_g1_csv,
        make_lafan1_skill_from_rows,
    )

    path = p if p.exists() else Path(motions_root) / p
    raw = load_lafan1_g1_csv(path)
    motion = make_lafan1_skill_from_rows(name=p.stem, raw_rows=raw, original_asset=str(path))
    return motion.qpos, motion.qvel, float(motion.fps), int(motion.dof), None


def _classify_from_qpos(inspection, qpos, qvel, fps, dof, local, stem) -> None:
    from source_adapter.segmentation.features import compute_frame_signals
    from source_adapter.segmentation.labeling import label_segment

    inspection.loadable_qpos = True
    inspection.num_frames = int(qpos.shape[0])
    inspection.dof = int(dof)
    inspection.fps_hint = float(fps)

    signals = compute_frame_signals(qpos, qvel, float(fps), local_body_pos=local)
    label = label_segment(signals, 0, inspection.num_frames, stem)
    inspection.coarse_label = label.label
    inspection.coarse_confidence = float(label.confidence)
    skill_type, action_category, recovery_tag = LABEL_TO_TYPE.get(
        label.label, LABEL_TO_TYPE["unknown"]
    )
    inspection.skill_type_guess = skill_type
    inspection.action_category_guess = action_category
    inspection.recovery_tag_guess = recovery_tag
    inspection.kinematics = {
        "mean_planar_speed": round(float(np.mean(signals.planar_speed)), 4),
        "mean_dof_speed": round(float(np.mean(signals.dof_speed)), 4),
        "mean_activity": round(float(np.mean(signals.activity)), 4),
        "height_start": round(float(signals.height[0]), 4),
        "height_end": round(float(signals.height[-1]), 4),
        "source_hint": label.source_hint,
    }
