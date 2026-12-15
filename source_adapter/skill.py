from dataclasses import asdict, dataclass, field
import functools
import hashlib
import json
import os
from pathlib import Path
from types import MappingProxyType
from typing import Any, Dict, List, Mapping, Optional, Union

import numpy as np
import yaml

from execution_runtime.gmt_motion_adapter import GMTMotion


SCHEMA_VERSION = 1
# v2 assets separate semantic identity (action_id) from concrete asset identity
# (opaque sm_<hash> asset_id) and add motion_profile/quality blocks. v1 assets
# keep loading unchanged.
SCHEMA_VERSION_V2 = 2
SCHEMA_V2_NAME = "skill_asset_v2"
SUPPORTED_SCHEMA_VERSIONS = {SCHEMA_VERSION, SCHEMA_VERSION_V2}
TARGET_SKILL_FPS = 30.0
SOURCE_TYPES = {
    "qpos_clip",
    "rl_rollout",
    "diffusion_generated",
    "style_motion_generated",
    "text_motion_generated",
    "teleop_demo",
    "manual_clip",
    "optimized_motion",
}
SKILL_TYPES = {
    "locomotion",
    "upper_body_gesture",
    "stabilization",
    "recovery",
    "transition",
    "full_body",
}
RECOVERY_TAGS = {"normal", "dynamic", "high_risk", "safe_reentry"}

# Public-release bookkeeping. The public CHOREO release does not redistribute
# motion payloads derived from datasets whose license forbids it (AMASS,
# LAFAN1, the AMASS-retargeted GMT motion library). Such assets ship only
# metadata.yaml plus their validation/tracker/admission evidence, and
# assets/actions/release_manifest.json marks them ``distribution: withheld``
# with the SHA-256 of every withheld file. The manifest is consulted only after
# a payload file is found missing, so every asset whose files are present
# (public assets, regenerated withheld assets, checkouts without a manifest)
# loads exactly as before.
RELEASE_MANIFEST_NAME = "release_manifest.json"
REGENERATE_WITHHELD_SCRIPT = "scripts/tools/regenerate_withheld_assets.py"
REPO_SKILLS_ROOT = Path(__file__).resolve().parents[1] / "assets" / "actions" / "skills"
PathLike = Union[str, os.PathLike]


class WithheldPayloadError(ValueError, FileNotFoundError):
    """A payload file of an asset withheld from the public release is absent.

    Subclasses ``ValueError``, which :func:`load_skill` raises for any missing
    array file, so existing handlers keep working. It is also a
    ``FileNotFoundError`` so callers that classify missing files as resource
    failures (AGENTS.md rule 11) keep doing so. A missing file that the release
    manifest does not list as withheld still raises a plain ``ValueError``.
    """

    def __init__(
        self,
        message: str,
        *,
        asset_id: Optional[str] = None,
        payload_file: Optional[str] = None,
        manifest_path: Optional[str] = None,
        license_basis: Optional[str] = None,
        source_dataset: Optional[str] = None,
    ) -> None:
        super().__init__(message)
        self.asset_id = asset_id
        self.payload_file = payload_file
        self.manifest_path = manifest_path
        self.license_basis = license_basis
        self.source_dataset = source_dataset


def release_manifest_path(skills_root: Optional[PathLike] = None) -> Path:
    """Return where the release manifest describing ``skills_root`` lives.

    The manifest sits beside the library directory, so the repository library
    (the default) maps to ``assets/actions/release_manifest.json``. The file
    may be absent, as in a private checkout.
    """
    root = Path(skills_root) if skills_root is not None else REPO_SKILLS_ROOT
    return root.parent / RELEASE_MANIFEST_NAME


@functools.lru_cache(maxsize=8)
def _parse_release_manifest(
    path: str, mtime_ns: int, size: int
) -> Mapping[str, Mapping[str, Any]]:
    del mtime_ns, size  # part of the cache key only: a rewritten file is re-read
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError(f"{path}: cannot read release manifest: {exc}") from exc
    records = payload.get("assets") if isinstance(payload, dict) else None
    if not isinstance(records, list):
        raise ValueError(f"{path}: release manifest has no 'assets' list")
    return MappingProxyType({
        str(record["asset_id"]): MappingProxyType(dict(record))
        for record in records
        if isinstance(record, dict) and record.get("asset_id")
    })


def _manifest_records_at(path: Path) -> Optional[Mapping[str, Mapping[str, Any]]]:
    try:
        stat = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return _parse_release_manifest(os.path.abspath(path), stat.st_mtime_ns, stat.st_size)


def release_manifest_records(
    skills_root: Optional[PathLike] = None,
) -> Optional[Mapping[str, Mapping[str, Any]]]:
    """Return the release manifest records of ``skills_root`` keyed by asset_id.

    The parse is cached (and refreshed when the file changes). Returns None when
    the checkout has no manifest. Records are read-only.
    """
    return _manifest_records_at(release_manifest_path(skills_root))


def withheld_asset_record(
    asset_id: str, skills_root: Optional[PathLike] = None
) -> Optional[Mapping[str, Any]]:
    """Return the manifest record of ``asset_id`` if the release withholds it."""
    records = release_manifest_records(skills_root)
    record = records.get(str(asset_id)) if records else None
    if record is None or record.get("distribution") != "withheld":
        return None
    return record


def missing_withheld_files(
    asset_id: str, skills_root: Optional[PathLike] = None
) -> List[str]:
    """List the withheld payload files of ``asset_id`` absent under ``skills_root``.

    Empty when the asset is not withheld, when there is no manifest, or when
    every withheld file is present (for example after
    scripts/tools/regenerate_withheld_assets.py restored them).
    """
    record = withheld_asset_record(asset_id, skills_root)
    if record is None:
        return []
    root = Path(skills_root) if skills_root is not None else REPO_SKILLS_ROOT
    entry_dir = root / str(asset_id)
    return sorted(
        rel for rel in dict(record.get("withheld_files") or {})
        if not (entry_dir / rel).exists()
    )


def withheld_payload_absent(asset_id: str, skills_root: Optional[PathLike] = None) -> bool:
    """Return True iff the release withholds ``asset_id`` and a withheld file is absent."""
    record = withheld_asset_record(asset_id, skills_root)
    if record is None:
        return False
    root = Path(skills_root) if skills_root is not None else REPO_SKILLS_ROOT
    entry_dir = root / str(asset_id)
    return any(
        not (entry_dir / rel).exists()
        for rel in dict(record.get("withheld_files") or {})
    )


def _withheld_payload_error(
    entry_dir: Path, rel: str, key: str, metadata_path: Path
) -> Optional[WithheldPayloadError]:
    """Explain a missing array file the release withholds; None for any other file.

    The nearest manifest beside the library is authoritative. If the library
    path has none, the manifest beside the entry's resolved location (a
    symlinked library) is used. Without any manifest, None keeps the old error.
    """
    candidates = [release_manifest_path(entry_dir.parent)]
    try:
        candidates.append(release_manifest_path(entry_dir.resolve().parent))
    except OSError:
        pass
    payload_file = Path(rel).as_posix()
    for manifest_path in candidates:
        try:
            records = _manifest_records_at(manifest_path)
        except ValueError as exc:
            raise ValueError(
                f"{metadata_path}: arrays.{key} missing file {entry_dir / rel}; {exc}"
            ) from exc
        if records is None:
            continue
        record = records.get(entry_dir.name)
        if record is None or record.get("distribution") != "withheld":
            return None
        withheld_files = dict(record.get("withheld_files") or {})
        if withheld_files and payload_file not in withheld_files:
            return None
        source_dataset = record.get("license_basis") or record.get("source_dataset") or "unknown"
        return WithheldPayloadError(
            f"{metadata_path}: arrays.{key} file {payload_file} of asset {entry_dir.name} "
            "is withheld from the public release because the license of its source "
            f"dataset, {source_dataset}, does not permit redistribution; regenerate it "
            f"locally with {REGENERATE_WITHHELD_SCRIPT} (distribution and SHA-256 "
            f"recorded in {manifest_path})",
            asset_id=entry_dir.name,
            payload_file=payload_file,
            manifest_path=str(manifest_path),
            license_basis=record.get("license_basis"),
            source_dataset=record.get("source_dataset"),
        )
    return None


@dataclass
class SkillSource:
    type: str
    original_asset: str
    adapter: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SkillRole:
    skill_type: str
    recovery_tag: str = "normal"
    target_safe_state: Optional[str] = None


@dataclass
class SkillBoundaries:
    default_start_frame: int = 0
    default_end_frame: Optional[int] = None
    entry_window_start: Optional[int] = None
    entry_window_end: Optional[int] = None
    exit_window_start: Optional[int] = None
    exit_window_end: Optional[int] = None
    entry_window_low_confidence: bool = False
    exit_window_low_confidence: bool = False


@dataclass
class SkillTrackingMeta:
    primary_tracker: str = "gmt_g1"
    # Best-fit tracker for *executing* this motion when several trackers are
    # available (forward-looking selection hint). Distinct from primary_tracker,
    # which records the tracker this motion was produced/validated with (what
    # tracker_audit.json certifies). None ⇒ fall back to primary_tracker.
    recommended_tracker: Optional[str] = None
    tracker_spec: str = "configs/trackers/gmt_g1.yaml"
    playability: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SkillRecoveryMeta:
    enabled: bool = False
    recommended_reentry_skill: Optional[str] = None
    notes: str = ""


@dataclass
class Skill:
    """Standard CHOREO phase-1 motion object.

    Stored conventions:
    - `qpos` shape is `(N, 7 + dof)` and stores root position (meters),
      root quaternion in GMT pkl `xyzw` order, then GMT G1 joint positions.
    - `qvel` shape is `(N, 6 + dof)` and stores world root linear velocity,
      root angular velocity, then joint velocity, all derived with the GMT
      runner's window-19 smoothing convention.
    - `local_body_pos` is optional `(N, bodies, 3)` source kinematic data.
    - YAML metadata stores only metadata and relative paths, never array data.
    """

    name: str
    fps: float
    dof: int
    qpos: np.ndarray
    qvel: np.ndarray
    source: SkillSource
    role: SkillRole
    boundaries: SkillBoundaries
    local_body_pos: Optional[np.ndarray] = None
    features: Dict[str, np.ndarray] = field(default_factory=dict)
    semantic_metadata: Dict[str, Any] = field(default_factory=dict)
    tracking: SkillTrackingMeta = field(default_factory=SkillTrackingMeta)
    recovery: SkillRecoveryMeta = field(default_factory=SkillRecoveryMeta)
    tracker_audit: Dict[str, Any] = field(default_factory=dict)
    schema_version: int = SCHEMA_VERSION
    robot: str = "g1"
    root_quat_order: str = "xyzw"
    dof_order: str = "gmt_g1_23"
    units: str = "meters_radians"
    # v2-only identity split: asset_id is the opaque stable id (sm_<hash>) and
    # doubles as the library folder name; action_id is the planner-facing
    # semantic action (None = needs annotation). Ignored for v1 assets.
    asset_id: Optional[str] = None
    action_id: Optional[str] = None
    motion_profile: Dict[str, Any] = field(default_factory=dict)
    quality: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_frames(self) -> int:
        return int(self.qpos.shape[0])

    @property
    def root_pos(self) -> np.ndarray:
        return self.qpos[:, 0:3]

    @property
    def root_rot(self) -> np.ndarray:
        return self.qpos[:, 3:7]

    @property
    def dof_pos(self) -> np.ndarray:
        return self.qpos[:, 7:]

    def to_gmt_motion(self) -> GMTMotion:
        return GMTMotion(
            name=self.name,
            path=f"skill:{self.asset_id or self.name}",
            fps=float(self.fps),
            root_pos=self.root_pos.astype(np.float32).copy(),
            root_rot=self.root_rot.astype(np.float32).copy(),
            dof_pos=self.dof_pos.astype(np.float32).copy(),
            local_body_pos=(
                self.local_body_pos.astype(np.float32).copy()
                if self.local_body_pos is not None
                else None
            ),
            num_frames=self.num_frames,
        )


class SkillLibraryAdapter:
    """GMTMotion-compatible adapter backed by the Skill library.

    The runtime resolves task skills to `SkillSpec.library_entry` and never
    loads legacy qpos/pkl assets directly. Qpos clips remain supported only as
    offline source assets through QposClipAdapter.
    """

    def __init__(self, library_root: str, skill_registry, *, joint_order: str = "gmt_g1_23") -> None:
        self.library_root = library_root
        self.skill_registry = skill_registry
        self.joint_order = joint_order
        self._cache: Dict[str, Skill] = {}
        self._selected: Dict[str, tuple[str, str]] = {}

    def select(self, skill_name: str, asset_id: str, library_root: Optional[str] = None) -> None:
        """Bind one runtime action to the resolver's concrete asset."""
        self._selected[str(skill_name)] = (
            str(asset_id),
            str(library_root or self.library_root),
        )

    def _root_for_skill(self, skill_name: str) -> str:
        if skill_name in self._selected:
            return self._selected[skill_name][1]
        spec = self.skill_registry.get(skill_name)
        return str(getattr(spec, "library_root", None) or self.library_root)

    def entry_for_skill(self, skill_name: str) -> str:
        if skill_name in self._selected:
            return self._selected[skill_name][0]
        spec = self.skill_registry.get(skill_name)
        return str(getattr(spec, "library_entry", "") or skill_name)

    def load_entry(self, library_entry: str, *, library_root: Optional[str] = None) -> Skill:
        root = str(library_root or self.library_root)
        cache_key = f"{root}::{library_entry}"
        if cache_key not in self._cache:
            self._cache[cache_key] = load_skill(root, library_entry, joint_order=self.joint_order)
        return self._cache[cache_key]

    def load_skill(self, skill_name: str) -> Skill:
        return self.load_entry(
            self.entry_for_skill(skill_name),
            library_root=self._root_for_skill(skill_name),
        )

    def load_for_skill(self, skill_name: str) -> GMTMotion:
        return self.load_skill(skill_name).to_gmt_motion()

    def load(self, motion_file: str) -> GMTMotion:
        raise RuntimeError(
            "Skill runtime no longer resolves motions by registry motion_file. "
            "Call load_for_skill(skill_name) instead."
        )

    def motion_source_block(self, skill_name: str) -> Dict[str, Any]:
        spec = self.skill_registry.get(skill_name)
        library_entry = self.entry_for_skill(skill_name)
        motion = self.load_entry(
            library_entry,
            library_root=self._root_for_skill(skill_name),
        )
        block = {
            "type": "skill",
            "action_id": skill_name,
            "asset_id": library_entry,
            "source_type": motion.source.type,
            "source_asset": motion.source.original_asset,
            "joint_order": motion.dof_order,
            "reference_joint_dimension": motion.dof,
            "joint_representation": motion.source.metadata.get("joint_representation"),
            "role": {
                "skill_type": motion.role.skill_type,
                "recovery_tag": motion.role.recovery_tag,
                "target_safe_state": motion.role.target_safe_state,
            },
            "recommended_tracker": (
                motion.tracking.recommended_tracker
                or motion.tracking.primary_tracker
            ),
        }
        if getattr(spec, "source_config", None):
            block["source_config"] = str(spec.source_config)
        return block


def _parse_schema_version(raw: Any, metadata_path: Path) -> int:
    if isinstance(raw, str) and raw.strip() == SCHEMA_V2_NAME:
        return SCHEMA_VERSION_V2
    try:
        version = int(raw)
    except (TypeError, ValueError):
        raise ValueError(
            f"{metadata_path}: unsupported schema_version {raw!r}, "
            f"expected {SCHEMA_VERSION} or '{SCHEMA_V2_NAME}'"
        )
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"{metadata_path}: unsupported schema_version {version}, "
            f"expected one of {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
        )
    return version


def _require(mapping: Dict[str, Any], key: str, metadata_path: Path) -> Any:
    if key not in mapping:
        raise ValueError(f"{metadata_path}: missing required key '{key}'")
    return mapping[key]


def _validate_enum(value: str, allowed, metadata_path: Path, key: str) -> None:
    if value not in allowed:
        raise ValueError(
            f"{metadata_path}: invalid {key} '{value}', expected one of {sorted(allowed)}"
        )


def _array_path(entry_dir: Path, arrays: Dict[str, Any], key: str, metadata_path: Path) -> Path:
    rel = _require(arrays, key, metadata_path)
    if not isinstance(rel, str):
        raise ValueError(f"{metadata_path}: arrays.{key} must be a relative path string")
    path = entry_dir / rel
    if not path.exists():
        withheld = _withheld_payload_error(entry_dir, rel, key, metadata_path)
        if withheld is not None:
            raise withheld
        raise ValueError(f"{metadata_path}: arrays.{key} missing file {path}")
    return path


def _metadata_for_motion(motion: Skill) -> Dict[str, Any]:
    arrays = {
        "qpos": "qpos.npy",
        "qvel": "qvel.npy",
        "features": "features.npz",
        "tracker_audit": "tracker_audit.json",
    }
    if motion.local_body_pos is not None:
        arrays["local_body_pos"] = "local_body_pos.npy"
    is_v2 = int(motion.schema_version) == SCHEMA_VERSION_V2
    identity: Dict[str, Any] = {
        "name": motion.name,
        "robot": motion.robot,
        "fps": float(motion.fps),
        "num_frames": int(motion.num_frames),
        "dof": int(motion.dof),
    }
    if is_v2:
        identity["asset_id"] = motion.asset_id
        identity["action_id"] = motion.action_id
    payload: Dict[str, Any] = {
        "schema_version": SCHEMA_V2_NAME if is_v2 else int(motion.schema_version),
        "identity": identity,
        "source": asdict(motion.source),
        "role": asdict(motion.role),
        "boundaries": asdict(motion.boundaries),
        "semantics": dict(motion.semantic_metadata),
        "tracking": asdict(motion.tracking),
        "recovery": asdict(motion.recovery),
        "trajectory": {
            "root_quat_order": motion.root_quat_order,
            "dof_order": motion.dof_order,
            "units": motion.units,
            "qpos_shape": [int(v) for v in motion.qpos.shape],
            "qvel_shape": [int(v) for v in motion.qvel.shape],
            "local_body_pos_shape": (
                [int(v) for v in motion.local_body_pos.shape]
                if motion.local_body_pos is not None
                else None
            ),
        },
        "arrays": arrays,
    }
    semantic_block = dict(motion.semantic_metadata).get("semantic")
    if isinstance(semantic_block, dict):
        payload["semantic"] = semantic_block
    suggestion_block = dict(motion.semantic_metadata).get("semantic_suggestions")
    if isinstance(suggestion_block, dict):
        payload["semantic_suggestions"] = suggestion_block
    if is_v2:
        payload["motion_profile"] = dict(motion.motion_profile)
        payload["quality"] = dict(motion.quality)
    elif motion.motion_profile or motion.quality:
        # ponytail: keep v1 assets load-compatible while allowing imported
        # onboarding metadata enrichment without forcing an asset-id migration.
        payload["motion_profile"] = dict(motion.motion_profile)
        payload["quality"] = dict(motion.quality)
    return payload


def _stable_asset_id(motion: Skill) -> str:
    qpos = np.ascontiguousarray(np.asarray(motion.qpos, dtype=np.float32))
    digest = hashlib.sha256()
    digest.update(str(motion.source.original_asset or "").encode("utf-8"))
    digest.update(b"\0")
    digest.update(str(motion.name).encode("utf-8"))
    digest.update(b"\0")
    digest.update(str(qpos.shape).encode("utf-8"))
    digest.update(b"\0")
    digest.update(qpos.tobytes())
    return "sm_" + digest.hexdigest()[:12]


def normalize_skill_fps(motion: Skill, target_fps: float = TARGET_SKILL_FPS) -> Skill:
    """Normalize one SkillMotion in place while preserving its endpoints."""
    source_fps = float(motion.fps)
    target_fps = float(target_fps)
    if not np.isfinite(source_fps) or source_fps <= 0.0:
        raise ValueError(f"Skill {motion.name!r} fps must be positive, got {source_fps}")
    if not np.isfinite(target_fps) or target_fps <= 0.0:
        raise ValueError(f"target_fps must be positive, got {target_fps}")
    if abs(source_fps - target_fps) <= 1e-6:
        motion.fps = target_fps
        return motion

    from execution_runtime.motion_timing import _phase_sample
    from execution_runtime.reference_ops import slice_motion_to_reference_frames
    from execution_runtime.tracker.gmt_runner import _ReferenceSampler
    from source_adapter.feature_extraction import populate_skill_features

    source_frames = motion.num_frames
    output_frames = max(
        1,
        int(round((source_frames - 1) * target_fps / source_fps)) + 1,
    )
    reference = slice_motion_to_reference_frames(
        motion.to_gmt_motion(), 0, source_frames
    )
    # ponytail: a single canonical interpolation pass is enough here; endpoint
    # sampling preserves clip extent and is the upgrade point for spline timing.
    source_step = (
        float(source_frames - 1) / float(output_frames - 1)
        if source_frames > 1 and output_frames > 1
        else 0.0
    )
    sampled, _ = _phase_sample(
        reference,
        out_frames=output_frames,
        speed=source_step,
        loop=False,
        net_delta_xy=np.zeros(2, dtype=np.float32),
        output_fps=target_fps,
    )

    motion.qpos = np.concatenate(
        [sampled.root_pos, sampled.root_rot, sampled.dof_pos], axis=1
    ).astype(np.float32)
    if output_frames > 1:
        sampler = _ReferenceSampler(sampled)
        motion.qvel = np.concatenate(
            [sampler.root_vel, sampler.root_ang_vel, sampler.dof_vel], axis=1
        ).astype(np.float32)
    else:
        motion.qvel = np.zeros((1, 6 + motion.dof), dtype=np.float32)
    motion.local_body_pos = (
        sampled.local_body_pos.astype(np.float32)
        if sampled.local_body_pos is not None
        else None
    )

    scale = target_fps / source_fps
    full_trajectory_end = motion.boundaries.default_end_frame == source_frames
    motion.boundaries.default_start_frame = min(
        output_frames - 1,
        max(0, int(round(motion.boundaries.default_start_frame * scale))),
    )
    if motion.boundaries.default_end_frame is not None:
        motion.boundaries.default_end_frame = (
            output_frames if full_trajectory_end else min(
                output_frames,
                max(motion.boundaries.default_start_frame,
                    int(round(motion.boundaries.default_end_frame * scale))),
            )
        )
    motion.fps = target_fps
    motion.source.metadata = dict(motion.source.metadata)
    motion.source.metadata["temporal_normalization"] = {
        "source_fps": source_fps,
        "target_fps": target_fps,
    }
    return populate_skill_features(motion)


def save_skill(motion: Skill, library_root: str) -> Path:
    normalize_skill_fps(motion)
    # Persist profiles derived from the trajectory being written.  Callers may
    # have retimed, cropped, or repaired a deep copy whose cached source
    # profile no longer describes qpos/qvel.
    from source_adapter.motion_profile import populate_motion_profile

    populate_motion_profile(motion)
    motion.asset_id = str(motion.asset_id or _stable_asset_id(motion))
    motion.action_id = str(motion.action_id or motion.name)
    motion.schema_version = SCHEMA_VERSION_V2
    entry_dir = Path(library_root) / motion.asset_id
    _validate_motion_object(motion, entry_dir / "metadata.yaml")
    if entry_dir.exists():
        try:
            existing = load_skill(library_root, motion.asset_id)
        except ValueError as exc:
            raise ValueError(
                f"asset_id conflict for {motion.asset_id}: existing asset cannot be verified: {exc}"
            ) from exc
        conflicts = []
        for field_name in ("qpos", "qvel", "local_body_pos"):
            old = getattr(existing, field_name)
            new = getattr(motion, field_name)
            if (old is None) != (new is None) or (
                old is not None
                and not np.array_equal(
                    np.asarray(old, dtype=np.float32), np.asarray(new, dtype=np.float32)
                )
            ):
                conflicts.append(f"trajectory.{field_name} differs")
        for field_name in ("robot", "root_quat_order", "dof_order", "units"):
            if getattr(existing, field_name) != getattr(motion, field_name):
                conflicts.append(f"trajectory.{field_name} differs")
        for field_name in ("type", "original_asset", "adapter"):
            if getattr(existing.source, field_name) != getattr(motion.source, field_name):
                conflicts.append(f"source.{field_name} differs")
        if conflicts:
            raise ValueError(
                f"asset_id conflict for {motion.asset_id}: " + "; ".join(conflicts)
            )
    else:
        entry_dir.mkdir(parents=True)
        np.save(entry_dir / "qpos.npy", np.asarray(motion.qpos, dtype=np.float32))
        np.save(entry_dir / "qvel.npy", np.asarray(motion.qvel, dtype=np.float32))
        np.savez(entry_dir / "features.npz", **motion.features)
        if motion.local_body_pos is not None:
            np.save(
                entry_dir / "local_body_pos.npy",
                np.asarray(motion.local_body_pos, dtype=np.float32),
            )
    tracker_audit = dict(motion.tracker_audit)
    tracker_audit["identity"] = {
        "asset_id": motion.asset_id,
        "action_id": motion.action_id,
    }
    (entry_dir / "tracker_audit.json").write_text(
        json.dumps(tracker_audit, indent=2), encoding="utf-8"
    )
    metadata = _metadata_for_motion(motion)
    (entry_dir / "metadata.yaml").write_text(
        yaml.safe_dump(metadata, sort_keys=False), encoding="utf-8"
    )
    return entry_dir


def load_skill(library_root: str, name: str, *, joint_order: Optional[str] = None, normalize_fps: bool = True) -> Skill:
    entry_dir = Path(library_root) / name
    metadata_path = entry_dir / "metadata.yaml"
    if not metadata_path.exists():
        raise ValueError(f"{metadata_path}: metadata.yaml does not exist")
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = yaml.safe_load(f)
    if not isinstance(metadata, dict):
        raise ValueError(f"{metadata_path}: metadata must be a mapping")

    schema_version = _parse_schema_version(
        _require(metadata, "schema_version", metadata_path), metadata_path
    )

    identity = _require(metadata, "identity", metadata_path)
    source_raw = _require(metadata, "source", metadata_path)
    role_raw = _require(metadata, "role", metadata_path)
    boundaries_raw = _require(metadata, "boundaries", metadata_path)
    trajectory = _require(metadata, "trajectory", metadata_path)
    arrays = _require(metadata, "arrays", metadata_path)

    if not isinstance(identity, dict):
        raise ValueError(f"{metadata_path}: identity must be a mapping")
    if identity.get("asset_id") and str(identity["asset_id"]) != entry_dir.name:
        raise ValueError(
            f"{metadata_path}: identity.asset_id {identity['asset_id']} must match directory {entry_dir.name}"
        )
    if identity.get("asset_id") and not str(identity.get("action_id") or "").strip():
        raise ValueError(f"{metadata_path}: identity.action_id is required")
    if not isinstance(source_raw, dict):
        raise ValueError(f"{metadata_path}: source must be a mapping")
    if not isinstance(role_raw, dict):
        raise ValueError(f"{metadata_path}: role must be a mapping")
    if not isinstance(boundaries_raw, dict):
        raise ValueError(f"{metadata_path}: boundaries must be a mapping")
    if not isinstance(trajectory, dict):
        raise ValueError(f"{metadata_path}: trajectory must be a mapping")
    if not isinstance(arrays, dict):
        raise ValueError(f"{metadata_path}: arrays must be a mapping")

    source_type = str(_require(source_raw, "type", metadata_path))
    skill_type = str(_require(role_raw, "skill_type", metadata_path))
    recovery_tag = str(role_raw.get("recovery_tag", "normal"))
    _validate_enum(source_type, SOURCE_TYPES, metadata_path, "source.type")
    _validate_enum(skill_type, SKILL_TYPES, metadata_path, "role.skill_type")
    _validate_enum(recovery_tag, RECOVERY_TAGS, metadata_path, "role.recovery_tag")

    qpos = np.load(_array_path(entry_dir, arrays, "qpos", metadata_path)).astype(np.float32)
    qvel = np.load(_array_path(entry_dir, arrays, "qvel", metadata_path)).astype(np.float32)
    features_path = _array_path(entry_dir, arrays, "features", metadata_path)
    features_npz = np.load(features_path)
    features = {key: features_npz[key] for key in features_npz.files}
    tracker_audit_path = _array_path(entry_dir, arrays, "tracker_audit", metadata_path)
    tracker_audit = json.loads(tracker_audit_path.read_text(encoding="utf-8") or "{}")
    audit_identity = dict(tracker_audit.get("identity") or {})
    if audit_identity and (
        str(audit_identity.get("asset_id") or "") != str(identity.get("asset_id") or "")
        or str(audit_identity.get("action_id") or "") != str(identity.get("action_id") or "")
    ):
        raise ValueError(f"{tracker_audit_path}: identity does not match metadata.yaml")

    local_body_pos = None
    if "local_body_pos" in arrays:
        local_body_pos = np.load(
            _array_path(entry_dir, arrays, "local_body_pos", metadata_path)
        ).astype(np.float32)

    dof = int(_require(identity, "dof", metadata_path))
    num_frames = int(_require(identity, "num_frames", metadata_path))
    fps = float(_require(identity, "fps", metadata_path))
    root_quat_order = str(trajectory.get("root_quat_order", "xyzw"))
    dof_order = str(trajectory.get("dof_order", "gmt_g1_23"))
    units = str(trajectory.get("units", "meters_radians"))

    motion = Skill(
        name=str(_require(identity, "name", metadata_path)),
        fps=fps,
        dof=dof,
        qpos=qpos,
        qvel=qvel,
        source=SkillSource(
            type=source_type,
            original_asset=str(_require(source_raw, "original_asset", metadata_path)),
            adapter=str(source_raw.get("adapter", "")),
            metadata=dict(source_raw.get("metadata", {})),
        ),
        role=SkillRole(
            skill_type=skill_type,
            recovery_tag=recovery_tag,
            target_safe_state=role_raw.get("target_safe_state"),
        ),
        boundaries=SkillBoundaries(
            default_start_frame=int(boundaries_raw.get("default_start_frame", 0)),
            default_end_frame=boundaries_raw.get("default_end_frame"),
            entry_window_start=boundaries_raw.get("entry_window_start"),
            entry_window_end=boundaries_raw.get("entry_window_end"),
            exit_window_start=boundaries_raw.get("exit_window_start"),
            exit_window_end=boundaries_raw.get("exit_window_end"),
            entry_window_low_confidence=bool(
                boundaries_raw.get("entry_window_low_confidence", False)
            ),
            exit_window_low_confidence=bool(
                boundaries_raw.get("exit_window_low_confidence", False)
            ),
        ),
        local_body_pos=local_body_pos,
        features=features,
        semantic_metadata=dict(metadata.get("semantics", {})),
        tracking=SkillTrackingMeta(**dict(metadata.get("tracking", {}))),
        recovery=SkillRecoveryMeta(**dict(metadata.get("recovery", {}))),
        tracker_audit=tracker_audit,
        schema_version=schema_version,
        robot=str(identity.get("robot", "g1")),
        root_quat_order=root_quat_order,
        dof_order=dof_order,
        units=units,
        asset_id=(str(identity["asset_id"]) if identity.get("asset_id") else None),
        action_id=(str(identity["action_id"]) if identity.get("action_id") else None),
        motion_profile=dict(metadata.get("motion_profile") or {}),
        quality=dict(metadata.get("quality") or {}),
    )
    _validate_motion_object(motion, metadata_path)
    if joint_order is not None:
        from source_adapter.g1_representation import load_joint_representation
        motion = load_joint_representation(motion, entry_dir, joint_order)
    if normalize_fps:
        normalize_skill_fps(motion)
    _validate_motion_object(motion, metadata_path)
    return motion


def _validate_motion_object(motion: Skill, metadata_path: Path) -> None:
    from execution_runtime.g1_joints import JOINT_ORDERS
    if motion.dof_order not in JOINT_ORDERS or motion.dof != len(JOINT_ORDERS[motion.dof_order]):
        raise ValueError(f"{metadata_path}: G1 joint dimension/order mismatch")
    _validate_enum(motion.source.type, SOURCE_TYPES, metadata_path, "source.type")
    _validate_enum(motion.role.skill_type, SKILL_TYPES, metadata_path, "role.skill_type")
    _validate_enum(motion.role.recovery_tag, RECOVERY_TAGS, metadata_path, "role.recovery_tag")
    if motion.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"{metadata_path}: unsupported schema_version {motion.schema_version}, "
            f"expected one of {sorted(SUPPORTED_SCHEMA_VERSIONS)}"
        )
    if motion.schema_version == SCHEMA_VERSION_V2:
        if not str(motion.asset_id or "").strip():
            raise ValueError(f"{metadata_path}: v2 assets require identity.asset_id")
        if not str(motion.action_id or "").strip():
            raise ValueError(f"{metadata_path}: v2 assets require identity.action_id")
    if motion.root_quat_order != "xyzw":
        raise ValueError(f"{metadata_path}: trajectory.root_quat_order must be 'xyzw'")
    if motion.qpos.ndim != 2:
        raise ValueError(f"{metadata_path}: qpos must be 2-D, got shape {motion.qpos.shape}")
    if motion.qvel.ndim != 2:
        raise ValueError(f"{metadata_path}: qvel must be 2-D, got shape {motion.qvel.shape}")
    if motion.qpos.shape[0] != motion.qvel.shape[0]:
        raise ValueError(f"{metadata_path}: qpos/qvel frame counts must match")
    if motion.qpos.shape[0] == 0:
        raise ValueError(f"{metadata_path}: qpos must contain at least one frame")
    expected_qpos_width = 7 + int(motion.dof)
    expected_qvel_width = 6 + int(motion.dof)
    if motion.qpos.shape[1] != expected_qpos_width:
        raise ValueError(
            f"{metadata_path}: qpos width must be {expected_qpos_width}, got {motion.qpos.shape[1]}"
        )
    if motion.qvel.shape[1] != expected_qvel_width:
        raise ValueError(
            f"{metadata_path}: qvel width must be {expected_qvel_width}, got {motion.qvel.shape[1]}"
        )
    if motion.local_body_pos is not None:
        if motion.local_body_pos.ndim != 3 or motion.local_body_pos.shape[0] != motion.qpos.shape[0]:
            raise ValueError(
                f"{metadata_path}: local_body_pos must have shape (N, bodies, 3), got {motion.local_body_pos.shape}"
            )
        if motion.local_body_pos.shape[2] != 3:
            raise ValueError(
                f"{metadata_path}: local_body_pos last dimension must be 3, got {motion.local_body_pos.shape}"
            )
    if motion.boundaries.default_start_frame < 0:
        raise ValueError(f"{metadata_path}: boundaries.default_start_frame must be >= 0")
    if motion.boundaries.default_end_frame is not None:
        motion.boundaries.default_end_frame = int(motion.boundaries.default_end_frame)
        if motion.boundaries.default_end_frame < motion.boundaries.default_start_frame:
            raise ValueError(
                f"{metadata_path}: boundaries.default_end_frame must be >= default_start_frame"
            )
        if motion.boundaries.default_end_frame > motion.num_frames:
            raise ValueError(
                f"{metadata_path}: boundaries.default_end_frame exceeds num_frames"
            )
