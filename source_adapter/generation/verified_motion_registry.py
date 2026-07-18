"""Opt-in runtime selection of benchmark-verified motion candidates."""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any, Dict, Optional

import yaml

from source_adapter.skill import load_skill, save_skill


_RANGE_RE = re.compile(r"\[(?P<start>\d+)\s*,\s*(?P<end>\d+)\)")


def _resolve_path(base: Path, value: str, default: Optional[Path] = None) -> Path:
    raw = str(value or "").strip()
    if not raw:
        if default is None:
            raise ValueError("path is required")
        return default
    path = Path(raw)
    if path.is_absolute():
        return path
    if (Path.cwd() / path).exists():
        return Path.cwd() / path
    return (base / path).resolve()


def _parse_frame_range(value: str) -> tuple[int, int]:
    match = _RANGE_RE.fullmatch(str(value or "").strip())
    if not match:
        raise ValueError(f"invalid verified frame range: {value!r}")
    start = int(match.group("start"))
    end = int(match.group("end"))
    if end < start:
        raise ValueError(f"invalid verified frame range: {value!r}")
    return start, end


@dataclass(frozen=True)
class VerifiedMotionRegistryRule:
    match_action_id: str
    registry_action_id: Optional[str] = None
    enabled: bool = True


@dataclass(frozen=True)
class VerifiedMotionSelection:
    action_id: str
    asset_id: str
    candidate_status: str
    artifact_path: str
    original_benchmark_artifact: str
    selected_frame_start: int
    selected_frame_end: int
    registry_version: str
    raw_motion_hash: str
    prompt: str
    seed: int
    gmr_revision: str
    retarget_profile: str
    tracker_status: str
    resolved_adapter: str
    resolved_adapter_class: str
    resolved_adapter_module: str
    retarget_backend: str
    source_config: str
    planner_eligible: bool = False
    transition_status: str = ""

    def selected_end_exceeds(self, frames: int) -> bool:
        return int(self.selected_frame_end) > int(frames)

    def to_provenance(self, *, materialized_artifact_path: str) -> Dict[str, Any]:
        return {
            "selection_source": "verified_motion_registry",
            "registry_version": self.registry_version,
            "action_id": self.action_id,
            "asset_id": self.asset_id,
            "candidate_status": self.candidate_status,
            "artifact_path": materialized_artifact_path,
            "selected_frame_start": self.selected_frame_start,
            "selected_frame_end": self.selected_frame_end,
            "original_benchmark_artifact": self.original_benchmark_artifact,
            "raw_motion_hash": self.raw_motion_hash,
            "prompt": self.prompt,
            "seed": int(self.seed),
            "gmr_revision": self.gmr_revision,
            "retarget_profile": self.retarget_profile,
            "tracker_status": self.tracker_status,
            "resolved_adapter": self.resolved_adapter,
            "resolved_adapter_class": self.resolved_adapter_class,
            "resolved_adapter_module": self.resolved_adapter_module,
            "retarget_backend": self.retarget_backend,
            "source_config": self.source_config,
            "planner_eligible": bool(self.planner_eligible),
            "transition_status": self.transition_status,
        }


class VerifiedMotionRegistry:
    def __init__(
        self,
        *,
        config_path: str | Path = "configs/harness.yaml",
    ) -> None:
        self.config_path = Path(config_path)
        raw = self._load_config()
        self.enabled = bool(raw.get("enabled", False))
        self.registry_path = _resolve_path(
            self.config_path.parent,
            str(raw.get("registry_path", "")),
            default=Path.cwd()
            / "outputs"
            / "benchmarks"
            / "g1_motion_capability_v1"
            / "verified_motion_candidate_registry_v1.json",
        )
        self.rules = [
            VerifiedMotionRegistryRule(
                match_action_id=str(item.get("match_action_id", "") or "").strip(),
                registry_action_id=(
                    str(item.get("registry_action_id", "") or "").strip() or None
                ),
                enabled=bool(item.get("enabled", True)),
            )
            for item in (raw.get("action_rules") or [])
            if str(item.get("match_action_id", "") or "").strip()
        ]
        self.planner_eligible_only = bool(raw.get("planner_eligible_only", False))
        self.registry_version = ""
        self._candidates_by_action: Dict[str, list[Dict[str, Any]]] = {}
        self._benchmark_status_by_action: Dict[str, str] = {}
        if self.enabled:
            self._load_registry()

    def _load_config(self) -> Dict[str, Any]:
        if not self.config_path.exists():
            return {}
        data = yaml.safe_load(self.config_path.read_text(encoding="utf-8")) or {}
        if not isinstance(data, dict):
            return {}
        block = data.get("verified_motion_registry") or {}
        return block if isinstance(block, dict) else {}

    def _load_registry(self) -> None:
        if not self.registry_path.exists():
            raise ValueError(f"verified motion registry not found: {self.registry_path}")
        payload = json.loads(self.registry_path.read_text(encoding="utf-8-sig"))
        if not isinstance(payload, dict):
            raise ValueError(f"{self.registry_path}: registry payload must be an object")
        self.registry_version = str(payload.get("registry_version", "") or "")
        for key, status in (
            ("full_clip_candidates", "full_clip_pass"),
            ("verified_subclip_candidates", "verified_subclip_pass"),
        ):
            for item in payload.get(key) or []:
                if not isinstance(item, dict):
                    continue
                action_id = str(item.get("action_id", "") or "").strip()
                if not action_id:
                    continue
                merged = dict(item)
                merged["candidate_status"] = status
                self._candidates_by_action.setdefault(action_id, []).append(merged)
        benchmark_path_raw = str(payload.get("source_benchmark", "") or "").strip()
        if benchmark_path_raw:
            benchmark_path = _resolve_path(self.registry_path.parent, benchmark_path_raw)
            if benchmark_path.exists():
                results = json.loads(benchmark_path.read_text(encoding="utf-8-sig"))
                if isinstance(results, list):
                    for row in results:
                        if isinstance(row, dict):
                            action_id = str(row.get("action_id", "") or "").strip()
                            status = str(row.get("status", "") or "").strip()
                            if action_id and status:
                                self._benchmark_status_by_action[action_id] = status

    @staticmethod
    def _request_action_id(request_or_action_id: Any) -> str:
        if isinstance(request_or_action_id, str):
            return str(request_or_action_id).strip()
        return str(getattr(request_or_action_id, "canonical_skill", "") or "").strip()

    @staticmethod
    def _candidate_sort_key(candidate: Dict[str, Any]) -> tuple[int, int, int, int, str]:
        transition_status = str(candidate.get("transition_status", "") or "").strip().lower()
        return (
            0 if bool(candidate.get("default_candidate", False)) else 1,
            0 if bool(candidate.get("planner_eligible", False)) else 1,
            0 if transition_status in {"verified", "validated"} else 1,
            0 if str(candidate.get("candidate_status", "") or "") == "full_clip_pass" else 1,
            str(candidate.get("asset_id", "") or candidate.get("artifact_path", "")),
        )

    def resolve_candidates(self, request_or_action_id: Any) -> list[VerifiedMotionSelection]:
        if not self.enabled:
            return []
        action_id = self._request_action_id(request_or_action_id)
        if not action_id:
            return []
        rule = next((item for item in self.rules if item.match_action_id == action_id), None)
        if rule is not None and not rule.enabled:
            return []
        lookup_action = rule.registry_action_id if rule and rule.registry_action_id else action_id
        selections: list[VerifiedMotionSelection] = []
        for candidate in sorted(
            self._candidates_by_action.get(lookup_action, []),
            key=self._candidate_sort_key,
        ):
            if self.planner_eligible_only and not bool(candidate.get("planner_eligible", False)):
                continue
            start, end = _parse_frame_range(str(candidate.get("verified_frame_range", "") or ""))
            selections.append(
                VerifiedMotionSelection(
                    action_id=lookup_action,
                    asset_id=str(candidate.get("asset_id", "") or Path(str(candidate.get("artifact_path", "") or "")).name),
                    candidate_status=str(candidate.get("candidate_status", "") or ""),
                    artifact_path=str(candidate.get("artifact_path", "") or ""),
                    original_benchmark_artifact=str(candidate.get("artifact_path", "") or ""),
                    selected_frame_start=start,
                    selected_frame_end=end,
                    registry_version=self.registry_version,
                    raw_motion_hash=str(candidate.get("raw_motion_hash", "") or ""),
                    prompt=str(candidate.get("prompt", "") or ""),
                    seed=int(candidate.get("seed", 0) or 0),
                    gmr_revision=str(candidate.get("gmr_revision", "") or ""),
                    retarget_profile=str(candidate.get("retarget_profile", "") or ""),
                    tracker_status=str(candidate.get("audit_status", "") or ""),
                    resolved_adapter=str(candidate.get("resolved_adapter", "") or ""),
                    resolved_adapter_class=str(candidate.get("resolved_adapter_class", "") or ""),
                    resolved_adapter_module=str(candidate.get("resolved_adapter_module", "") or ""),
                    retarget_backend=str(candidate.get("retarget_backend", "") or ""),
                    source_config=str(candidate.get("source_config", "") or ""),
                    planner_eligible=bool(candidate.get("planner_eligible", False)),
                    transition_status=str(candidate.get("transition_status", "") or ""),
                )
            )
        return selections

    def resolve(self, request_or_action_id: Any) -> Optional[VerifiedMotionSelection]:
        candidates = self.resolve_candidates(request_or_action_id)
        return candidates[0] if candidates else None

    def benchmark_status(self, action_id: str) -> Optional[str]:
        return self._benchmark_status_by_action.get(str(action_id or "").strip())

    def materialize(
        self,
        selection: VerifiedMotionSelection,
        *,
        candidate_dir: str | Path,
        requested_skill_name: str,
    ) -> Path:
        artifact = Path(selection.artifact_path)
        if not artifact.exists():
            raise ValueError(f"benchmark artifact missing: {artifact}")
        motion = load_skill(str(artifact.parent), artifact.name)
        motion = self._apply_verified_subclip(selection, motion)
        motion.name = str(requested_skill_name or selection.action_id)
        output_path = Path(candidate_dir) / motion.name
        provenance = selection.to_provenance(materialized_artifact_path=str(output_path))
        metadata = dict(motion.source.metadata or {})
        metadata.update(
            {
                "selection_source": "verified_motion_registry",
                "registry_version": selection.registry_version,
                "runtime_selection": provenance,
            }
        )
        motion.source.metadata = metadata
        motion.semantic_metadata = {
            **dict(motion.semantic_metadata or {}),
            "runtime_selection": provenance,
        }
        motion.source.original_asset = selection.original_benchmark_artifact
        saved = save_skill(motion, str(candidate_dir))
        (Path(candidate_dir) / "selection_provenance.json").write_text(
            json.dumps(provenance, indent=2), encoding="utf-8"
        )
        return saved

    def _apply_verified_subclip(self, selection: VerifiedMotionSelection, motion):
        if selection.candidate_status != "verified_subclip_pass":
            return motion
        source_window = (
            dict(motion.source.metadata or {}).get("source_frame_window")
            if isinstance(motion.source.metadata, dict)
            else None
        )
        if isinstance(source_window, dict):
            start = source_window.get("start_frame")
            end = source_window.get("end_frame")
            if start == selection.selected_frame_start and end == selection.selected_frame_end:
                return motion
        if selection.selected_end_exceeds(motion.num_frames):
            return motion
        start = int(selection.selected_frame_start)
        end = int(selection.selected_frame_end)
        original_frames = int(motion.num_frames)
        # ponytail: fallback slices output frames only when the benchmark artifact
        # is not already a dedicated verified subclip; if source->output frame
        # mapping ever matters here, materialize from an explicit cropped artifact.
        motion.qpos = motion.qpos[start:end].copy()
        motion.qvel = motion.qvel[start:end].copy()
        if motion.local_body_pos is not None:
            motion.local_body_pos = motion.local_body_pos[start:end].copy()
        sliced = {}
        for key, value in dict(motion.features or {}).items():
            if getattr(value, "shape", ()) and value.shape[0] == original_frames:
                sliced[key] = value[start:end].copy()
            else:
                sliced[key] = value
        motion.features = sliced
        motion.boundaries.default_start_frame = 0
        motion.boundaries.default_end_frame = int(motion.qpos.shape[0])
        motion.boundaries.entry_window_start = 0
        motion.boundaries.entry_window_end = min(10, int(motion.qpos.shape[0]))
        motion.boundaries.exit_window_start = max(
            0,
            int(motion.qpos.shape[0]) - 10,
        )
        motion.boundaries.exit_window_end = int(motion.qpos.shape[0])
        return motion
