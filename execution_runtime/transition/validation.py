from __future__ import annotations

import json
import math
from typing import Dict, Iterable, Optional


REQUIRED_TRANSITION_FIELDS = (
    "selected_exit_frame",
    "selected_entry_frame",
    "route",
    "preflight",
)


def build_diagnostic(code: str, message: str, **fields) -> dict:
    payload = {"code": str(code), "message": str(message)}
    payload.update(fields)
    return payload


def reference_frame_count(reference_frames) -> int:
    return int(getattr(reference_frames.root_pos, "shape", [0])[0] or 0)


def compiled_item_frame_count(item) -> int:
    return int(item.end_frame_exclusive) - int(item.start_frame)


def validate_reference_frames(reference_frames, *, segment_id: str, skill: Optional[str], kind: str) -> list[dict]:
    frame_count = reference_frame_count(reference_frames)
    if frame_count >= 2:
        return []
    return [
        build_diagnostic(
            "non_executable_segment",
            "reference segment must contain at least two frames",
            segment_id=segment_id,
            skill=skill,
            kind=kind,
            actual_frame_count=frame_count,
        )
    ]


def validate_compiled_item(item, *, motion_num_frames: int) -> list[dict]:
    diagnostics: list[dict] = []
    if getattr(item, "status", "ready") not in {"ready", "generated"}:
        return diagnostics

    source_start = int(item.source_start_frame)
    source_end = int(item.source_end_frame_exclusive)
    active_frame_count = compiled_item_frame_count(item)
    kind = str(item.kind)
    skill = str(item.skill)

    if source_start < 0 or source_start >= int(motion_num_frames):
        diagnostics.append(
            build_diagnostic(
                "invalid_entry",
                "compiled entry frame must be inside the source clip",
                skill=skill,
                kind=kind,
                source_start_frame=source_start,
                motion_num_frames=int(motion_num_frames),
            )
        )
    if source_end <= source_start or source_end > int(motion_num_frames):
        diagnostics.append(
            build_diagnostic(
                "invalid_slice",
                "compiled source slice must be non-empty and within the source clip",
                skill=skill,
                kind=kind,
                source_start_frame=source_start,
                source_end_frame_exclusive=source_end,
                motion_num_frames=int(motion_num_frames),
            )
        )
    if active_frame_count < 2:
        diagnostics.append(
            build_diagnostic(
                "non_executable_segment",
                "compiled executable segment must contain at least two active reference frames",
                skill=skill,
                kind=kind,
                active_frame_count=active_frame_count,
                source_start_frame=source_start,
                source_end_frame_exclusive=source_end,
            )
        )

    duration_seconds = getattr(item, "duration_seconds", None)
    if duration_seconds is not None:
        frame_count = float(duration_seconds) * float(item.reference_fps)
        nearest_frame = round(frame_count)
        # A duration serialized as N / fps can round just above integer N.
        expected_frame_count = max(1, int(
            nearest_frame if math.isclose(frame_count, nearest_frame, rel_tol=1e-12, abs_tol=1e-12)
            else math.ceil(frame_count)
        ))
        if active_frame_count != expected_frame_count:
            diagnostics.append(
                build_diagnostic(
                    "invalid_duration_range",
                    "duration_seconds must compile into a reference-frame range consistent with reference_fps",
                    skill=skill,
                    kind=kind,
                    duration_seconds=float(duration_seconds),
                    reference_fps=float(item.reference_fps),
                    active_frame_count=active_frame_count,
                    expected_frame_count=expected_frame_count,
                )
            )
    return diagnostics


def validate_compiled_bundle(
    sequence_items: Iterable,
    transitions: Iterable[Dict[str, object]],
    *,
    motion_num_frames_by_skill: Dict[str, int],
) -> list[dict]:
    diagnostics: list[dict] = []
    sequence_items = list(sequence_items)
    executable_by_skill = {
        item.skill: item
        for item in sequence_items
        if getattr(item, "status", "ready") in {"ready", "generated"} and str(getattr(item, "kind", "skill")) != "bridge"
    }
    bridge_by_pair = {
        (item.bridge_for["from_skill"], item.bridge_for["to_skill"]): item
        for item in sequence_items
        if getattr(item, "bridge_for", None)
    }

    for item in sequence_items:
        motion_num_frames = motion_num_frames_by_skill.get(str(item.skill))
        if motion_num_frames is None:
            diagnostics.append(
                build_diagnostic(
                    "missing_motion_asset",
                    "compiled sequence item does not resolve to a motion asset",
                    skill=str(item.skill),
                    kind=str(item.kind),
                )
            )
            continue
        diagnostics.extend(validate_compiled_item(item, motion_num_frames=motion_num_frames))

    for transition in transitions:
        source_skill = str(transition.get("source_skill"))
        target_skill = str(transition.get("target_skill"))
        route = dict(transition.get("route") or {})
        preflight = dict(transition.get("preflight") or {})
        route_kind = str(route.get("kind") or "")
        source_item = executable_by_skill.get(source_skill)
        target_item = executable_by_skill.get(target_skill)

        for field in REQUIRED_TRANSITION_FIELDS:
            if field not in transition:
                diagnostics.append(
                    build_diagnostic(
                        "invalid_transition_field",
                        "compiled transition is missing a required field",
                        source_skill=source_skill,
                        target_skill=target_skill,
                        field=field,
                    )
                )
        if not route:
            diagnostics.append(
                build_diagnostic(
                    "invalid_transition_field",
                    "compiled transition route must not be empty",
                    source_skill=source_skill,
                    target_skill=target_skill,
                    field="route",
                )
            )
        if not preflight:
            diagnostics.append(
                build_diagnostic(
                    "invalid_transition_field",
                    "compiled transition preflight must not be empty",
                    source_skill=source_skill,
                    target_skill=target_skill,
                    field="preflight",
                )
            )

        if source_item is not None and route_kind != "transition_rejected":
            selected_exit = int(transition.get("selected_exit_frame", -1))
            source_active = compiled_item_frame_count(source_item)
            if selected_exit < 0 or selected_exit >= source_active:
                diagnostics.append(
                    build_diagnostic(
                        "invalid_slice",
                        "selected_exit_frame must be inside the compiled source segment",
                        source_skill=source_skill,
                        target_skill=target_skill,
                        selected_exit_frame=selected_exit,
                        source_active_frame_count=source_active,
                    )
                )
        if target_item is not None and route_kind != "transition_rejected":
            selected_entry = int(transition.get("selected_entry_frame", -1))
            target_active = compiled_item_frame_count(target_item)
            if selected_entry < 0 or selected_entry >= target_active:
                diagnostics.append(
                    build_diagnostic(
                        "invalid_entry",
                        "selected_entry_frame must be inside the compiled target segment",
                        source_skill=source_skill,
                        target_skill=target_skill,
                        selected_entry_frame=selected_entry,
                        target_active_frame_count=target_active,
                    )
                )

        if route_kind == "library_bridge":
            bridge_item = bridge_by_pair.get((source_skill, target_skill))
            if bridge_item is None or str(bridge_item.skill) != str(route.get("bridge_skill")):
                diagnostics.append(
                    build_diagnostic(
                        "missing_bridge_segment",
                        "compiled bridge route must materialize as an explicit bridge item in sequence.yaml",
                        source_skill=source_skill,
                        target_skill=target_skill,
                        bridge_skill=str(route.get("bridge_skill")),
                    )
                )
        if route_kind == "transition_rejected" and bool(preflight.get("accepted")):
            diagnostics.append(
                build_diagnostic(
                    "invalid_transition_field",
                    "transition_rejected must carry a rejected preflight",
                    source_skill=source_skill,
                    target_skill=target_skill,
                    field="preflight.accepted",
                )
            )

    return diagnostics


def raise_bundle_validation_error(diagnostics: list[dict]) -> None:
    if not diagnostics:
        return
    raise ValueError(
        "compiled transition validation failed: "
        + json.dumps(diagnostics, ensure_ascii=False, sort_keys=True)
    )
