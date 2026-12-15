"""Validate resolution plus transition, monitor, recovery, and Tracker contracts."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

import numpy as np

from execution_runtime.skill_resolver import SkillResolver
from execution_runtime.orchestrator import HarnessOrchestrator, _short_path_id
from execution_runtime.robot_state import ReferenceFrames
from execution_runtime.trajectory_generation import prepare_skill_source
from source_adapter.skill import WithheldPayloadError, withheld_payload_absent
from task_plan.skill_registry import SkillRegistry

# Public stand-ins for probe actions whose motion payload the public release
# withholds (assets/actions/release_manifest.json). Each takes the same
# resolver branch as the action it replaces: a plain skill action and an alias.
PUBLIC_PROBE_ACTIONS = {
    "walk_forward": "falcon_g1_backward",
    "kick_recover_to_stand": "diffusion_wave_right_hand",
}
WITHHELD_ERROR = f"{WithheldPayloadError.__module__}.{WithheldPayloadError.__qualname__}"


def _probe_action(registry: SkillRegistry, resolver: SkillResolver, action_id: str) -> str:
    """Return action_id, or its public stand-in when withheld payloads block resolving it.

    The resolver skips candidates it cannot load, so a probe action stays as is
    whenever one of its assets loads (for example after regeneration). Any other
    resolution failure keeps the action and fails the assertions below.
    """
    if resolver.resolve_skill(registry, action_id).status == "available":
        return action_id
    withheld = [
        str(source["asset_id"])
        for source in registry.get(action_id).source_candidates()
        if str(source.get("source_type") or "skill") == "skill"
        and source.get("asset_id")
        and withheld_payload_absent(
            str(source["asset_id"]), source.get("skills_root") or resolver.skills_root
        )
    ]
    if not withheld:
        return action_id
    substitute = PUBLIC_PROBE_ACTIONS[action_id]
    assert bool(registry.get(substitute).alias_of) == bool(registry.get(action_id).alias_of)
    shown = ", ".join(withheld[:5])
    if len(withheld) > 5:
        shown += f" and {len(withheld) - 5} more"
    print(
        f"Execution Runtime validation: probe {action_id} uses public action {substitute}; "
        f"the motion payload of {shown} is withheld from the public release "
        "(see assets/actions/release_manifest.json)"
    )
    return substitute


def _run_focused_validator(validator: str) -> bool:
    """Run one focused validator; return False if it stopped on a withheld payload."""
    command = [sys.executable, str(Path("scripts/validation") / validator)]
    completed = subprocess.run(
        command, cwd=Path.cwd(), stderr=subprocess.PIPE, text=True, errors="replace"
    )
    sys.stderr.write(completed.stderr)
    if completed.returncode == 0:
        return True
    lines = [line for line in completed.stderr.splitlines() if line.strip()]
    if lines and lines[-1].startswith(WITHHELD_ERROR + ": "):
        print(
            f"Execution Runtime validation: skipped scripts/validation/{validator}; it stopped "
            "on a motion payload withheld from the public release, so its remaining checks "
            f"did not run ({lines[-1][len(WITHHELD_ERROR) + 2:]})"
        )
        return False
    raise subprocess.CalledProcessError(completed.returncode, command, stderr=completed.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", action="store_true", help="also run real GMT and online RL checks")
    args = parser.parse_args()
    short_id = _short_path_id("trial", "task/" + "very-long-name-" * 30)
    assert short_id == _short_path_id("trial", "task/" + "very-long-name-" * 30)
    assert len(short_id) == 22 and "/" not in short_id

    class PreviewProbe:
        def __init__(self) -> None:
            self.future_reference = "unset"

        def track(self, reference, **kwargs):
            del reference
            self.future_reference = kwargs.get("future_reference")
            return None

    def frames(count: int) -> ReferenceFrames:
        return ReferenceFrames(
            fps=30.0,
            root_pos=np.zeros((count, 3), dtype=np.float32),
            root_rot=np.tile(
                np.asarray([[0.0, 0.0, 0.0, 1.0]], dtype=np.float32),
                (count, 1),
            ),
            dof_pos=np.zeros((count, 29), dtype=np.float32),
        )

    probe = PreviewProbe()
    orchestrator = object.__new__(HarnessOrchestrator)
    orchestrator.tracker_adapter = probe
    orchestrator._track_segment(frames(2), frames(1), {})
    assert probe.future_reference is None
    orchestrator._track_segment(frames(2), frames(2), {})
    assert probe.future_reference is not None

    registry = SkillRegistry.from_yaml("configs/skills.yaml")
    resolver = SkillResolver()
    static_action = _probe_action(registry, resolver, "walk_forward")
    static = resolver.resolve_skill(registry, static_action)
    assert static.status == "available"
    assert static.action_id == static_action and static.asset_id
    alias = resolver.resolve_skill(
        registry, _probe_action(registry, resolver, "kick_recover_to_stand")
    )
    assert alias.status == "available" and alias.asset_id
    rl = resolver.resolve_skill(registry, "rl_walk_forward")
    assert (
        rl.status == "available"
        and rl.source_type == "skill"
        and rl.asset_id == "sm_fa2ad6ccab45"
        and any(candidate["source_type"] == "rl" for candidate in rl.candidates)
    )
    prepared = prepare_skill_source(
        repo_root=Path.cwd(),
        skill_name=static.action_id,
        source_type=static.source_type,
        source_config=static.source_config,
        library_entry=static.asset_id or static.action_id,
        library_root="assets/actions/skills",
        runtime_output_root=None,
        generation_label="validation",
    )
    assert prepared.generation == {"strategy": "identity", "generated": False}
    validators = [
        "validate_transition_planner.py",
        "validate_execution_monitor.py",
        "validate_recovery_strategies.py",
        "validate_transition_recovery_closed_loop.py",
    ]
    if args.real:
        validators += [
            "validate_tracker_adapter_parity.py",
            "validate_runtime_rl_trajectory_generation.py",
            "validate_runtime_rl_missing_assets.py",
        ]
    skipped = [validator for validator in validators if not _run_focused_validator(validator)]
    if skipped:
        print(
            f"Execution Runtime validation passed; {len(skipped)} of {len(validators)} focused "
            "validators skipped because they need motion payloads withheld from the public "
            f"release: {', '.join(skipped)}"
        )
    else:
        print("Execution Runtime validation passed")


if __name__ == "__main__":
    main()
