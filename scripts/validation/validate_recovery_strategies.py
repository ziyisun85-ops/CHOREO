"""Validate the four recovery strategies route correctly (MuJoCo-free)."""
import sys
import types
from pathlib import Path

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.recovery import RecoveryManager


def _event(event_type):
    return types.SimpleNamespace(event_type=event_type)


def _state(height, tilt_quat=(1.0, 0.0, 0.0, 0.0), vel=(0.0, 0.0, 0.0)):
    return types.SimpleNamespace(
        root_pos=np.array([0.0, 0.0, height], dtype=np.float32),
        root_quat=np.array(tilt_quat, dtype=np.float32),
        root_lin_vel=np.array(vel, dtype=np.float32),
    )


def _role(skill_type, recovery_tag, target="stand"):
    role = types.SimpleNamespace(
        skill_type=skill_type, recovery_tag=recovery_tag, target_safe_state=target
    )
    source = types.SimpleNamespace(metadata={})
    return types.SimpleNamespace(role=role, source=source)


class _Adapter:
    _MOTIONS = {
        "stable_stand_bridge": _role("stabilization", "safe_reentry"),
        "get_up_skill": _role("recovery", "get_up"),
    }

    def load_skill(self, name):
        if name not in self._MOTIONS:
            raise KeyError(name)
        return self._MOTIONS[name]


def _manager(**overrides):
    config = {
        "executable": True,
        "trigger_events": ["fall_detected", "low_success_margin", "tilt_exceeded"],
        "preferred_skills": ["stable_stand_bridge"],
        "candidate_roles": {"skill_types": ["stabilization"], "recovery_tag": "safe_reentry"},
        "get_up": {"skills": ["get_up_skill"], "recovery_tag": "get_up", "skill_types": ["recovery"]},
        "state_gate": {"min_root_height": 0.35, "prone_height": 0.30},
        "limits": {"max_attempts_per_segment": 9, "max_attempts_per_sequence": 99},
        "strategies": {"tilt_exceeded": "safe_stop"},
    }
    config.update(overrides)
    return RecoveryManager(config, skill_adapter=_Adapter())


def _one(decisions):
    assert len(decisions) == 1, decisions
    return decisions[0]


def main() -> None:
    # Default-off: log-only regardless of event.
    off = RecoveryManager({"executable": False}, skill_adapter=_Adapter())
    d = _one(off.decide([_event("fall_detected")], "seg", _state(0.7)))
    assert d["execute"] is False and d["action"] == "monitor_only", d

    # stabilize: fall, upright/recoverable -> insert stand re-entry.
    d = _one(_manager().decide([_event("fall_detected")], "seg", _state(0.7)))
    assert d["strategy"] == "stabilize" and d["execute"] is True, d
    assert d["skill"] == "stable_stand_bridge"

    # get_up: fall with collapsed root height -> insert get-up skill.
    d = _one(_manager().decide([_event("fall_detected")], "seg", _state(0.15)))
    assert d["strategy"] == "get_up" and d["execute"] is True, d
    assert d["skill"] == "get_up_skill"

    # get_up degrades to safe_stop when no get-up skill is available.
    mgr = _manager(get_up={"skills": [], "recovery_tag": "get_up", "skill_types": ["recovery"]})
    d = _one(mgr.decide([_event("fall_detected")], "seg", _state(0.15)))
    assert d["strategy"] == "safe_stop" and d["execute"] is False, d

    # replan_remaining_skills: low success margin -> drop + continue, no insertion.
    d = _one(_manager().decide([_event("low_success_margin")], "seg", _state(0.7)))
    assert d["strategy"] == "replan_remaining_skills" and d["execute"] is False, d

    # configured strategy override: tilt_exceeded -> safe_stop.
    d = _one(_manager().decide([_event("tilt_exceeded")], "seg", _state(0.7)))
    assert d["strategy"] == "safe_stop" and d["execute"] is False, d

    print("Recovery strategies validation passed.")


if __name__ == "__main__":
    main()
