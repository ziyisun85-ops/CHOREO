"""N7 validation: executable rule-based recovery manager design.

Checks the conservative gating rules without any runtime insertion:
  1. configs/harness.yaml recovery block parses; executable defaults to true.
  2. Log-only behavior is still available when executable is overridden off.
  3. execute=true requires a safe recovery Skill + compatible state.
  4. Non-trigger events stay monitor_only.
  5. Incompatible robot states are rejected with per-check diagnostics.
  6. Placeholder and wrong-role entries are never selected.
  7. Per-segment and per-sequence attempt caps prevent recovery loops.
  8. The orchestrator does not consume decide() yet (no insertion until N8).
"""
import sys
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from execution_runtime.monitor import ExecutionEvent
from execution_runtime.recovery import RecoveryManager
from execution_runtime.robot_state import RobotState
from source_adapter.skill import SkillLibraryAdapter
from source_adapter.rl.rl_policy_rollout import (
    RLRolloutSourceConfig,
    RLPolicyRolloutAdapter,
    make_placeholder_recording,
)
from task_plan.skill_registry import SkillRegistry


def fall_event(segment_id="skill_002_test"):
    return ExecutionEvent(
        event_type="fall_detected", severity="error",
        segment_id=segment_id, message="runner reported a fall",
    )


def warning_event(segment_id="skill_002_test"):
    return ExecutionEvent(
        event_type="low_success_margin", severity="warning",
        segment_id=segment_id, message="margin warning",
        metric="success_margin", value=0.28, threshold=0.30,
    )


def stand_state() -> RobotState:
    return RobotState(
        root_pos=np.array([0.0, 0.0, 0.78], dtype=np.float32),
        root_quat=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),  # wxyz identity
        dof_pos=np.zeros(23, dtype=np.float32),
        root_lin_vel=np.zeros(3, dtype=np.float32),
        root_ang_vel=np.zeros(3, dtype=np.float32),
        dof_vel=np.zeros(23, dtype=np.float32),
    )


def tilted_state() -> RobotState:
    state = stand_state()
    # ~1.2 rad pitch (wxyz for rotation about y)
    state.root_quat = np.array([0.8253, 0.0, 0.5646, 0.0], dtype=np.float32)
    return state


class StubAdapter:
    """Skill adapter stub serving pre-built motions by name."""

    def __init__(self, motions):
        self.motions = motions
        self.skill_registry = SkillRegistry({})

    def load_skill(self, name):
        if name not in self.motions:
            raise KeyError(name)
        return self.motions[name]


def main() -> int:
    harness = yaml.safe_load((REPO_ROOT / "configs" / "harness.yaml").read_text(encoding="utf-8"))
    recovery_config = (harness.get("execution_monitor") or {}).get("recovery") or {}
    assert recovery_config.get("executable") is True, (
        "harness.yaml must enable executable recovery for the closed-loop path"
    )
    assert "fall_detected" in (recovery_config.get("trigger_events") or [])
    assert "foot_contact_mismatch" in (recovery_config.get("trigger_events") or [])
    assert recovery_config.get("limits", {}).get("max_attempts_per_segment") == 1
    assert recovery_config.get("limits", {}).get("max_attempts_per_sequence") == 2
    print("harness recovery config OK (executable=true + expanded trigger set)")

    registry = SkillRegistry.from_yaml(str(REPO_ROOT / "configs" / "skills.yaml"))
    library_adapter = SkillLibraryAdapter(
        str(REPO_ROOT / "assets/actions/skills"), registry
    )

    # 2. log-only preservation
    disabled_config = dict(recovery_config)
    disabled_config["executable"] = False
    manager = RecoveryManager(disabled_config, skill_adapter=library_adapter)
    recs = manager.recommend([fall_event(), warning_event()])
    assert all(r["execute"] is False for r in recs)
    assert recs[0]["action"] == "recommend_reentry"
    decisions = manager.decide([fall_event()], "seg_a", stand_state())
    assert decisions[0]["execute"] is False
    assert "disabled" in decisions[0]["reason"]
    print("log-only override preserved OK")

    enabled_config = dict(recovery_config)
    enabled_config["executable"] = True

    # 3. full gate pass with the real library
    manager = RecoveryManager(enabled_config, skill_adapter=library_adapter)
    decisions = manager.decide([fall_event()], "seg_a", stand_state())
    d = decisions[0]
    assert d["execute"] is True, d
    assert d["action"] == "insert_recovery_segment"
    assert d["skill"] == "rl_stabilize_stand", d["skill"]
    assert d["target_safe_state"] == "stand_ready"
    assert d["rematch_next_skill"] is True
    assert all(g["passed"] for g in d["gates"].values())
    print(f"executable gate pass OK (selected {d['skill']})")

    # 4. non-trigger events stay monitor_only even when executable
    decisions = manager.decide([warning_event()], "seg_a", stand_state())
    assert decisions[0]["execute"] is False
    assert decisions[0]["action"] == "monitor_only"
    print("trigger filtering OK")

    # 5. incompatible state rejected
    manager = RecoveryManager(enabled_config, skill_adapter=library_adapter)
    decisions = manager.decide([fall_event()], "seg_a", tilted_state())
    d = decisions[0]
    assert d["execute"] is False
    assert d["gates"]["robot_state"]["passed"] is False
    assert d["gates"]["robot_state"]["checks"]["max_roll_pitch"]["passed"] is False
    decisions = manager.decide([fall_event()], "seg_a", None)
    assert decisions[0]["execute"] is False
    print("state gate rejection OK")

    # 6. placeholder and wrong-role entries never selected
    placeholder_config = RLRolloutSourceConfig.from_yaml(
        str(REPO_ROOT / "configs" / "sources" / "rl_rollout_example.yaml")
    )
    placeholder_motion = RLPolicyRolloutAdapter(placeholder_config).convert(
        make_placeholder_recording(placeholder_config)
    )
    kick_motion = library_adapter.load_skill("kick_leg")  # locomotion/dynamic
    stand_motion = library_adapter.load_skill("stable_stand_bridge")
    stub = StubAdapter({
        "fake_placeholder": placeholder_motion,
        "kick_leg": kick_motion,
        "stable_stand_bridge": stand_motion,
    })
    config = dict(enabled_config)
    config["preferred_skills"] = ["fake_placeholder", "kick_leg", "stable_stand_bridge"]
    manager = RecoveryManager(config, skill_adapter=stub)
    decisions = manager.decide([fall_event()], "seg_a", stand_state())
    d = decisions[0]
    assert d["execute"] is True
    assert d["skill"] == "stable_stand_bridge", d
    rejected = {c["skill"]: c.get("rejected") for c in d["gates"]["recovery_skill"]["checked"]
                if "rejected" in c}
    assert "placeholder" in rejected["fake_placeholder"]
    assert "skill_type" in rejected["kick_leg"] or "recovery_tag" in rejected["kick_leg"]
    config["preferred_skills"] = ["fake_placeholder", "kick_leg"]
    manager = RecoveryManager(config, skill_adapter=stub)
    d = manager.decide([fall_event()], "seg_a", stand_state())[0]
    assert d["execute"] is False
    assert d["gates"]["recovery_skill"]["passed"] is False
    print("placeholder / role exclusion OK")

    # 7. attempt budgets prevent loops
    manager = RecoveryManager(enabled_config, skill_adapter=library_adapter)
    first = manager.decide([fall_event()], "seg_a", stand_state())[0]
    second = manager.decide([fall_event()], "seg_a", stand_state())[0]
    assert first["execute"] is True
    assert second["execute"] is False
    assert second["gates"]["attempt_budget"]["checks"]["per_segment"]["passed"] is False
    third = manager.decide([fall_event()], "seg_b", stand_state())[0]
    fourth = manager.decide([fall_event()], "seg_c", stand_state())[0]
    assert third["execute"] is True   # second sequence-wide attempt allowed
    assert fourth["execute"] is False  # per-sequence cap (2) exhausted
    assert fourth["gates"]["attempt_budget"]["checks"]["per_sequence"]["passed"] is False
    manager.reset_attempts()
    assert manager.decide([fall_event()], "seg_a", stand_state())[0]["execute"] is True
    print("attempt budget loop prevention OK")

    # 8. N8 shipped: the orchestrator now consumes gated executable decisions and
    # inserts a recovery segment. (Pre-N8 this asserted the opposite.)
    orchestrator_text = (
        REPO_ROOT / "execution_runtime" / "orchestrator.py"
    ).read_text(encoding="utf-8")
    assert ".decide(" in orchestrator_text and "_attempt_recovery" in orchestrator_text, (
        "orchestrator must wire executable recovery insertion (N8)"
    )
    print("orchestrator recovery insertion wired (N8) OK")

    print("Executable recovery design validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
