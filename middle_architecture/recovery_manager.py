"""Recovery manager: log-only recommendations (phase 1) + executable-recovery
decision design (N7).

`recommend()` keeps the original log-only behavior used by the orchestrator.
`decide()` adds the N7 conservative executable-recovery gating; it returns
`execute=true` only when ALL gates pass:

  1. `executable: true` in config (default false = log-only),
  2. the event type is in `trigger_events`,
  3. a safe recovery SkillMotion exists (role-gated, non-placeholder,
     declared target safe state),
  4. the live robot state passes the `state_gate` thresholds,
  5. the per-segment and per-sequence attempt budgets are not exhausted.

Nothing consumes `execute=true` until N8 wires recovery insertion into the
orchestrator; with `executable: false` every decision degrades to the
phase-1 log-only output.
"""
import math
from typing import Any, Dict, Iterable, List, Optional

import numpy as np


def _roll_pitch_from_wxyz(quat) -> tuple:
    w, x, y, z = [float(v) for v in quat]
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)
    sinp = 2.0 * (w * y - z * x)
    sinp = max(-1.0, min(1.0, sinp))
    pitch = math.asin(sinp)
    return roll, pitch


class RecoveryManager:
    def __init__(self, config: Dict[str, Any] = None, skillmotion_adapter=None) -> None:
        self.config = config or {}
        self.skillmotion_adapter = skillmotion_adapter
        self.default_reentry_skill = str(
            self.config.get("default_reentry_skill", "stable_stand_bridge")
        )
        self.executable = bool(self.config.get("executable", False))
        self.trigger_events = set(self.config.get("trigger_events") or ["fall_detected"])
        candidate_roles = self.config.get("candidate_roles") or {}
        self.candidate_skill_types = set(
            candidate_roles.get("skill_types") or ["stabilization", "recovery"]
        )
        self.candidate_recovery_tag = str(
            candidate_roles.get("recovery_tag", "safe_reentry")
        )
        self.preferred_skills = list(
            self.config.get("preferred_skills") or [self.default_reentry_skill]
        )
        state_gate = self.config.get("state_gate") or {}
        self.max_roll_pitch = float(state_gate.get("max_roll_pitch", 0.6))
        self.min_root_height = float(state_gate.get("min_root_height", 0.35))
        self.max_root_lin_vel = float(state_gate.get("max_root_lin_vel", 1.5))
        limits = self.config.get("limits") or {}
        self.max_attempts_per_segment = int(limits.get("max_attempts_per_segment", 1))
        self.max_attempts_per_sequence = int(limits.get("max_attempts_per_sequence", 2))
        resume = self.config.get("resume") or {}
        self.rematch_next_skill = bool(resume.get("rematch_next_skill", True))
        # attempt budgets (loop prevention)
        self._attempts_by_segment: Dict[str, int] = {}
        self._attempts_total = 0

    # ------------------------------------------------------------------
    # phase-1 log-only behavior (unchanged call shape for the orchestrator)
    # ------------------------------------------------------------------
    def recommend(self, events: Iterable) -> List[Dict[str, Any]]:
        recommendations = []
        for event in events:
            event_type = getattr(event, "event_type", "")
            if event_type == "fall_detected":
                reentry_skill = self._safe_reentry_skill()
                recommendations.append(
                    {
                        "event_type": event_type,
                        "action": "recommend_reentry",
                        "execute": False,
                        "skill": reentry_skill,
                        "reason": "fall detected; log-only recovery manager recommends safe re-entry",
                    }
                )
            elif event_type in {
                "low_success_margin",
                "seam_velocity_exceeded",
                "tilt_exceeded",
                "tracking_error_high",
            }:
                recommendations.append(
                    {
                        "event_type": event_type,
                        "action": "monitor_only",
                        "execute": False,
                        "skill": None,
                        "reason": "warning event logged; no recovery action executed in phase 1",
                    }
                )
        return recommendations

    # ------------------------------------------------------------------
    # N7 executable-recovery decision design
    # ------------------------------------------------------------------
    def decide(
        self,
        events: Iterable,
        segment_id: str,
        robot_state=None,
    ) -> List[Dict[str, Any]]:
        """Gated recovery decisions. Only N8's insertion path consumes
        execute=true; everything else treats these as structured logs."""
        decisions = []
        for event in events:
            event_type = getattr(event, "event_type", "")
            if not self.executable:
                decisions.append(self._log_only_decision(
                    event_type, "executable recovery disabled; log-only mode"))
                continue
            if event_type not in self.trigger_events:
                decisions.append(self._log_only_decision(
                    event_type,
                    f"event type not in trigger_events {sorted(self.trigger_events)}"))
                continue

            skill, skill_gate = self._select_recovery_skill()
            state_gate = self._check_state_gate(robot_state)
            budget_gate = self._check_attempt_budget(segment_id)
            gates = {
                "recovery_skill": skill_gate,
                "robot_state": state_gate,
                "attempt_budget": budget_gate,
            }
            execute = bool(
                skill is not None
                and skill_gate["passed"]
                and state_gate["passed"]
                and budget_gate["passed"]
            )
            if execute:
                self._attempts_by_segment[segment_id] = (
                    self._attempts_by_segment.get(segment_id, 0) + 1
                )
                self._attempts_total += 1
                reason = "all executable-recovery gates passed"
                action = "insert_recovery_segment"
            else:
                failed = [name for name, gate in gates.items() if not gate["passed"]]
                reason = f"gates failed: {', '.join(failed)}"
                action = "recommend_reentry"
            decisions.append(
                {
                    "event_type": event_type,
                    "action": action,
                    "execute": execute,
                    "skill": skill,
                    "target_safe_state": skill_gate.get("target_safe_state"),
                    "rematch_next_skill": self.rematch_next_skill,
                    "reason": reason,
                    "gates": gates,
                }
            )
        return decisions

    def reset_attempts(self) -> None:
        self._attempts_by_segment = {}
        self._attempts_total = 0

    def _log_only_decision(self, event_type: str, reason: str) -> Dict[str, Any]:
        return {
            "event_type": event_type,
            "action": "monitor_only",
            "execute": False,
            "skill": None,
            "reason": reason,
        }

    def _select_recovery_skill(self):
        """Pick the first preferred skill whose SkillMotion role metadata makes
        it a safe, non-placeholder recovery candidate."""
        checked = []
        if self.skillmotion_adapter is None:
            return None, {
                "passed": False,
                "reason": "no SkillMotion adapter; cannot verify recovery role metadata",
                "checked": checked,
            }
        for skill_name in self.preferred_skills:
            verdict = {"skill": skill_name}
            try:
                motion = self.skillmotion_adapter.load_skillmotion(skill_name)
            except Exception as exc:
                verdict["rejected"] = f"not loadable: {exc}"
                checked.append(verdict)
                continue
            role = motion.role
            if role.skill_type not in self.candidate_skill_types:
                verdict["rejected"] = f"skill_type {role.skill_type} not in candidates"
            elif role.recovery_tag != self.candidate_recovery_tag:
                verdict["rejected"] = (
                    f"recovery_tag {role.recovery_tag} != {self.candidate_recovery_tag}"
                )
            elif not role.target_safe_state:
                verdict["rejected"] = "no declared target_safe_state"
            elif bool((motion.source.metadata or {}).get("placeholder")):
                verdict["rejected"] = "placeholder entry is not runtime-playable"
            else:
                checked.append({**verdict, "accepted": True})
                return skill_name, {
                    "passed": True,
                    "reason": f"{skill_name} satisfies recovery role requirements",
                    "target_safe_state": role.target_safe_state,
                    "checked": checked + [{**verdict, "accepted": True}],
                }
            checked.append(verdict)
        return None, {
            "passed": False,
            "reason": "no preferred skill satisfies recovery role requirements",
            "checked": checked,
        }

    def _check_state_gate(self, robot_state) -> Dict[str, Any]:
        if robot_state is None:
            return {"passed": False, "reason": "no robot state available"}
        roll, pitch = _roll_pitch_from_wxyz(robot_state.root_quat)
        tilt = max(abs(roll), abs(pitch))
        root_height = float(robot_state.root_pos[2])
        lin_vel = float(np.linalg.norm(np.asarray(robot_state.root_lin_vel)))
        checks = {
            "max_roll_pitch": {
                "value": tilt, "threshold": self.max_roll_pitch,
                "passed": tilt <= self.max_roll_pitch,
            },
            "min_root_height": {
                "value": root_height, "threshold": self.min_root_height,
                "passed": root_height >= self.min_root_height,
            },
            "max_root_lin_vel": {
                "value": lin_vel, "threshold": self.max_root_lin_vel,
                "passed": lin_vel <= self.max_root_lin_vel,
            },
        }
        passed = all(check["passed"] for check in checks.values())
        return {
            "passed": passed,
            "reason": "state compatible with recovery tracking" if passed
            else "state outside safe recovery envelope",
            "checks": checks,
        }

    def _check_attempt_budget(self, segment_id: str) -> Dict[str, Any]:
        segment_attempts = self._attempts_by_segment.get(segment_id, 0)
        checks = {
            "per_segment": {
                "value": segment_attempts,
                "threshold": self.max_attempts_per_segment,
                "passed": segment_attempts < self.max_attempts_per_segment,
            },
            "per_sequence": {
                "value": self._attempts_total,
                "threshold": self.max_attempts_per_sequence,
                "passed": self._attempts_total < self.max_attempts_per_sequence,
            },
        }
        passed = all(check["passed"] for check in checks.values())
        return {
            "passed": passed,
            "reason": "attempt budget available" if passed
            else "recovery attempt budget exhausted (loop prevention)",
            "checks": checks,
        }

    def _safe_reentry_skill(self) -> str:
        if self.skillmotion_adapter is None:
            return self.default_reentry_skill
        try:
            for skill_name in sorted(self.skillmotion_adapter.skill_registry.skills.keys()):
                motion = self.skillmotion_adapter.load_skillmotion(skill_name)
                if motion.role.recovery_tag == "safe_reentry":
                    return skill_name
        except Exception:
            return self.default_reentry_skill
        return self.default_reentry_skill
