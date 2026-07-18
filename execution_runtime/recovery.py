"""Recovery manager: log-only recommendations (phase 1) + executable-recovery
decision design (N7).

`recommend()` keeps the original log-only behavior used by the orchestrator.
`decide()` adds the N7 conservative executable-recovery gating; it returns
`execute=true` only when ALL gates pass:

  1. `executable: true` in config (default false = log-only),
  2. the event type is in `trigger_events`,
  3. a safe recovery Skill exists (role-gated, non-placeholder,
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
    def __init__(self, config: Dict[str, Any] = None, skill_adapter=None) -> None:
        self.config = config or {}
        self.skill_adapter = skill_adapter
        self.default_reentry_skill = str(
            self.config.get("default_reentry_skill", "stable_stand_bridge")
        )
        self.executable = bool(self.config.get("executable", False))
        self.trigger_events = set(
            self.config.get("trigger_events")
            or [
                "fall_detected",
                "seam_velocity_exceeded",
                "target_entry_mismatch",
                "foot_contact_mismatch",
                "foot_slip_exceeded",
                "root_height_mismatch",
                "tracking_error_exceeded",
            ]
        )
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
        # Strategy routing: stabilize | safe_stop | get_up | replan_remaining_skills.
        # Default-off (executable=false) keeps this log-only unless configured.
        self.prone_height = float(state_gate.get("prone_height", 0.30))
        default_strategies = {
            "fall_detected": "stabilize",
            "tracking_error_high": "stabilize",
            "tracking_error_exceeded": "stabilize",
            "tilt_exceeded": "stabilize",
            "seam_velocity_exceeded": "stabilize",
            "target_entry_mismatch": "stabilize",
            "foot_contact_mismatch": "stabilize",
            "foot_slip_exceeded": "stabilize",
            "root_height_mismatch": "stabilize",
            "low_success_margin": "replan_remaining_skills",
        }
        default_strategies.update(self.config.get("strategies") or {})
        self.strategy_by_event = default_strategies
        get_up = self.config.get("get_up") or {}
        self.get_up_skills = list(get_up.get("skills") or [])
        self.get_up_recovery_tag = str(get_up.get("recovery_tag", "get_up"))
        self.get_up_skill_types = set(get_up.get("skill_types") or ["recovery", "get_up"])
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

            strategy = self._strategy_for(event_type, robot_state)
            decisions.append(self._decide_strategy(strategy, event_type, segment_id, robot_state))
        return decisions

    def _strategy_for(self, event_type: str, robot_state) -> str:
        strategy = self.strategy_by_event.get(event_type, "stabilize")
        # A detected fall with the root collapsed near the floor needs a get-up,
        # not a stand re-entry.
        if event_type == "fall_detected" and strategy == "stabilize":
            if robot_state is not None and float(robot_state.root_pos[2]) < self.prone_height:
                strategy = "get_up"
        return strategy

    def _decide_strategy(self, strategy, event_type, segment_id, robot_state) -> Dict[str, Any]:
        base = {"event_type": event_type, "strategy": strategy}
        if strategy == "safe_stop":
            return {**base, "action": "safe_stop", "execute": False, "skill": None,
                    "reason": "safe_stop: hold last safe pose and end the sequence"}
        if strategy == "replan_remaining_skills":
            return {**base, "action": "replan_remaining_skills", "execute": False,
                    "skill": None, "rematch_next_skill": True,
                    "reason": "replan: drop the failed skill and continue from a safe state"}

        # Insertion strategies: stabilize (stand re-entry) and get_up.
        if strategy == "get_up":
            skill, skill_gate = self._select_recovery_skill(
                self.get_up_skills, self.get_up_recovery_tag, self.get_up_skill_types
            )
            state_gate = self._check_state_gate(robot_state, ignore_height=True)
        else:
            strategy = "stabilize"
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
            reason = f"{strategy}: all executable-recovery gates passed"
            action = "insert_recovery_segment"
        else:
            failed = [name for name, gate in gates.items() if not gate["passed"]]
            # get_up with no usable skill degrades to safe_stop rather than faking one.
            if strategy == "get_up" and not skill_gate["passed"]:
                return {**base, "strategy": "safe_stop", "action": "safe_stop",
                        "execute": False, "skill": None,
                        "reason": f"get_up unavailable ({', '.join(failed)}); degrade to safe_stop"}
            reason = f"{strategy}: gates failed: {', '.join(failed)}"
            action = "recommend_reentry"
        return {
            **base,
            "strategy": strategy,
            "action": action,
            "execute": execute,
            "skill": skill,
            "target_safe_state": skill_gate.get("target_safe_state"),
            "rematch_next_skill": self.rematch_next_skill,
            "reason": reason,
            "gates": gates,
        }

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

    def _select_recovery_skill(self, pool=None, recovery_tag=None, skill_types=None):
        """Pick the first skill in ``pool`` whose Skill role metadata makes
        it a safe, non-placeholder recovery candidate."""
        pool = self.preferred_skills if pool is None else pool
        recovery_tag = self.candidate_recovery_tag if recovery_tag is None else recovery_tag
        skill_types = self.candidate_skill_types if skill_types is None else skill_types
        checked = []
        if self.skill_adapter is None:
            return None, {
                "passed": False,
                "reason": "no Skill adapter; cannot verify recovery role metadata",
                "checked": checked,
            }
        for skill_name in pool:
            verdict = {"skill": skill_name}
            try:
                motion = self.skill_adapter.load_skill(skill_name)
            except Exception as exc:
                verdict["rejected"] = f"not loadable: {exc}"
                checked.append(verdict)
                continue
            role = motion.role
            if role.skill_type not in skill_types:
                verdict["rejected"] = f"skill_type {role.skill_type} not in candidates"
            elif role.recovery_tag != recovery_tag:
                verdict["rejected"] = (
                    f"recovery_tag {role.recovery_tag} != {recovery_tag}"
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

    def _check_state_gate(self, robot_state, ignore_height: bool = False) -> Dict[str, Any]:
        if robot_state is None:
            return {"passed": False, "reason": "no robot state available"}
        roll, pitch = _roll_pitch_from_wxyz(robot_state.root_quat)
        tilt = max(abs(roll), abs(pitch))
        root_height = float(robot_state.root_pos[2])
        lin_vel = float(np.linalg.norm(np.asarray(robot_state.root_lin_vel)))
        checks = {
            "max_root_lin_vel": {
                "value": lin_vel, "threshold": self.max_root_lin_vel,
                "passed": lin_vel <= self.max_root_lin_vel,
            },
        }
        if not ignore_height:
            # get_up runs from a prone pose, so height/tilt gates don't apply.
            checks["max_roll_pitch"] = {
                "value": tilt, "threshold": self.max_roll_pitch,
                "passed": tilt <= self.max_roll_pitch,
            }
            checks["min_root_height"] = {
                "value": root_height, "threshold": self.min_root_height,
                "passed": root_height >= self.min_root_height,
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
        if self.skill_adapter is None:
            return self.default_reentry_skill
        try:
            # Prefer the configured default re-entry skill when it itself qualifies,
            # then fall back to the first other safe_reentry skill by name. (Avoids
            # depending on registry ordering once multiple safe_reentry skills exist.)
            registry_names = sorted(self.skill_adapter.skill_registry.skills.keys())
            for skill_name in [self.default_reentry_skill, *registry_names]:
                if skill_name not in self.skill_adapter.skill_registry.skills:
                    continue
                motion = self.skill_adapter.load_skill(skill_name)
                if motion.role.recovery_tag == "safe_reentry":
                    return skill_name
        except Exception:
            return self.default_reentry_skill
        return self.default_reentry_skill
