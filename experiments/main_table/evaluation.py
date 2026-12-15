"""Gold-only evaluator for Table 1 trial records."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import yaml

from experiments.main_table.methods.base import MethodExecutionResult


ROOT = Path(__file__).resolve().parents[2]
FAILURE_CATEGORIES = {
    "integration_unavailable",
    "unsupported_instruction",
    "semantic_failure",
    "physical_failure",
    "runtime_failure",
    "resource_failure",
}
RESOURCE_MARKERS = (
    "cuda out of memory",
    "cuda oom",
    "memoryerror",
    "bad allocation",
    "paging file",
    "pagefile",
    "system memory",
    "driver error",
)


class TrialEvaluator:
    def __init__(
        self,
        ontology_path: str | Path = ROOT / "experiments/main_table/data/action_ontology.yaml",
        *,
        max_switch_latency_s: float = 2.0,
        target_sustain_s: float = 1.0,
        persistent_fall_frames: int = 5,
    ) -> None:
        ontology = yaml.safe_load(Path(ontology_path).read_text(encoding="utf-8"))
        self.minimum_duration: dict[str, float] = {}
        self.reverse_mapping: dict[str, dict[str, str]] = {}
        self.canonical_action_ids: set[str] = set()
        for action in ontology["actions"]:
            canonical = str(action["canonical_action_id"])
            self.canonical_action_ids.add(canonical)
            self.minimum_duration[canonical] = float(action["minimum_execution_duration_s"])
            for method, action_id in action["method_mapping"].items():
                if action_id is not None:
                    self.reverse_mapping.setdefault(str(method), {})[str(action_id)] = canonical
        self.max_switch_latency_s = float(max_switch_latency_s)
        self.target_sustain_s = float(target_sustain_s)
        self.persistent_fall_frames = int(persistent_fall_frames)

    def canonicalize(self, method: str, action_ids: list[str]) -> list[str]:
        mapping = self.reverse_mapping.get(method, {})
        return [
            mapping.get(
                str(action_id),
                str(action_id) if str(action_id) in self.canonical_action_ids else f"__unmapped__:{action_id}",
            )
            for action_id in action_ids
        ]

    def _persistent_fall(self, result: MethodExecutionResult) -> bool:
        for event in result.fall_events:
            label = " ".join(
                str(event.get(key, ""))
                for key in ("event_type", "type", "name", "reason")
            ).lower()
            if (
                event.get("persistent") is True
                or int(event.get("consecutive_frames", 0) or 0) >= self.persistent_fall_frames
                or "persistent_fall" in label
                or "fall_detected" in label
            ):
                return True
        consecutive = 0
        for frame in result.frame_log:
            fallen = bool(frame.get("fall", frame.get("fallen", frame.get("is_fall", False))))
            consecutive = consecutive + 1 if fallen else 0
            if consecutive >= self.persistent_fall_frames:
                return True
        return any(bool(event.get("persistent_fall")) for event in result.action_events)

    @staticmethod
    def _failure_category(
        result: MethodExecutionResult,
        semantic_success: bool,
        physical_success: bool,
        fall: bool,
    ) -> tuple[str | None, str | None]:
        explicit = result.method_log.get("failure_category")
        message = str(
            result.method_log.get("failure_message")
            or result.termination_reason
            or ""
        )
        if explicit in FAILURE_CATEGORIES:
            return str(explicit), message or None
        lowered = message.lower()
        if any(marker in lowered for marker in RESOURCE_MARKERS):
            return "resource_failure", message or None
        if result.termination_reason == "integration_unavailable":
            return "integration_unavailable", message
        if result.termination_reason == "unsupported_instruction":
            return "unsupported_instruction", message
        if not semantic_success:
            return "semantic_failure", message or "predicted canonical sequence mismatch"
        if fall or not physical_success:
            return "physical_failure", message or "physical success predicate failed"
        if result.termination_reason not in {None, "completed"}:
            return "runtime_failure", message
        return None, None

    def evaluate(
        self,
        task: Mapping[str, Any],
        result: MethodExecutionResult,
        *,
        seed: int,
        worker_id: str,
        gpu_id: str,
        shard_id: int,
    ) -> dict[str, Any]:
        method = result.method
        gold = [str(item) for item in task["gold_action_ids"]]
        predicted = self.canonicalize(method, result.predicted_action_ids)
        executed = self.canonicalize(method, result.executed_action_ids)
        semantic_success = predicted == gold
        fall = self._persistent_fall(result)

        physical_action_successes: list[bool] = []
        action_successes: list[bool] = []
        action_finite: list[bool] = []
        for index, canonical in enumerate(gold):
            event = result.action_events[index] if index < len(result.action_events) else {}
            finite = bool(event.get("finite_state", False))
            physical = bool(
                event
                and event.get("stable", False)
                and float(event.get("duration_s", 0.0)) >= self.minimum_duration[canonical]
                and finite
                and event.get("execution_complete", False)
            )
            predicted_match = index < len(predicted) and predicted[index] == canonical
            physical_action_successes.append(physical)
            action_successes.append(predicted_match and physical)
            action_finite.append(finite)

        switch_successes: list[bool] = []
        for boundary in range(max(0, len(gold) - 1)):
            event = result.transition_events[boundary] if boundary < len(result.transition_events) else {}
            target = self.canonicalize(method, [str(event.get("target_action_id"))])[0] if event.get("target_action_id") else ""
            switch_successes.append(bool(
                event
                and event.get("stable", False)
                and target == gold[boundary + 1]
                and float(event.get("latency_s", self.max_switch_latency_s + 1.0))
                <= self.max_switch_latency_s
                and float(event.get("sustain_s", 0.0)) >= self.target_sustain_s
            ))

        physical_success = all(physical_action_successes) if gold else False
        e2e_success = bool(
            semantic_success
            and physical_success
            and all(action_successes)
            and all(switch_successes)
        )
        early_termination = bool(
            result.termination_reason not in {None, "completed"}
            or len(result.action_events) < len(gold)
        )
        category, failure_message = self._failure_category(
            result, semantic_success, physical_success, fall
        )
        trial_key = (
            f"{method}|{task['task_id']}|{int(task['prompt_variant_id'])}|{int(seed)}"
        )
        return {
            "trial_key": trial_key,
            "method": method,
            "task_id": str(task["task_id"]),
            "canonical_task_id": str(task["canonical_task_id"]),
            "sequence_length": int(task["sequence_length"]),
            "prompt": str(task["prompt"]),
            "prompt_variant_id": int(task["prompt_variant_id"]),
            "seed": int(seed),
            "gold_action_ids": gold,
            "predicted_action_ids": predicted,
            "executed_action_ids": executed,
            "asset_ids": [str(item) for item in result.asset_ids],
            "semantic_success": semantic_success,
            "physical_success": physical_success,
            "e2e_success": e2e_success,
            "action_successes": action_successes,
            "switch_successes": switch_successes,
            "fall": fall,
            "early_termination": early_termination,
            "finite_state": bool(action_finite and all(action_finite)),
            "failure_category": category,
            "failure_message": failure_message,
            "runtime_events": result.runtime_events,
            "transition_diagnostics": result.transition_events,
            "simulated_time_s": float(result.simulated_time_s),
            "wall_time_s": float(result.wall_time_s),
            "worker_id": str(worker_id),
            "gpu_id": str(gpu_id),
            "shard_id": int(shard_id),
        }
