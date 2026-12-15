"""Constrained SourceIntegrationPlan schema for external motion onboarding."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


ALLOWED_ROUTES = {
    "registered_adapter",
    "direct_g1_qpos",
    "human_retarget",
    "declarative_mapping",
    "unsupported",
}
ALLOWED_FAILURE_STATUSES = {
    "adapter_required",
    "retarget_route_unavailable",
    "source_incompatible",
    "source_semantics_uncertain",
}


@dataclass
class SourceIntegrationPlan:
    route: str
    adapter_id: str
    source_format: str
    confidence: float
    reason: str
    mapping: Dict[str, Any] = field(default_factory=dict)
    failure_status: str = ""
    unresolved_assumptions: List[str] = field(default_factory=list)
    plan_version: str = "source_integration_plan_v1"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def validate_source_integration_plan(payload: Dict[str, Any]) -> SourceIntegrationPlan:
    route = str(payload.get("route") or "").strip()
    if route not in ALLOWED_ROUTES:
        raise ValueError(f"unsupported route {route!r}")
    plan = SourceIntegrationPlan(
        route=route,
        adapter_id=str(payload.get("adapter_id") or "").strip(),
        source_format=str(payload.get("source_format") or "").strip(),
        confidence=float(payload.get("confidence") or 0.0),
        reason=str(payload.get("reason") or "").strip(),
        mapping=dict(payload.get("mapping") or {}),
        failure_status=str(payload.get("failure_status") or "").strip(),
        unresolved_assumptions=[str(item) for item in (payload.get("unresolved_assumptions") or [])],
        plan_version=str(payload.get("plan_version") or "source_integration_plan_v1"),
    )
    if plan.route == "unsupported":
        if plan.failure_status not in ALLOWED_FAILURE_STATUSES:
            raise ValueError("unsupported plan must declare a valid failure_status")
        if not plan.reason:
            raise ValueError("unsupported plan must declare a reason")
        return plan
    if not plan.reason:
        raise ValueError(f"{plan.route} plan requires reason")
    if plan.route in {
        "registered_adapter",
        "direct_g1_qpos",
        "human_retarget",
        "declarative_mapping",
    } and not plan.source_format:
        raise ValueError(f"{plan.route} plan requires source_format")
    if plan.route == "declarative_mapping":
        required = {
            "root_translation_field",
            "root_quaternion_field",
            "dof_field",
            "quaternion_order",
            "runtime_joint_order",
        }
        if not required.issubset(set(plan.mapping.keys())):
            raise ValueError("declarative_mapping plan is missing required mapping fields")
    return plan
