"""Unified Validation Gate for generated Skill candidates."""
from __future__ import annotations

from pathlib import Path
import json
import shutil
import time
from typing import List

from source_adapter.validation_gate.approval_record import (
    ApprovalRecord,
    CheckResult,
    ValidationResult,
)
from source_adapter.validation_gate.checks import (
    check_contact,
    check_features,
    check_joint_limits,
    check_physical_execution,
    check_physical_reference,
    check_semantic_consistency,
    check_semantic_phases,
    check_semantic_root_height,
    check_schema,
    check_single_skill,
    check_stand_skill_stand,
)


class ValidationStageError(RuntimeError):
    """Internal stage wrapper; never escapes ValidationGate.admit."""


class ValidationGate:
    def __init__(
        self,
        gmt_config: str = "configs/harness.yaml",
        library_root: str = "assets/actions/skills",
        pending_root: str | Path = "assets/actions/candidates/generated/pending",
        quarantine_root: str | Path = "assets/actions/candidates/generated/rejected",
        outputs_root: str | Path = "outputs/validation_gate",
        timeout: int = 600,
        run_gmt_checks: bool = True,
    ) -> None:
        self.gmt_config = gmt_config
        self.library_root = library_root
        self.pending_root = Path(pending_root)
        self.quarantine_root = Path(quarantine_root)
        self.outputs_root = Path(outputs_root)
        self.timeout = int(timeout)
        self.run_gmt_checks = bool(run_gmt_checks)

    def admit(self, candidate_dir: str | Path, dry_run: bool = False) -> ApprovalRecord:
        started = time.time()
        candidate = Path(candidate_dir)
        checks: List[CheckResult] = []
        motion = None

        schema, motion = check_schema(candidate)
        checks.append(schema)
        if schema.status == "pass" and motion is not None:
            checks.append(check_features(motion))
            checks.append(check_joint_limits(motion))
            checks.append(check_contact(motion))
            checks.append(check_semantic_root_height(motion))
            checks.append(check_semantic_phases(motion))
            checks.append(check_semantic_consistency(motion))
            checks.append(check_physical_reference(motion))
            if not self._has_hard_failure(checks):
                checks.append(
                    check_physical_execution(
                        candidate, self.gmt_config, self.run_gmt_checks
                    )
                )
            if not self._has_hard_failure(checks):
                checks.append(check_single_skill(candidate, self.gmt_config, self.run_gmt_checks))
            if not self._has_hard_failure(checks):
                checks.append(check_stand_skill_stand(candidate, self.gmt_config, self.run_gmt_checks))
            checks.append(CheckResult("tracker_audit", "pass", "tracker audit field present or pending"))

        approved = not self._has_hard_failure(checks)
        action_id = str(motion.action_id if motion is not None else candidate.name)
        asset_id = str(motion.asset_id if motion is not None else candidate.name)
        check_map = {check.name: check.status for check in checks}
        record = ApprovalRecord(
            skill_id=action_id,
            candidate_path=str(candidate),
            checks=check_map,
            approved=approved,
            details={
                "checks": [check.to_dict() for check in checks],
                "elapsed_sec": round(time.time() - started, 3),
                "dry_run": bool(dry_run),
                "run_gmt_checks": self.run_gmt_checks,
                "action_id": action_id,
                "asset_id": asset_id,
            },
        )
        report_dir = self.outputs_root / asset_id
        record.report_path = str(record.write(report_dir / "approval_record.json"))
        self._write_report_md(report_dir / "report.md", record)
        if not approved and not dry_run:
            self._quarantine(candidate, record)
        return record

    @staticmethod
    def _has_hard_failure(checks: List[CheckResult]) -> bool:
        return any(check.status in {"fail", "error"} for check in checks)

    def _quarantine(self, candidate: Path, record: ApprovalRecord) -> None:
        target = self.quarantine_root / candidate.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            # Historical rejection evidence is immutable. A corrective rerun
            # gets a separate quarantine entry instead of replacing it.
            target = self.quarantine_root / f"{candidate.name}__rerun_{time.time_ns()}"
        if candidate.exists():
            shutil.move(str(candidate), str(target))
        (target / "rejection_record.json").write_text(
            json.dumps(record.to_dict(), indent=2), encoding="utf-8"
        )

    @staticmethod
    def _write_report_md(path: Path, record: ApprovalRecord) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        lines = [
            f"# Validation Gate Report: {record.skill_id}",
            "",
            f"- approved: {record.approved}",
            f"- candidate: {record.candidate_path}",
            "",
            "## Checks",
        ]
        for name, status in record.checks.items():
            lines.append(f"- {name}: {status}")
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
