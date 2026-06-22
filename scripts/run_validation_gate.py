"""Run the CHOREO Validation Gate on a generated SkillMotion candidate."""
import argparse
import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from middle_architecture.validation_gate.gate import ValidationGate
from middle_architecture.validation_gate.registry_writer import ApprovedSkillRegistrar


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--gmt-config", default="configs/harness.yaml")
    parser.add_argument("--register", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-gmt", action="store_true")
    args = parser.parse_args()

    gate = ValidationGate(
        gmt_config=args.gmt_config,
        run_gmt_checks=not args.skip_gmt,
    )
    record = gate.admit(args.candidate, dry_run=args.dry_run)
    if args.register and record.approved and not args.dry_run:
        registrar = ApprovedSkillRegistrar()
        registrar.register(
            record,
            planner_visible=record.checks.get("stand_skill_stand") == "pass",
        )
    print(json.dumps(record.to_dict(), indent=2))
    if not record.approved:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
