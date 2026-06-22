"""Validate the unified ValidationGate on copied candidate SkillMotions."""
import shutil
import sys
import tempfile
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np

from middle_architecture.validation_gate.gate import ValidationGate


def main() -> None:
    source = REPO_ROOT / "skillmotion_library" / "stable_stand_bridge"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        candidate = root / "pending" / "stable_stand_bridge"
        shutil.copytree(source, candidate)
        gate = ValidationGate(
            pending_root=root / "pending",
            quarantine_root=root / "rejected",
            outputs_root=root / "reports",
            run_gmt_checks=False,
        )
        approved = gate.admit(candidate, dry_run=True)
        assert approved.approved is True
        assert approved.checks["schema"] == "pass"
        assert approved.checks["features"] == "pass"
        assert approved.checks["joint_limits"] == "pass"

        bad = root / "pending" / "bad_shape"
        shutil.copytree(source, bad)
        qpos = np.load(bad / "qpos.npy")
        np.save(bad / "qpos.npy", qpos[:, :-1])
        rejected = gate.admit(bad, dry_run=False)
        assert rejected.approved is False
        assert rejected.checks["schema"] in {"fail", "error"}
        assert (root / "rejected" / "bad_shape" / "rejection_record.json").exists()
    print("Validation gate validation passed.")


if __name__ == "__main__":
    main()
