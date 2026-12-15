"""Minimal contract check for the official AMASS SMPL-X -> GMR route."""
from pathlib import Path
import os
import tempfile
import sys

import numpy as np
from scipy.spatial.transform import Rotation


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.diffusion.gmr_retarget import GMRRetargetAdapter
from source_adapter.agent import SourceAdapterAgent
from source_adapter.onboarding.asset_inspector import inspect_asset
from source_adapter.onboarding.config_synthesizer import synthesize_config
from source_adapter.skill import load_skill
from source_adapter.trajectory_repair import (
    REPAIR_PROFILES,
    _apply_root_floor,
    _fit_joint_range,
    _scale_root_tilt,
)
from execution_runtime.tracker.gmt_runner import GMT_DEFAULT_DOF_POS
from scripts.benchmark_amass_source_adapter import _effective_gate_stage


def main() -> None:
    sample = (
        REPO_ROOT
        / "external_assets/datasets/amass/ACCAD/Female1General_c3d"
        / "A1_-_Stand_stageii.npz"
    )
    inspection = inspect_asset(sample, motions_root=REPO_ROOT)
    assert inspection.source_type == "amass_smplx"
    assert inspection.offline_convertible

    models = Path(os.environ.get("HUMASKILL_SMPLX_BODY_MODELS", "body_models"))
    adapter = GMRRetargetAdapter(repo_root=REPO_ROOT, smplx_body_model_path=models)
    expected_models = models if models.is_absolute() else REPO_ROOT / models
    assert adapter.smplx_body_model_path == expected_models.resolve()
    assert "amass_smplx" in adapter.ik_config_by_source_format
    synthetic = np.zeros((7, 30), dtype=np.float32)
    synthetic[:, :3] = np.asarray([3.0, -2.0, 0.8], dtype=np.float32)
    synthetic[:, 3:7] = Rotation.from_euler(
        "z", np.full((7, 1), 0.7)
    ).as_quat()
    synthetic[:, 7:] = 0.0
    synthetic[3, 7] = adapter.joint_limits["left_hip_pitch_joint"][1] + 0.2
    conditioned, conditioning = adapter._condition_amass_trajectory(
        synthetic, fps=30.0, semantic_text="stand"
    )
    assert np.allclose(conditioned[0, :2], 0.0, atol=1e-5)
    assert abs(
        Rotation.from_quat(conditioned[0, 3:7]).as_euler("xyz")[2]
    ) < 1e-5
    assert not adapter._joint_limit_violations(conditioned[:, 7:])
    assert conditioning["joint_constraint"]["corrected_frames"] == [3]
    assert not adapter._root_height_diagnostics(
        np.array([0.08, 0.56], np.float32), expected_min=-0.05
    )["below_min"]
    assert np.isclose(
        conditioning["coordinate_normalization"]["initial_yaw_rad"], 0.7
    )
    assert len(REPAIR_PROFILES) == 5
    assert GMT_DEFAULT_DOF_POS.shape == (23,)
    assert [profile["time_scale"] for profile in REPAIR_PROFILES] == [
        1.15,
        1.30,
        1.50,
        1.75,
        2.00,
    ]
    fitted = _fit_joint_range(
        np.array([-1.2, 0.0, 1.4], np.float32), -1.0, 1.0, 0.1
    )
    assert float(np.min(fitted)) >= -0.9
    assert float(np.max(fitted)) <= 0.9
    assert np.all(np.diff(fitted) > 0.0)
    lifted, max_shift = _apply_root_floor(
        np.array([[0.0, 0.0, 0.4], [0.0, 0.0, 0.8]], np.float32), 0.6
    )
    assert np.allclose(lifted[:, 2], [0.6, 0.8])
    assert np.isclose(max_shift, 0.2)
    tilted = Rotation.from_euler("xyz", [[0.4, -0.2, 0.7]]).as_quat()
    scaled_tilt = Rotation.from_quat(_scale_root_tilt(tilted, 0.5)).as_euler("xyz")
    assert np.allclose(scaled_tilt[0], [0.2, -0.1, 0.7])
    assert _effective_gate_stage(
        [
            {"stage": "validation_gate", "approved": False, "checks": {"single_skill_rollout": "fail"}},
            {"stage": "trajectory_repair", "approved": True, "checks": {"single_skill_rollout": "pass"}},
        ]
    )["checks"]["single_skill_rollout"] == "pass"
    agent = SourceAdapterAgent(
        repo_root=REPO_ROOT, smplx_body_model_path=adapter.smplx_body_model_path
    )
    with tempfile.TemporaryDirectory() as tree:
        root = Path(tree) / "amass"
        root.mkdir()
        (root / "walk_stageii.npz").touch()
        (root / "neutral_stagei.npz").touch()
        assert [path.name for path in agent._discover_resources(root)] == [
            "walk_stageii.npz"
        ]
    drafted = agent.adapt("auto", path=sample, execute=False)
    assert drafted.status in {"drafted", "reused"}
    if "HUMASKILL_SMPLX_BODY_MODELS" in os.environ:
        result = adapter.retarget(
            source_motion=sample,
            source_format="amass_smplx",
            start_frame=0,
            end_frame=2,
        )
        assert result["status"] == "ok", result
        assert result["qpos"].shape == (2, 30)
        assert result["skill"].dof == 23
        with tempfile.TemporaryDirectory() as pending:
            agent = SourceAdapterAgent(
                repo_root=REPO_ROOT,
                smplx_body_model_path=adapter.smplx_body_model_path,
                pending_root=pending,
                run_gmt_checks=False,
            )
            candidate = agent.qpos._convert(
                sample, inspection, synthesize_config(inspection, None)
            )
            skill = load_skill(str(candidate.parent), candidate.name)
            assert skill.dof == 23
            assert skill.source.adapter == "GMRRetargetAdapter"
    print("AMASS Source Adapter contract passed.")


if __name__ == "__main__":
    main()
