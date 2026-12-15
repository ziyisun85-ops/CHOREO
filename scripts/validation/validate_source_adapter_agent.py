"""Aggregate offline Qpos, RL, and Diffusion adapter checks."""
from pathlib import Path

from _validation_group import run_group


REPO_ROOT = Path(__file__).resolve().parents[2]
VALIDATORS = [
    ["scripts/validation/validate_source_adapter_semantic_physical.py"],
    ["scripts/validation/validate_gmr_persistent_workers.py"],
    ["scripts/validation/validate_generator_registry.py"],
    ["scripts/validation/validate_qpos_clip_adapter.py"],
    ["scripts/validation/validate_rl_rollout_adapter_smoke.py"],
    ["scripts/validation/validate_diffusion_adapter_smoke.py"],
    ["scripts/validation/validate_motion_resolver.py"],
    ["scripts/validation/validate_autoregister.py"],
    ["scripts/validation/validate_validation_gate_runtime.py"],
]


if __name__ == "__main__":
    run_group(
        REPO_ROOT,
        VALIDATORS,
        [REPO_ROOT / "configs", REPO_ROOT / "assets/actions/skills"],
    )
    print("Source Adapter Agent validation passed.")
