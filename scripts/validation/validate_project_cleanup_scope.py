"""Validate that the repo does not keep future-only CHOREO prototype code.

This guard keeps the final branch focused on the current target:
LLM planning -> SkillMotion retrieval -> missing-motion source selection ->
candidate quarantine -> validated SkillMotion runtime.
"""
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]


FUTURE_ONLY_PATHS = [
    "middle_architecture/source_adapters/fullbody",
    "middle_architecture/transition_inpainting",
    "scripts/diffusion/run_fullbody_retarget.py",
    "scripts/validation/validate_fullbody_retarget_dryrun.py",
    "scripts/validation/validate_joint_limit_projector.py",
    "scripts/validation/validate_transition_cache.py",
    "scripts/validation/validate_transition_inpainting.py",
]


DEPRECATED_COMPAT_PATHS = [
    "scripts/generate_choreo_report.py",
    "scripts/render_choreo_report_assets.py",
]


def main() -> None:
    offenders = []
    for rel_path in FUTURE_ONLY_PATHS + DEPRECATED_COMPAT_PATHS:
        path = REPO_ROOT / rel_path
        if path.exists():
            offenders.append(rel_path)
    harness_cli = REPO_ROOT / "scripts" / "run_harness_sequence.py"
    if harness_cli.exists():
        text = harness_cli.read_text(encoding="utf-8")
        if '"registry"' in text or "'registry'" in text:
            offenders.append("scripts/run_harness_sequence.py registry alias")
    compare_cli = REPO_ROOT / "scripts" / "compare_registry_vs_skillmotion.py"
    if compare_cli.exists():
        text = compare_cli.read_text(encoding="utf-8")
        retired_markers = [
            'run_sequence("registry"',
            'config["skillmotion"]["enabled"] = bool(skillmotion_enabled)',
            "registry_dir = run_sequence",
        ]
        for marker in retired_markers:
            if marker in text:
                offenders.append("scripts/compare_registry_vs_skillmotion.py retired A/B runner")
                break
    if offenders:
        raise AssertionError(
            "future-only or deprecated compatibility code still present: "
            + ", ".join(offenders)
        )
    print("Project cleanup scope validation passed.")


if __name__ == "__main__":
    main()
