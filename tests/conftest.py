"""Shared pytest configuration.

The public release ships some SkillMotion assets without their motion payload
because the source dataset's license does not permit redistribution;
assets/actions/release_manifest.json lists them as ``distribution: withheld``.
A test that needs such a payload declares it with
``@pytest.mark.requires_skill_payload(*asset_ids)``. It is skipped, with the
reason, while a withheld file of those assets is absent, and runs unchanged once
scripts/tools/regenerate_withheld_assets.py has restored them, or in a checkout
without the manifest. A missing payload that the manifest does not list as
withheld is not skipped and still fails the test.
"""
from __future__ import annotations

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILLS_ROOT = ROOT / "assets/actions/skills"


def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line(
        "markers",
        "requires_skill_payload(*asset_ids): skip while the public release withholds "
        "the motion payload of these SkillMotion assets",
    )


def pytest_runtest_setup(item: pytest.Item) -> None:
    markers = list(item.iter_markers(name="requires_skill_payload"))
    if not markers:
        return
    # Imported lazily so collecting unmarked tests is unaffected by this hook.
    from source_adapter.skill import (
        REGENERATE_WITHHELD_SCRIPT,
        missing_withheld_files,
        release_manifest_path,
        withheld_asset_record,
    )

    asset_ids = [str(asset_id) for marker in markers for asset_id in marker.args]
    absent = [asset_id for asset_id in asset_ids if missing_withheld_files(asset_id, SKILLS_ROOT)]
    if absent:
        licenses = sorted({
            str(withheld_asset_record(asset_id, SKILLS_ROOT).get("license_basis") or "unknown")
            for asset_id in absent
        })
        manifest = release_manifest_path(SKILLS_ROOT).relative_to(ROOT)
        pytest.skip(
            f"motion payload of {', '.join(absent)} is withheld from the public release "
            f"(source-dataset license: {', '.join(licenses)}); regenerate it with "
            f"{REGENERATE_WITHHELD_SCRIPT} (see {manifest})"
        )
