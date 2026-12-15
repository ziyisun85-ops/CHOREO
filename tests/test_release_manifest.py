"""assets/actions/release_manifest.json matches the public release tree.

Structural checks only: one directory listing per asset and no hashing, so the
module stays fast. A withheld asset may also carry its complete payload once
scripts/tools/regenerate_withheld_assets.py has restored it; a partially
present payload fails. scripts/tools/check_release_tree.py is the
pre-publication gate that requires every withheld payload to be absent.
"""
from __future__ import annotations

import collections
import json
import os
from pathlib import Path
import warnings

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "assets/actions/release_manifest.json"
SKILLS_ROOT = ROOT / "assets/actions/skills"
SCOPE_PATH = ROOT / "experiments/trajectory_scope/assets_3102.json"
# Files a withheld asset keeps in the public release.
WITHHELD_ASSET_SHIPPED_FILES = {
    "metadata.yaml",
    "validation_report.json",
    "tracker_audit.json",
    "admission_report.json",
}

pytestmark = pytest.mark.skipif(
    not MANIFEST_PATH.is_file(),
    reason="no assets/actions/release_manifest.json: not a public-release checkout",
)


def _files(directory: Path, prefix: str = "") -> set[str]:
    """Relative paths of the files under directory, without AppleDouble ._* files."""
    found: set[str] = set()
    with os.scandir(directory) as entries:
        for entry in entries:
            if entry.name.startswith("._"):
                continue
            if entry.is_dir(follow_symlinks=False):
                found |= _files(Path(entry.path), f"{prefix}{entry.name}/")
            else:
                found.add(prefix + entry.name)
    return found


@pytest.fixture(scope="module")
def manifest() -> dict:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def records(manifest: dict) -> dict[str, dict]:
    return {str(record["asset_id"]): record for record in manifest["assets"]}


@pytest.fixture(scope="module")
def tree() -> dict[str, set[str]]:
    """Asset directory name -> files it contains."""
    listing: dict[str, set[str]] = {}
    with os.scandir(SKILLS_ROOT) as entries:
        for entry in entries:
            if not entry.name.startswith(".") and entry.is_dir(follow_symlinks=False):
                listing[entry.name] = _files(Path(entry.path))
    return listing


def _ids(records: dict[str, dict], distribution: str) -> set[str]:
    return {
        asset_id for asset_id, record in records.items() if record["distribution"] == distribution
    }


def test_manifest_counts_match_its_records(manifest: dict, records: dict[str, dict]) -> None:
    assets = manifest["assets"]
    counts = manifest["counts"]
    withheld = [record for record in assets if record["distribution"] == "withheld"]
    assert len(records) == len(assets) == counts["records"]
    assert dict(collections.Counter(r["distribution"] for r in assets)) == counts["by_distribution"]
    assert dict(
        collections.Counter(r["distribution"] for r in assets if r["in_paper_scope_3102"])
    ) == counts["paper_scope_3102_by_distribution"]
    assert dict(
        collections.Counter(r["license_basis"] for r in withheld)
    ) == counts["withheld_by_license_basis"]
    assert sum(len(r["withheld_files"]) for r in withheld) == counts["withheld_payload_files"]
    assert all(r["withheld_files"] and r["license_basis"] for r in withheld)
    assert not any(r["withheld_files"] for r in assets if r["distribution"] != "withheld")


def test_skill_directories_are_exactly_the_shipped_assets(
    records: dict[str, dict], tree: dict[str, set[str]]
) -> None:
    shipped = _ids(records, "public") | _ids(records, "withheld")
    assert sorted(set(tree) - shipped) == []
    assert sorted(shipped - set(tree)) == []
    assert not _ids(records, "not_in_release") & set(tree)


def test_withheld_assets_ship_metadata_without_payload(
    records: dict[str, dict], tree: dict[str, set[str]]
) -> None:
    missing_metadata, unexpected, partial, regenerated = [], [], [], []
    for asset_id in sorted(_ids(records, "withheld")):
        files = tree[asset_id]
        withheld_files = set(records[asset_id]["withheld_files"])
        if "metadata.yaml" not in files:
            missing_metadata.append(asset_id)
        present = files & withheld_files
        if not present:
            # Release state: nothing beyond metadata and evidence ships.
            extra = files - WITHHELD_ASSET_SHIPPED_FILES
            if extra:
                unexpected.append((asset_id, sorted(extra)))
        elif present == withheld_files:
            regenerated.append(asset_id)
        else:
            partial.append((asset_id, sorted(withheld_files - present)))
    assert missing_metadata == []
    assert unexpected == []
    # The release ships none of a withheld asset's payload files; a complete set
    # can only come from a local regeneration.
    assert partial == []
    if regenerated:
        print(f"{len(regenerated)} withheld assets carry a regenerated payload")


def test_public_assets_ship_their_payload(
    records: dict[str, dict], tree: dict[str, set[str]]
) -> None:
    missing = []
    for asset_id in sorted(_ids(records, "public")):
        files = tree[asset_id]
        if "metadata.yaml" not in files:
            missing.append((asset_id, "metadata.yaml"))
            continue
        metadata = yaml.safe_load(
            (SKILLS_ROOT / asset_id / "metadata.yaml").read_text(encoding="utf-8")
        ) or {}
        arrays = dict(metadata.get("arrays") or {})
        assert {"qpos", "qvel", "features", "tracker_audit"} <= set(arrays), asset_id
        missing.extend(
            (asset_id, str(relpath))
            for relpath in arrays.values()
            if Path(str(relpath)).as_posix() not in files
        )
    assert missing == []


def test_paper_scope_matches_the_frozen_3102_list(records: dict[str, dict]) -> None:
    scope = {
        str(row["asset_id"])
        for row in json.loads(SCOPE_PATH.read_text(encoding="utf-8"))
        if row["valid"]
    }
    in_scope = {asset_id for asset_id, record in records.items() if record["in_paper_scope_3102"]}
    assert len(scope) == 3102
    assert in_scope == scope
    assert collections.Counter(records[asset_id]["distribution"] for asset_id in in_scope) == {
        "withheld": 2953,
        "public": 49,
        "not_in_release": 100,
    }
    assert _ids(records, "not_in_release") <= in_scope


def test_registered_actions_with_only_withheld_assets_are_reported(
    records: dict[str, dict],
) -> None:
    from task_plan.skill_registry import SkillRegistry

    registry = SkillRegistry.from_yaml(ROOT / "configs/skills.yaml")
    unknown, withheld_only = [], []
    for action_id, spec in sorted(registry.skills.items()):
        asset_ids = [
            str(source["asset_id"])
            for source in spec.source_candidates()
            if str(source.get("source_type") or "skill") == "skill" and source.get("asset_id")
        ]
        unknown.extend(
            (action_id, asset_id) for asset_id in asset_ids if asset_id not in records
        )
        if asset_ids and all(
            records.get(asset_id, {}).get("distribution") == "withheld" for asset_id in asset_ids
        ):
            withheld_only.append(action_id)
    # Every registered SkillMotion asset is accounted for by the manifest.
    assert unknown == []
    # Informational: these actions cannot run from the public release until
    # their payloads are regenerated. This never fails the test.
    if withheld_only:
        print("actions with only withheld assets:\n" + "\n".join(withheld_only))
        warnings.warn(
            f"{len(withheld_only)} of {len(registry.skills)} actions in configs/skills.yaml "
            "have only SkillMotion assets whose payload is withheld from the public release "
            f"(e.g. {', '.join(withheld_only[:5])}); see "
            "assets/actions/release_manifest.json and "
            "scripts/tools/regenerate_withheld_assets.py",
            UserWarning,
            stacklevel=1,
        )
