"""experiments/paper_results: the shipped records match provenance.json and reproduce the paper."""
from __future__ import annotations

import gzip
import hashlib
import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "experiments" / "paper_results"
SCRIPT = ROOT / "scripts" / "tools" / "recompute_paper_tables.py"
# Absolute paths and path placeholders as they appear in JSON or TSV text (the backslash
# of a Windows drive is escaped in JSON).  Account names are excluded at export time by
# the exporter's --forbid patterns, which are not stored in the release.
PATH_LIKE = re.compile(rb"/data1?/|/home/|/Users/|/Volumes/|/tmp/|/private/|/mnt/|/root/"
                       rb"|[A-Za-z]:\\\\|\$\{", re.IGNORECASE)


@pytest.fixture(scope="module")
def provenance() -> dict:
    return json.loads((RESULTS / "provenance.json").read_text(encoding="utf-8"))


def shipped(provenance: dict) -> list[dict]:
    return [*provenance["files"].values(), provenance["source_file_manifest"]]


@pytest.fixture(scope="module")
def blobs(provenance: dict) -> dict[str, bytes]:
    return {info["path"]: (RESULTS / info["path"]).read_bytes() for info in shipped(provenance)}


def test_data_directory_holds_exactly_the_listed_files(provenance: dict) -> None:
    listed = {Path(info["path"]).name for info in shipped(provenance)}
    # "._*" files are macOS metadata that exFAT volumes add next to every file.
    present = {p.name for p in (RESULTS / "data").iterdir() if not p.name.startswith("._")}
    assert present == listed


def test_data_files_match_provenance(provenance: dict, blobs: dict[str, bytes]) -> None:
    for info in shipped(provenance):
        blob = blobs[info["path"]]
        assert len(blob) == info["bytes"], info["path"]
        assert hashlib.sha256(blob).hexdigest() == info["sha256"], info["path"]
        raw = gzip.decompress(blob)
        assert hashlib.sha256(raw).hexdigest() == info["uncompressed_sha256"], info["path"]
        assert not PATH_LIKE.search(raw), f"path-like string in {info['path']}"
        if info is provenance["source_file_manifest"]:
            lines = raw.decode("ascii").splitlines()
            assert lines[0].split("\t") == ["run", "path", "bytes", "sha256"]
            assert len(lines) - 1 == info["rows"]
        else:
            assert raw.count(b"\n") == info["rows"], info["path"]


def test_provenance_states_assignment_use_and_has_no_paths(provenance: dict) -> None:
    assert not PATH_LIKE.search((RESULTS / "provenance.json").read_bytes())
    assert provenance["post_hoc_dependence"]["frozen_picks_reproduced_with_exclusions"] == "400/400"
    for name, info in provenance["files"].items():
        fixed_trackers = name.startswith("table2_fixed_trackers_")
        flags = info["assignment"]
        assert flags["depends_on_frozen_v3_group0_assignment"] is not fixed_trackers, name
        assert flags["depends_on_post_hoc_tracker_exclusions"] is not fixed_trackers, name
        assert info["source_run"], name
        assert info.get("source_files") or info.get("per_arm"), name


def test_recomputed_tables_match_the_paper(capsys: pytest.CaptureFixture[str]) -> None:
    spec = importlib.util.spec_from_file_location("recompute_paper_tables", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    status = module.main(["--check"])
    out = capsys.readouterr().out
    assert status == 0, "\n".join(out.splitlines()[-30:])
    assert re.search(r"^\d+ values checked, 0 mismatches", out, re.MULTILINE)