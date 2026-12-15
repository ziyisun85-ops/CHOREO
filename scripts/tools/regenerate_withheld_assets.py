#!/usr/bin/env python3
"""Rebuild the SkillMotion payloads withheld from the public CHOREO release.

The public release ships only ``metadata.yaml``, ``validation_report.json``,
``tracker_audit.json`` and ``admission_report.json`` for assets derived from
AMASS, LAFAN1 and the AMASS-retargeted GMT motion library. They are listed as
``distribution: withheld`` in ``assets/actions/release_manifest.json``, together
with the SHA-256 of every withheld payload file and a numeric fingerprint of it.

This script rebuilds those payload files from the original datasets, which you
download yourself under their own licenses, and verifies every rebuilt file:

* ``identical``: its SHA-256 equals the manifest;
* ``equivalent_within_tolerance``: the bytes differ, but the arrays agree with the
  original within ``--atol``/``--rtol``. With ``--reference-root`` (the original
  files) the maximum absolute difference is measured exactly. Without it the
  verdict comes from the manifest fingerprint (shape, dtype and summary
  statistics), a necessary condition that cannot see a difference confined to a
  few elements; such an asset carries ``"equivalence_proven": false``;
* ``different``: shape, dtype or values disagree beyond the tolerance.

It never edits the four shipped files of an asset and only writes the payload
files the manifest lists. docs/REGENERATE_WITHHELD_ASSETS.md describes the
datasets, external tools, and the measured reproduction status per source.

Examples::

    # Which withheld assets can be rebuilt from the sources you have?
    python scripts/tools/regenerate_withheld_assets.py --dry-run \\
        --gmt-root ~/src/humanoid-general-motion-tracking \\
        --lafan1-root ~/data/LAFAN1_Retargeting_Dataset

    # Rebuild the GMT motion-library assets into the library and verify them.
    python scripts/tools/regenerate_withheld_assets.py \\
        --gmt-root ~/src/humanoid-general-motion-tracking --license-basis GMT

    # Rebuild into a scratch copy instead of assets/actions/skills.
    python scripts/tools/regenerate_withheld_assets.py --skills-root /tmp/skills \\
        --lafan1-root ~/data/LAFAN1_Retargeting_Dataset --only sm_d08c9a1bb0a7

    # Re-check payload files that are already present.
    python scripts/tools/regenerate_withheld_assets.py --verify-only
"""
from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import datetime as _dt
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import sys
import tempfile
import traceback
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple
import zipfile

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = REPO_ROOT / "assets" / "actions" / "release_manifest.json"
DEFAULT_SKILLS_ROOT = REPO_ROOT / "assets" / "actions" / "skills"
REPORT_SCHEMA = "choreo-withheld-regeneration-report/v1"

# Files a withheld asset keeps in the public release. Never written or removed.
SHIPPED_FILES = frozenset(
    {"metadata.yaml", "validation_report.json", "tracker_audit.json", "admission_report.json"}
)
FINGERPRINT_KEY = "withheld_fingerprints"
FINGERPRINT_DIGITS = 8
REPRESENTATION_JSON = "representations/g1_29/representation.json"
# Fields of representation.json that only embed hashes of other payload files.
REPRESENTATION_HASH_FIELDS = ("source_sha256", "sha256", "representation_id")
DEFAULT_ATOL = 1e-5
DEFAULT_RTOL = 1e-5

IDENTICAL = "identical"
EQUIVALENT = "equivalent_within_tolerance"
DIFFERENT = "different"
MISSING = "missing"
FILE_STATUS_ORDER = (IDENTICAL, EQUIVALENT, DIFFERENT, MISSING)

# manifest adapter -> recipe that rebuilds it
RECIPES = {
    "QposClipAdapter": "gmt_motion_library",
    "Lafan1CsvClipAdapter": "lafan1_g1_csv",
    "OpenHEG1JoblibAdapter+RobotQposClipAdapter": "openhe_g1_joblib",
    "GMRRetargetAdapter": "amass_smplx_gmr",
}
UNSUPPORTED_ADAPTERS = {
    "RobotQposParser+RobotMotionNormalizer+G1QposAdmission": (
        "recorded simulation rollout of a frozen RL tracking policy (UFO FB-CPR-Aux G1 or "
        "the humanoid-motion-tracking student) following a LAFAN1 reference; the native "
        "rollout .npz files are not distributed and promotion_report.json/review_spec.yaml "
        "are human review records, so the payload cannot be rebuilt from LAFAN1 alone"
    ),
    "OmniRetargeting v0.1.0 29DoF G1 + named GMT23 projection + G1QposAdmission": (
        "native OmniRetargeting output (project-instinct/omniretargeting at 6518c36a) for "
        "AMASS 140_02 frames 600-720, projected to GMT23 by a script that is not part of the "
        "release; rebuild it by hand (docs/REGENERATE_WITHHELD_ASSETS.md) and check it with "
        "--verify-only"
    ),
}
# SHA-256 of the GMT motion-library files that built the withheld GMT assets
# (recovered from the project history; public files of the GMT repository).
GMT_MOTION_SHA256 = {
    "airkick_stand.pkl": "39f62b0eb6bda3afbe8d81b5523f582a5dd4c81f47618ee26dcb70dbab505755",
    "basic_walk.pkl": "9e60b415c56edf163ea657dcf2120238c202dd82fb6b993387239d1987266a5d",
    "crouchwalk_stand.pkl": "08107069ebd416115fcc1fdb8a47e727975098e98905ace6b8d2f8fc1da99cb6",
    "dance.pkl": "c64f96d2ca77937675210e29628d6b2e78b979a276874e347752d8f67eed973e",
    "dance_waltz.pkl": "c9e6b02c4fc5a301c24a280ff7787ad5f22726998321ab3b76efb5db9cb1e3cc",
    "kick_walk.pkl": "bb4ade92fc55ca10e064c96ec530453b0f100c1600a86d1c992c65c313fb7f15",
    "squat.pkl": "c350086e22dc2cfce1a8c17b7cab027cd0e152e24c9f96d5820e85c529e767ef",
    "walk_stand.pkl": "13610cc7bca2fca0d0c5b2ad7bcbca61538556bdd82f2645b39980d1eeee7b75",
}
# Keys of a trajectory_repair block that form the repair profile.
REPAIR_PROFILE_KEYS = (
    "time_scale",
    "smoothing_window",
    "joint_amplitude",
    "joint_margin",
    "sitting_root_floor",
    "sitting_lower_body_amplitude",
    "sitting_root_tilt_amplitude",
    "balance_root_tilt_amplitude",
)


# --------------------------------------------------------------------------- utils


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _round_sig(value: float, digits: int = FINGERPRINT_DIGITS) -> float:
    if not math.isfinite(value) or value == 0.0:
        return float(value)
    return float(f"{value:.{digits}g}")


def _storage_eps(value: float, digits: int = FINGERPRINT_DIGITS) -> float:
    """Largest rounding error of a value stored with ``digits`` significant digits."""
    if not math.isfinite(value) or value == 0.0:
        return 0.0
    exponent = math.floor(math.log10(abs(value)))
    return 0.5 * 10.0 ** (exponent - digits + 1)


def _canonical_json_sha256(payload: Any) -> str:
    text = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _windows_path_name(value: str) -> str:
    return PurePosixPath(str(value).replace("\\", "/")).name


@contextlib.contextmanager
def _working_directory(path: Path) -> Iterator[None]:
    previous = Path.cwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)


def _bootstrap_repo_imports() -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))


def _load_yaml(path: Path) -> Dict[str, Any]:
    import yaml

    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path}: expected a mapping")
    return payload


# ------------------------------------------------------------------- manifest I/O

MANIFEST_RECORD_PREFIX = '  {"action_id"'


def load_manifest(path: Path) -> Tuple[Dict[str, Any], Dict[str, Dict[str, Any]]]:
    document = json.loads(Path(path).read_text(encoding="utf-8"))
    records = {str(record["asset_id"]): record for record in document["assets"]}
    return document, records


def insert_fingerprints(manifest_text: str, fingerprints: Mapping[str, Mapping[str, Any]]) -> str:
    """Add or replace ``withheld_fingerprints`` in withheld records, one record per line.

    Every other byte of the manifest is preserved: the header, record order,
    field order and line layout stay as they are. The key sorts after
    ``withheld_files``, so the records keep their alphabetical key order.
    """
    lines = manifest_text.split("\n")
    seen = set()
    for index, line in enumerate(lines):
        if not line.startswith(MANIFEST_RECORD_PREFIX):
            continue
        comma = line.endswith(",")
        body = line[:-1] if comma else line
        record = json.loads(body)
        asset_id = str(record["asset_id"])
        if asset_id not in fingerprints:
            continue
        if record.get("distribution") != "withheld":
            raise ValueError(f"{asset_id}: fingerprints are only stored for withheld assets")
        unknown = set(fingerprints[asset_id]) - set(record.get("withheld_files") or {})
        if unknown:
            raise ValueError(f"{asset_id}: fingerprints for unlisted files {sorted(unknown)}")
        if FINGERPRINT_KEY in record:
            if list(record)[-1] != FINGERPRINT_KEY:
                raise ValueError(f"{asset_id}: {FINGERPRINT_KEY} must be the last key")
            marker = f', "{FINGERPRINT_KEY}": '
            cut = body.rfind(marker)
            if cut < 0:
                raise ValueError(f"{asset_id}: cannot locate {FINGERPRINT_KEY}")
            body = body[:cut] + "}"
        if not body.endswith("}"):
            raise ValueError(f"{asset_id}: unexpected record layout")
        addition = json.dumps(dict(fingerprints[asset_id]))
        new_body = f'{body[:-1]}, "{FINGERPRINT_KEY}": {addition}}}'
        expected = dict(json.loads(body))
        expected[FINGERPRINT_KEY] = json.loads(addition)
        if json.loads(new_body) != expected:
            raise ValueError(f"{asset_id}: fingerprint insertion changed the record")
        lines[index] = new_body + ("," if comma else "")
        seen.add(asset_id)
    missing = sorted(set(fingerprints) - seen)
    if missing:
        raise ValueError(f"manifest has no record line for {missing[:5]}")
    text = "\n".join(lines)
    json.loads(text)
    return text


# ------------------------------------------------------------------- fingerprints


def _array_stats(value: np.ndarray) -> List[float]:
    data = np.asarray(value, dtype=np.float64)
    if data.size == 0:
        return []
    return [float(data.min()), float(data.max()), float(data.mean()), float(data.std())]


def _column_means(value: np.ndarray) -> Optional[List[float]]:
    data = np.asarray(value, dtype=np.float64)
    if data.ndim != 2 or data.shape[0] == 0:
        return None
    return [float(v) for v in data.mean(axis=0)]


def array_fingerprint(value: np.ndarray, *, column_means: bool = False) -> Dict[str, Any]:
    """Shape, dtype and summary statistics of one array.

    Every statistic s satisfies |s(a) - s(b)| <= max|a - b|, so a statistic that
    moved by more than the tolerance proves the arrays differ by more than it.
    Agreement of all statistics is necessary for equivalence, not a proof of it.
    """
    array = np.asarray(value)
    fingerprint: Dict[str, Any] = {"shape": [int(v) for v in array.shape], "dtype": array.dtype.str}
    if array.dtype.kind not in "biuf":
        fingerprint["sha256"] = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()
        return fingerprint
    fingerprint["stats"] = [_round_sig(v) for v in _array_stats(array)]
    if column_means:
        means = _column_means(array)
        if means is not None:
            fingerprint["column_mean"] = [_round_sig(v) for v in means]
    return fingerprint


def _zip_create_system(path: Path) -> Optional[int]:
    with zipfile.ZipFile(path) as archive:
        systems = {int(info.create_system) for info in archive.infolist()}
    return systems.pop() if len(systems) == 1 else None


def _representation_structure(payload: Mapping[str, Any]) -> Dict[str, Any]:
    return {key: value for key, value in payload.items() if key not in REPRESENTATION_HASH_FIELDS}


def file_fingerprint(path: Path, relpath: str) -> Optional[Dict[str, Any]]:
    """Fingerprint of one payload file, or None when only its SHA-256 applies."""
    suffix = PurePosixPath(relpath).suffix
    if suffix == ".npy":
        array = np.load(path, allow_pickle=False)
        return {"npy": array_fingerprint(array, column_means=relpath == "qpos.npy")}
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            members = {name: array_fingerprint(archive[name]) for name in archive.files}
        fingerprint: Dict[str, Any] = {"npz": members}
        create_system = _zip_create_system(path)
        if create_system is not None:
            fingerprint["zip_create_system"] = create_system
        return fingerprint
    if suffix == ".json":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if relpath.endswith(REPRESENTATION_JSON) and isinstance(payload, dict):
            return {
                "json": {
                    "sha256_without_hash_fields": _canonical_json_sha256(
                        _representation_structure(payload)
                    ),
                    "hash_fields": list(REPRESENTATION_HASH_FIELDS),
                }
            }
        return {"json": {"canonical_sha256": _canonical_json_sha256(payload)}}
    return None


def asset_fingerprints(entry_dir: Path, withheld_files: Mapping[str, str]) -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for relpath in sorted(withheld_files):
        fingerprint = file_fingerprint(entry_dir / relpath, relpath)
        if fingerprint is not None:
            result[relpath] = fingerprint
    return result


# ------------------------------------------------------------------- verification


class Tolerance:
    def __init__(self, atol: float = DEFAULT_ATOL, rtol: float = DEFAULT_RTOL) -> None:
        if atol < 0 or rtol < 0:
            raise ValueError("tolerances must be non-negative")
        self.atol = float(atol)
        self.rtol = float(rtol)

    def limit(self, scale: float) -> float:
        return self.atol + self.rtol * abs(float(scale))

    def as_dict(self) -> Dict[str, float]:
        return {"atol": self.atol, "rtol": self.rtol}


def _worst(statuses: Iterable[str]) -> str:
    ranked = [FILE_STATUS_ORDER.index(s) for s in statuses]
    return FILE_STATUS_ORDER[max(ranked)] if ranked else IDENTICAL


def compare_array_to_fingerprint(
    value: np.ndarray, fingerprint: Mapping[str, Any], tolerance: Tolerance
) -> Dict[str, Any]:
    array = np.asarray(value)
    shape = [int(v) for v in array.shape]
    if shape != list(fingerprint.get("shape") or []):
        return {"status": DIFFERENT, "detail": f"shape {shape} != {fingerprint.get('shape')}"}
    if array.dtype.str != fingerprint.get("dtype"):
        return {"status": DIFFERENT, "detail": f"dtype {array.dtype.str} != {fingerprint.get('dtype')}"}
    if "sha256" in fingerprint:
        same = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest() == fingerprint["sha256"]
        return {"status": IDENTICAL if same else DIFFERENT, "detail": "non-numeric array bytes"}
    expected = list(fingerprint.get("stats") or [])
    actual = _array_stats(array)
    if len(actual) != len(expected):
        return {"status": DIFFERENT, "detail": "statistics missing"}
    scale = max((abs(v) for v in expected[:2]), default=0.0)
    deltas = [max(0.0, abs(a - e) - _storage_eps(e)) for a, e in zip(actual, expected)]
    expected_means = fingerprint.get("column_mean")
    if expected_means is not None:
        means = _column_means(array) or []
        if len(means) != len(expected_means):
            return {"status": DIFFERENT, "detail": "column count differs"}
        deltas += [max(0.0, abs(a - e) - _storage_eps(e)) for a, e in zip(means, expected_means)]
    bound = max(deltas) if deltas else 0.0
    limit = tolerance.limit(scale)
    return {
        "status": EQUIVALENT if bound <= limit else DIFFERENT,
        "basis": "fingerprint",
        "max_abs_diff_lower_bound": bound,
        "tolerance": limit,
    }


def compare_arrays(actual: np.ndarray, reference: np.ndarray, tolerance: Tolerance) -> Dict[str, Any]:
    a = np.asarray(actual)
    b = np.asarray(reference)
    if a.shape != b.shape:
        return {"status": DIFFERENT, "detail": f"shape {list(a.shape)} != {list(b.shape)}"}
    if a.dtype != b.dtype:
        return {"status": DIFFERENT, "detail": f"dtype {a.dtype.str} != {b.dtype.str}"}
    if a.dtype.kind not in "biuf":
        same = np.array_equal(a, b)
        return {"status": IDENTICAL if same else DIFFERENT, "basis": "reference"}
    if a.size == 0:
        return {"status": IDENTICAL, "basis": "reference", "max_abs_diff": 0.0}
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    max_diff = float(diff.max())
    limit = tolerance.limit(float(np.abs(b.astype(np.float64)).max()))
    return {
        "status": IDENTICAL if max_diff == 0.0 else (EQUIVALENT if max_diff <= limit else DIFFERENT),
        "basis": "reference",
        "max_abs_diff": max_diff,
        "max_abs_diff_at": [int(i) for i in np.unravel_index(int(np.argmax(diff)), diff.shape)],
        "tolerance": limit,
        "differing_elements": int(np.count_nonzero(diff)),
        "elements": int(diff.size),
    }


def _load_arrays(path: Path) -> Dict[str, np.ndarray]:
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            return {name: archive[name] for name in archive.files}
    return {"": np.load(path, allow_pickle=False)}


def _merge_members(members: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    statuses = [m["status"] for m in members.values()]
    # Arrays that are all bit-identical inside a differing container are equivalent.
    status = _worst(statuses)
    if status == IDENTICAL:
        status = EQUIVALENT
    merged: Dict[str, Any] = {"status": status}
    for key in ("max_abs_diff", "max_abs_diff_lower_bound"):
        values = [m[key] for m in members.values() if key in m]
        if values:
            merged[key] = max(values)
    bases = sorted({m.get("basis") for m in members.values() if m.get("basis")})
    if bases:
        merged["basis"] = "+".join(bases)
    return merged


def _compare_numeric_file(
    path: Path,
    relpath: str,
    fingerprint: Optional[Mapping[str, Any]],
    reference: Optional[Path],
    tolerance: Tolerance,
) -> Dict[str, Any]:
    try:
        actual = _load_arrays(path)
    except Exception as exc:  # noqa: BLE001 - a corrupt file is a result, not a crash
        return {"status": DIFFERENT, "detail": f"cannot load: {type(exc).__name__}: {exc}"}
    members: Dict[str, Dict[str, Any]] = {}
    if reference is not None and reference.is_file():
        expected = _load_arrays(reference)
        if list(actual) != list(expected):
            return {"status": DIFFERENT, "detail": f"members {list(actual)} != {list(expected)}"}
        for name, value in actual.items():
            members[name] = compare_arrays(value, expected[name], tolerance)
    elif fingerprint is not None:
        if "npy" in fingerprint:
            expected_fps = {"": fingerprint["npy"]}
        else:
            expected_fps = dict(fingerprint.get("npz") or {})
        if list(actual) != list(expected_fps):
            return {"status": DIFFERENT, "detail": f"members {list(actual)} != {list(expected_fps)}"}
        for name, value in actual.items():
            members[name] = compare_array_to_fingerprint(value, expected_fps[name], tolerance)
    else:
        return {"status": DIFFERENT, "detail": "SHA-256 differs and no fingerprint or reference file"}
    result = _merge_members(members)
    flagged = {name or relpath: info for name, info in members.items() if info["status"] != IDENTICAL}
    if len(members) > 1 or flagged:
        result["arrays"] = {name or "array": info for name, info in members.items()}
    return result


def _compare_representation_json(
    entry_dir: Path,
    path: Path,
    fingerprint: Optional[Mapping[str, Any]],
    reference: Optional[Path],
) -> Dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    structure_sha = _canonical_json_sha256(_representation_structure(payload))
    if reference is not None and reference.is_file():
        expected_sha = _canonical_json_sha256(
            _representation_structure(json.loads(reference.read_text(encoding="utf-8")))
        )
        basis = "reference"
    elif fingerprint is not None and "json" in fingerprint:
        expected_sha = fingerprint["json"].get("sha256_without_hash_fields")
        basis = "structure_sha256"
    else:
        return {"status": DIFFERENT, "detail": "SHA-256 differs and no fingerprint or reference file"}
    if structure_sha != expected_sha:
        return {"status": DIFFERENT, "basis": basis, "detail": "fields other than embedded hashes differ"}
    # The embedded hashes must describe the files that are actually present.
    target = path.parent
    problems = []
    for name, expected in dict(payload.get("sha256") or {}).items():
        if not (target / name).is_file() or sha256_file(target / name) != expected:
            problems.append(f"sha256[{name}]")
    for name, expected in dict(payload.get("source_sha256") or {}).items():
        if not (entry_dir / name).is_file() or sha256_file(entry_dir / name) != expected:
            problems.append(f"source_sha256[{name}]")
    manifest = {k: v for k, v in payload.items() if k != "representation_id"}
    if hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest() != payload.get(
        "representation_id"
    ):
        problems.append("representation_id")
    if problems:
        return {"status": DIFFERENT, "basis": basis, "detail": "inconsistent: " + ", ".join(problems)}
    return {
        "status": EQUIVALENT,
        "basis": basis,
        "detail": "differs only in the SHA-256 values it embeds for the regenerated files",
    }


def verify_file(
    entry_dir: Path,
    relpath: str,
    expected_sha256: str,
    fingerprint: Optional[Mapping[str, Any]],
    *,
    reference_root: Optional[Path] = None,
    tolerance: Optional[Tolerance] = None,
) -> Dict[str, Any]:
    tolerance = tolerance or Tolerance()
    path = entry_dir / relpath
    if not path.is_file():
        return {"status": MISSING, "expected_sha256": expected_sha256}
    actual_sha = sha256_file(path)
    base = {"sha256": actual_sha, "expected_sha256": expected_sha256}
    if actual_sha == expected_sha256:
        return {"status": IDENTICAL, "basis": "sha256", **base}
    reference = (reference_root / entry_dir.name / relpath) if reference_root else None
    suffix = PurePosixPath(relpath).suffix
    if suffix in {".npy", ".npz"}:
        result = _compare_numeric_file(path, relpath, fingerprint, reference, tolerance)
    elif relpath.endswith(REPRESENTATION_JSON):
        result = _compare_representation_json(entry_dir, path, fingerprint, reference)
    elif suffix == ".json" and fingerprint is not None and "json" in fingerprint:
        same = _canonical_json_sha256(json.loads(path.read_text(encoding="utf-8"))) == fingerprint[
            "json"
        ].get("canonical_sha256")
        result = {"status": EQUIVALENT if same else DIFFERENT, "basis": "canonical_sha256"}
    else:
        result = {"status": DIFFERENT, "detail": "SHA-256 differs and no fingerprint applies"}
    return {**base, **result}


def verify_asset(
    entry_dir: Path,
    record: Mapping[str, Any],
    *,
    reference_root: Optional[Path] = None,
    tolerance: Optional[Tolerance] = None,
) -> Dict[str, Any]:
    fingerprints = dict(record.get(FINGERPRINT_KEY) or {})
    files = {
        relpath: verify_file(
            entry_dir,
            relpath,
            expected,
            fingerprints.get(relpath),
            reference_root=reference_root,
            tolerance=tolerance,
        )
        for relpath, expected in sorted(dict(record.get("withheld_files") or {}).items())
    }
    verdict = _worst(f["status"] for f in files.values())
    result: Dict[str, Any] = {"verdict": verdict, "files": files}
    if verdict == EQUIVALENT:
        # Summary statistics cannot prove a max-abs-diff bound; exact comparisons can.
        result["equivalence_proven"] = not any(_fingerprint_judged(f) for f in files.values())
    return result


def _fingerprint_judged(info: Mapping[str, Any]) -> bool:
    return info.get("status") == EQUIVALENT and "fingerprint" in str(info.get("basis") or "")


# ------------------------------------------------------------------- npz writer


def write_npz(path: Path, arrays: Mapping[str, Any], create_system: Optional[int] = None) -> None:
    """Write ``arrays`` exactly like ``numpy.savez``.

    ``numpy.savez`` stamps each zip member with the host OS (0 on Windows, 3
    elsewhere); that is the only platform-dependent byte. When the manifest
    fingerprint records the original value, it is reproduced so the archive can
    be byte-identical when the arrays are.
    """
    if create_system is None:
        np.savez(path, **dict(arrays))
        return
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED, allowZip64=True) as archive:
        for name, value in arrays.items():
            info = zipfile.ZipInfo(f"{name}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = int(create_system)
            info.compress_type = zipfile.ZIP_STORED
            info.external_attr = 0o600 << 16
            with archive.open(info, mode="w", force_zip64=True) as stream:
                np.lib.format.write_array(stream, np.asanyarray(value), allow_pickle=False)


# ------------------------------------------------------------------- planning


class SourceRoots:
    def __init__(
        self,
        *,
        gmt_root: Optional[Path] = None,
        lafan1_root: Optional[Path] = None,
        openhe_root: Optional[Path] = None,
        amass_root: Optional[Path] = None,
        gmr_root: Optional[Path] = None,
        gmr_python: Optional[Path] = None,
        smplx_model_root: Optional[Path] = None,
        smplx_device: str = "cpu",
    ) -> None:
        self.gmt_root = gmt_root
        self.lafan1_root = lafan1_root
        self.openhe_root = openhe_root
        self.amass_root = amass_root
        self.gmr_root = gmr_root
        self.gmr_python = gmr_python
        self.smplx_model_root = smplx_model_root
        self.smplx_device = smplx_device
        self._openhe_index: Optional[Dict[str, List[Path]]] = None

    def as_dict(self) -> Dict[str, Optional[str]]:
        return {
            key: (str(value) if value is not None else None)
            for key, value in vars(self).items()
            if not key.startswith("_")
        }

    def openhe_pickle(self, name: str) -> Tuple[Optional[Path], str]:
        if self.openhe_root is None:
            return None, "--openhe-root not given"
        if self._openhe_index is None:
            index: Dict[str, List[Path]] = {}
            for path in sorted(self.openhe_root.rglob("*.pkl")):
                index.setdefault(path.name, []).append(path)
            self._openhe_index = index
        matches = self._openhe_index.get(name) or []
        if len(matches) > 1:
            return None, f"{len(matches)} files named {name} under --openhe-root"
        if not matches:
            return None, f"{name} not found under {self.openhe_root}"
        return matches[0], ""


def _source_entry(path: Optional[Path], *, kind: str, problem: str = "", sha256: Optional[str] = None):
    entry: Dict[str, Any] = {"kind": kind, "path": str(path) if path else None}
    exists = bool(path is not None and path.is_file())
    entry["found"] = exists
    if not exists:
        entry["problem"] = problem or (f"{path} does not exist" if path else "not located")
    if sha256:
        entry["expected_sha256"] = sha256
    return entry


def _first_existing(candidates: Sequence[Path]) -> Path:
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return candidates[0]


def plan_sources(
    recipe: str, record: Mapping[str, Any], metadata: Mapping[str, Any], roots: SourceRoots
) -> List[Dict[str, Any]]:
    """External files a recipe reads to rebuild the asset itself (not its dependencies)."""
    source = dict(metadata.get("source") or {})
    smeta = dict(source.get("metadata") or {})
    if recipe == "gmt_motion_library":
        name = _windows_path_name(source.get("original_asset") or record.get("source_clip") or "")
        if roots.gmt_root is None:
            return [_source_entry(None, kind="gmt_motion", problem="--gmt-root not given")]
        path = _first_existing([roots.gmt_root / "assets" / "motions" / name, roots.gmt_root / name])
        return [_source_entry(path, kind="gmt_motion", sha256=GMT_MOTION_SHA256.get(name))]
    if recipe == "lafan1_g1_csv":
        clip = str(record.get("source_clip") or "")
        if roots.lafan1_root is None:
            return [_source_entry(None, kind="lafan1_csv", problem="--lafan1-root not given")]
        path = _first_existing([roots.lafan1_root / clip, roots.lafan1_root / PurePosixPath(clip).name])
        return [_source_entry(path, kind="lafan1_csv")]
    if recipe == "openhe_g1_joblib":
        name = str(smeta.get("source_original_file_name") or record.get("source_clip") or "")
        path, problem = roots.openhe_pickle(name)
        return [_source_entry(path, kind="openhe_pickle", problem=problem)]
    if recipe == "amass_smplx_gmr":
        clip = str(record.get("source_clip") or "")
        sources = []
        if roots.amass_root is None:
            sources.append(_source_entry(None, kind="amass_motion", problem="--amass-root not given"))
        else:
            sources.append(_source_entry(roots.amass_root / clip, kind="amass_motion"))
        gmr_ok = roots.gmr_root is not None and (roots.gmr_root / "general_motion_retargeting").is_dir()
        sources.append(
            {
                "kind": "gmr_checkout",
                "path": str(roots.gmr_root) if roots.gmr_root else None,
                "found": gmr_ok,
                **({} if gmr_ok else {"problem": "--gmr-root must be a GMR checkout"}),
            }
        )
        python_ok = roots.gmr_python is not None and roots.gmr_python.exists()
        sources.append(
            {
                "kind": "gmr_python",
                "path": str(roots.gmr_python) if roots.gmr_python else None,
                "found": python_ok,
                **({} if python_ok else {"problem": "--gmr-python must be the GMR environment's python"}),
            }
        )
        models_ok = roots.smplx_model_root is not None and roots.smplx_model_root.is_dir()
        sources.append(
            {
                "kind": "smplx_body_models",
                "path": str(roots.smplx_model_root) if roots.smplx_model_root else None,
                "found": models_ok,
                **({} if models_ok else {"problem": "--smplx-model-root must hold the SMPL-X models"}),
            }
        )
        return sources
    raise ValueError(f"unknown recipe {recipe}")


def _repair_dependency(smeta: Mapping[str, Any], records: Mapping[str, Mapping[str, Any]]) -> List[str]:
    """Withheld assets a derived asset is rebuilt from (empty: rebuilt in memory)."""
    deps: List[str] = []
    ser = smeta.get("stable_exit_repair")
    if isinstance(ser, Mapping):
        for key in ("source_asset_id", "stable_asset_id"):
            dep = str(ser.get(key) or "")
            if not dep or records.get(dep, {}).get("distribution") not in {"withheld", "public"}:
                raise ValueError(f"stable_exit_repair {key} {dep!r} is not in the release manifest")
            if records[dep]["distribution"] == "withheld":
                deps.append(dep)
        return deps
    repair = smeta.get("trajectory_repair")
    if isinstance(repair, Mapping):
        dep = str(repair.get("source_asset_id") or "")
        if records.get(dep, {}).get("distribution") == "withheld":
            deps.append(dep)
    return deps


def read_shipped_metadata(asset_id: str, skills_root: Path, shipped_root: Path) -> Dict[str, Any]:
    for root in (skills_root, shipped_root):
        path = root / asset_id / "metadata.yaml"
        if path.is_file():
            return _load_yaml(path)
    raise FileNotFoundError(f"metadata.yaml of {asset_id} not found under {skills_root} or {shipped_root}")


def build_plan(
    records: Mapping[str, Mapping[str, Any]],
    selected: Sequence[str],
    *,
    skills_root: Path,
    shipped_root: Path,
    roots: SourceRoots,
) -> Dict[str, Dict[str, Any]]:
    """Plan every selected asset plus the withheld assets it is derived from."""
    plans: Dict[str, Dict[str, Any]] = {}
    queue = list(selected)
    requested = set(selected)
    while queue:
        asset_id = queue.pop(0)
        if asset_id in plans:
            continue
        record = records[asset_id]
        adapter = str(record.get("adapter") or "")
        plan: Dict[str, Any] = {
            "asset_id": asset_id,
            "action_id": record.get("action_id"),
            "adapter": adapter,
            "license_basis": record.get("license_basis"),
            "source_clip": record.get("source_clip"),
            "requested": asset_id in requested,
            "depends_on": [],
            "sources": [],
        }
        plans[asset_id] = plan
        if adapter in UNSUPPORTED_ADAPTERS:
            plan.update(recipe=None, status="unsupported", reason=UNSUPPORTED_ADAPTERS[adapter])
            continue
        recipe = RECIPES.get(adapter)
        if recipe is None:
            plan.update(recipe=None, status="unsupported", reason=f"no recipe for adapter {adapter!r}")
            continue
        plan["recipe"] = recipe
        try:
            metadata = read_shipped_metadata(asset_id, skills_root, shipped_root)
        except (OSError, ValueError) as exc:
            plan.update(status="blocked", reason=str(exc))
            continue
        smeta = dict((metadata.get("source") or {}).get("metadata") or {})
        plan["steps"] = _describe_steps(recipe, smeta)
        try:
            deps = _repair_dependency(smeta, records)
        except ValueError as exc:
            plan.update(status="blocked", reason=str(exc))
            continue
        plan["depends_on"] = deps
        queue.extend(deps)
        if not deps:
            plan["sources"] = plan_sources(recipe, record, metadata, roots)
        missing = [s for s in plan["sources"] if not s.get("found")]
        plan["status"] = "missing_source" if missing else "ready"
        if missing:
            plan["reason"] = "; ".join(str(s.get("problem")) for s in missing)
    # A derived asset is only as ready as the assets it is built from.
    changed = True
    while changed:
        changed = False
        for plan in plans.values():
            if plan.get("status") != "ready":
                continue
            blocked = [d for d in plan["depends_on"] if plans[d].get("status") != "ready"]
            if blocked:
                plan["status"] = "missing_source"
                plan["reason"] = "depends on " + ", ".join(
                    f"{d} ({plans[d].get('status')})" for d in blocked
                )
                changed = True
    return plans


def _describe_steps(recipe: str, smeta: Mapping[str, Any]) -> List[str]:
    if "stable_exit_repair" in smeta:
        return ["load regenerated source and stable assets", "append_stable_exit"]
    steps = {
        "gmt_motion_library": ["QposClipAdapter.convert(<gmt-root>/assets/motions/<clip>.pkl)"],
        "lafan1_g1_csv": ["load_lafan1_g1_csv", "slice source frames", "make_lafan1_skill_from_rows"],
        "openhe_g1_joblib": ["normalize_openhe_clip", "RobotQposClipAdapter.convert"],
        "amass_smplx_gmr": ["GMR SMPL-X retarget (run_headless_retarget.py)", "GMRRetargetAdapter post-processing"],
    }[recipe]
    if "temporal_normalization" in smeta:
        steps = steps + ["normalize_skill_fps"]
    if "trajectory_repair" in smeta:
        steps = steps + ["repair_for_tracker"]
    return steps + ["write payload", "write_g1_29_representation"]


def dependency_levels(plans: Mapping[str, Mapping[str, Any]], asset_ids: Iterable[str]) -> List[List[str]]:
    level: Dict[str, int] = {}

    def depth(asset_id: str, stack: Tuple[str, ...] = ()) -> int:
        if asset_id in level:
            return level[asset_id]
        if asset_id in stack:
            raise ValueError(f"dependency cycle through {asset_id}")
        deps = list(plans[asset_id].get("depends_on") or [])
        value = 1 + max((depth(d, stack + (asset_id,)) for d in deps), default=-1)
        level[asset_id] = value
        return value

    wanted = list(asset_ids)
    for asset_id in wanted:
        depth(asset_id)
    levels: List[List[str]] = []
    for asset_id in wanted:
        while len(levels) <= level[asset_id]:
            levels.append([])
        levels[level[asset_id]].append(asset_id)
    return levels


# ------------------------------------------------------------------- rebuilding


def _role(metadata: Mapping[str, Any]):
    from source_adapter.skill import SkillRole

    role = dict(metadata.get("role") or {})
    return SkillRole(
        skill_type=str(role.get("skill_type", "locomotion")),
        recovery_tag=str(role.get("recovery_tag", "normal")),
        target_safe_state=role.get("target_safe_state"),
    )


def _identity(metadata: Mapping[str, Any]) -> Tuple[str, str]:
    identity = dict(metadata.get("identity") or {})
    name = str(identity.get("name") or identity.get("action_id"))
    return name, str(identity.get("action_id") or name)


def _check_source_hash(path: Path, expected: Optional[str], warnings: List[str]) -> None:
    if expected and sha256_file(path) != expected:
        warnings.append(
            f"{path.name}: SHA-256 differs from the file that built the release asset; the "
            "rebuilt payload is unlikely to match"
        )


def _build_gmt(task: Mapping[str, Any], warnings: List[str]):
    from source_adapter.qpos.qpos_clip import QposClipAdapter
    from task_plan.skill_registry import SkillSpec

    source = task["sources"][0]
    path = Path(source["path"])
    _check_source_hash(path, source.get("expected_sha256"), warnings)
    name, _ = _identity(task["metadata"])
    spec = SkillSpec(action_id=name, motion_file=path.name, description="")
    return QposClipAdapter(motions_root=str(path.parent)).convert(spec, _role(task["metadata"]))


def _build_lafan1(task: Mapping[str, Any], warnings: List[str]):
    from source_adapter.qpos.lafan1_csv_clip import load_lafan1_g1_csv, make_lafan1_skill_from_rows

    metadata = task["metadata"]
    smeta = metadata["source"]["metadata"]
    path = Path(task["sources"][0]["path"])
    raw = load_lafan1_g1_csv(path)
    start = int(smeta["source_frame_start"])
    end = int(smeta["source_frame_end"])
    if end > raw.shape[0]:
        raise ValueError(f"{path}: has {raw.shape[0]} frames, the asset needs frames {start}:{end}")
    rows = raw[start:end]
    expected_shape = list(smeta.get("csv_shape") or [])
    if expected_shape and [int(v) for v in rows.shape] != [int(v) for v in expected_shape]:
        raise ValueError(f"{path}: segment shape {list(rows.shape)} != recorded {expected_shape}")
    name, _ = _identity(metadata)
    return make_lafan1_skill_from_rows(
        name=name,
        raw_rows=rows,
        original_asset=str(metadata["source"].get("original_asset") or path),
        source_frame_start=start,
        source_frame_end=end,
        description=str((metadata.get("semantics") or {}).get("description") or ""),
        role=_role(metadata),
        segment_source=str(smeta.get("segment_source") or "non_overlapping_lafan1_window"),
    )


def _build_openhe(task: Mapping[str, Any], warnings: List[str], workdir: Path):
    from source_adapter.qpos.openhe_g1_onboardbench import normalize_openhe_clip
    from source_adapter.qpos.robot_qpos_clip import RobotQposClipAdapter
    from task_plan.skill_registry import SkillSpec

    metadata = task["metadata"]
    smeta = metadata["source"]["metadata"]
    name, _ = _identity(metadata)
    normalized = normalize_openhe_clip(
        Path(task["sources"][0]["path"]),
        normalized_root=workdir,
        dataset_revision=str(smeta.get("source_dataset_revision") or ""),
        normalized_name=name,
    )
    if normalized.get("status") != "normalized":
        raise ValueError(f"OpenHE normalization failed: {normalized.get('failure_reason')}")
    recorded_clip = smeta.get("source_clip_id")
    if recorded_clip and normalized.get("source_clip_id") != recorded_clip:
        warnings.append(
            f"OpenHE clip id {normalized.get('source_clip_id')!r} != recorded {recorded_clip!r}"
        )
    spec = SkillSpec(
        action_id=name,
        motion_file=str(normalized["normalized_path"]),
        fps=float(smeta.get("fps") or 30.0),
        description="",
    )
    return RobotQposClipAdapter(motions_root=str(workdir)).convert(spec, _role(metadata))


@contextlib.contextmanager
def _gmr_pipeline_as_recorded(diagnostics: Mapping[str, Any]) -> Iterator[None]:
    """Run GMRRetargetAdapter with only the post-processing the asset records.

    Physical refinement (refine_gmr_reference) was added after the withheld AMASS
    assets were built; trajectory conditioning is absent from the earliest ones.
    A stage the asset's diagnostics do not record is skipped.
    """
    from source_adapter.diffusion import gmr_retarget

    saved_refine = gmr_retarget.refine_gmr_reference
    saved_condition = gmr_retarget.GMRRetargetAdapter._condition_amass_trajectory
    if "physical_refinement" not in diagnostics:
        gmr_retarget.refine_gmr_reference = lambda qpos, **_: (  # type: ignore[assignment]
            np.asarray(qpos, dtype=np.float32),
            {"applied": False, "reason": "not recorded for this asset"},
        )
    if not diagnostics.get("trajectory_conditioning"):
        gmr_retarget.GMRRetargetAdapter._condition_amass_trajectory = (  # type: ignore[assignment]
            lambda self, qpos, **_: (qpos, {"enabled": False, "reason": "not recorded for this asset"})
        )
    try:
        yield
    finally:
        gmr_retarget.refine_gmr_reference = saved_refine
        gmr_retarget.GMRRetargetAdapter._condition_amass_trajectory = saved_condition


def _close(a: Any, b: Any, tol: float = 1e-6) -> bool:
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a) == set(b) and all(_close(a[k], b[k], tol) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(b)))
    return a == b


def _build_amass_gmr(task: Mapping[str, Any], warnings: List[str]):
    from source_adapter.diffusion.gmr_retarget import GMRRetargetAdapter

    metadata = task["metadata"]
    diagnostics = dict((metadata.get("semantics") or {}).get("diagnostics") or {})
    roots = task["roots"]
    gmr_root = Path(roots["gmr_root"])
    adapter = GMRRetargetAdapter(
        repo_root=REPO_ROOT,
        gmr_root=gmr_root,
        gmr_python=Path(roots["gmr_python"]),
        smplx_body_model_path=Path(roots["smplx_model_root"]),
        worker_count=0,
        smplx_device=str(roots.get("smplx_device") or "cpu"),
    )
    # The adapter resolves the IK table under <repo>/third_party/GMR; use the given checkout.
    adapter.ik_config_by_source_format["amass_smplx"] = (
        gmr_root / "general_motion_retargeting" / "ik_configs" / "smplx_to_g1.json"
    )
    name, _ = _identity(metadata)
    with _gmr_pipeline_as_recorded(diagnostics):
        converted = adapter.retarget(
            source_motion=Path(task["sources"][0]["path"]),
            source_format="amass_smplx",
            skill_name=name,
        )
    if converted.get("status") != "ok":
        raise ValueError(f"GMR retarget failed: {converted.get('reason')}: {converted.get('diagnostics')}")
    motion = converted["skill"]
    motion.role = _role(metadata)
    produced = dict((motion.semantic_metadata or {}).get("diagnostics") or {})
    recorded_summary = dict((diagnostics.get("gmr_backend") or {}).get("summary") or {})
    produced_summary = dict((produced.get("gmr_backend") or {}).get("summary") or {})
    for key in ("frames_loaded", "human_height", "qpos_shape", "gender"):
        if key in recorded_summary and not _close(produced_summary.get(key), recorded_summary[key]):
            warnings.append(
                f"GMR {key} {produced_summary.get(key)!r} != recorded {recorded_summary[key]!r} "
                "(different AMASS file, SMPL-X model or GMR version)"
            )
    if diagnostics.get("trajectory_conditioning") and not _close(
        produced.get("trajectory_conditioning"), diagnostics["trajectory_conditioning"]
    ):
        warnings.append("trajectory conditioning parameters differ from the recorded ones")
    return motion


def _base_motion(task: Mapping[str, Any], warnings: List[str], workdir: Path):
    recipe = task["recipe"]
    if recipe == "gmt_motion_library":
        return _build_gmt(task, warnings)
    if recipe == "lafan1_g1_csv":
        return _build_lafan1(task, warnings)
    if recipe == "openhe_g1_joblib":
        return _build_openhe(task, warnings, workdir)
    if recipe == "amass_smplx_gmr":
        return _build_amass_gmr(task, warnings)
    raise ValueError(f"unknown recipe {recipe}")


def _repair_profile(block: Mapping[str, Any], warnings: List[str]) -> Dict[str, Any]:
    from source_adapter.trajectory_repair import REPAIR_PROFILES

    profile = {k: block[k] for k in REPAIR_PROFILE_KEYS if block.get(k) is not None}
    if not any(dict(p) == profile for p in REPAIR_PROFILES):
        warnings.append(f"repair profile {profile} is not one of the current REPAIR_PROFILES")
    return profile


def build_motion(task: Mapping[str, Any], warnings: List[str], workdir: Path):
    """Rebuild the Skill of one withheld asset exactly as its metadata records."""
    from source_adapter.skill import load_skill, normalize_skill_fps
    from source_adapter.trajectory_repair import append_stable_exit, repair_for_tracker

    metadata = task["metadata"]
    smeta = dict(metadata["source"].get("metadata") or {})
    skills_root = str(task["skills_root"])
    if "stable_exit_repair" in smeta:
        block = smeta["stable_exit_repair"]
        source = load_skill(skills_root, str(block["source_asset_id"]))
        stable = load_skill(skills_root, str(block["stable_asset_id"]))
        retained = int(block.get("retained_source_frames") or source.num_frames)
        return append_stable_exit(
            source,
            stable,
            source_end_frame=retained if retained < source.num_frames else None,
            duration_s=float(block["duration_s"]),
            hold_s=float(block["hold_s"]),
            coast_fraction=float(block["coast_fraction"]),
        )
    repair = smeta.get("trajectory_repair")
    if isinstance(repair, Mapping):
        source_id = str(repair.get("source_asset_id") or "")
        if source_id in task["depends_on"]:
            source = load_skill(skills_root, source_id)
        else:
            # The unrepaired candidate was never released: rebuild it in memory.
            source = _base_motion(task, warnings, workdir)
            if "temporal_normalization" in smeta:
                normalize_skill_fps(source)
            name, action_id = _identity(metadata)
            source.name, source.action_id, source.asset_id = name, action_id, source_id or None
        recorded = repair.get("source_frames")
        if recorded is not None and int(recorded) != source.num_frames:
            warnings.append(
                f"repair source has {source.num_frames} frames, recorded {int(recorded)}"
            )
        return repair_for_tracker(source, _repair_profile(repair, warnings))
    motion = _base_motion(task, warnings, workdir)
    if "temporal_normalization" in smeta:
        normalize_skill_fps(motion)
    return motion


def _payload_paths(entry_dir: Path, relpaths: Iterable[str]) -> List[Path]:
    paths = []
    for relpath in relpaths:
        posix = PurePosixPath(relpath)
        if posix.is_absolute() or ".." in posix.parts or relpath in SHIPPED_FILES:
            raise ValueError(f"refusing to write {relpath!r}")
        paths.append(entry_dir / relpath)
    return paths


def clear_payload(entry_dir: Path, relpaths: Iterable[str]) -> None:
    """Remove stale payload files listed in the manifest; shipped files are never touched."""
    for path in _payload_paths(entry_dir, relpaths):
        if path.is_file() or path.is_symlink():
            path.unlink()


def write_payload(
    entry_dir: Path,
    motion: Any,
    withheld_files: Mapping[str, str],
    fingerprints: Mapping[str, Any],
) -> List[str]:
    """Write the payload files the manifest lists for one asset; return notes."""
    from source_adapter.g1_representation import write_g1_29_representation

    relpaths = set(withheld_files)
    _payload_paths(entry_dir, relpaths)
    notes: List[str] = []
    clear_payload(entry_dir, relpaths)
    for name, value in (("qpos", motion.qpos), ("qvel", motion.qvel)):
        if f"{name}.npy" in relpaths:
            np.save(entry_dir / f"{name}.npy", np.asarray(value, dtype=np.float32))
    if "features.npz" in relpaths:
        create_system = (fingerprints.get("features.npz") or {}).get("zip_create_system")
        write_npz(entry_dir / "features.npz", motion.features, create_system)
    if "local_body_pos.npy" in relpaths:
        if motion.local_body_pos is None:
            raise ValueError("the manifest lists local_body_pos.npy but the rebuilt motion has none")
        np.save(entry_dir / "local_body_pos.npy", np.asarray(motion.local_body_pos, dtype=np.float32))
    elif motion.local_body_pos is not None:
        notes.append("rebuilt motion has local_body_pos; not written (not part of this asset)")
    if any(r.startswith("representations/g1_29/") for r in relpaths):
        write_g1_29_representation(entry_dir)
    unwritten = sorted(r for r in relpaths if not (entry_dir / r).is_file())
    if unwritten:
        raise ValueError(f"no rule writes {unwritten}")
    return notes


def seed_shipped_files(asset_id: str, skills_root: Path, shipped_root: Path) -> None:
    """Copy the public files of an asset into a scratch library that lacks them."""
    target = skills_root / asset_id
    if (target / "metadata.yaml").is_file() or skills_root.resolve() == shipped_root.resolve():
        return
    target.mkdir(parents=True, exist_ok=True)
    for name in sorted(SHIPPED_FILES):
        source = shipped_root / asset_id / name
        if source.is_file() and not (target / name).exists():
            shutil.copy2(source, target / name)


def regenerate_asset(task: Dict[str, Any]) -> Dict[str, Any]:
    """Worker: rebuild one asset, write its payload and verify every file."""
    _bootstrap_repo_imports()
    asset_id = task["asset_id"]
    entry_dir = Path(task["skills_root"]) / asset_id
    warnings: List[str] = []
    result: Dict[str, Any] = {"asset_id": asset_id}
    shipped_before = {
        name: sha256_file(entry_dir / name) for name in sorted(SHIPPED_FILES) if (entry_dir / name).is_file()
    }
    try:
        with tempfile.TemporaryDirectory(prefix="regen_withheld_") as tmp, _working_directory(REPO_ROOT):
            motion = build_motion(task, warnings, Path(tmp))
            notes = write_payload(
                entry_dir, motion, task["record"]["withheld_files"], task["record"].get(FINGERPRINT_KEY) or {}
            )
        result["status"] = "regenerated"
        if notes:
            result["notes"] = notes
    except Exception as exc:  # noqa: BLE001 - report the failure and keep going
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()[-6000:]
    shipped_after = {
        name: sha256_file(entry_dir / name) for name in sorted(SHIPPED_FILES) if (entry_dir / name).is_file()
    }
    if shipped_after != shipped_before:
        raise RuntimeError(f"{asset_id}: a shipped file changed during regeneration")
    if warnings:
        result["warnings"] = warnings
    tolerance = Tolerance(**task["tolerance"])
    reference_root = Path(task["reference_root"]) if task.get("reference_root") else None
    result.update(verify_asset(entry_dir, task["record"], reference_root=reference_root, tolerance=tolerance))
    if result["status"] == "failed":
        result["verdict"] = "failed"
    return result


# ------------------------------------------------------------------- selection


def select_assets(
    records: Mapping[str, Mapping[str, Any]],
    *,
    only: Sequence[str] = (),
    license_basis: Sequence[str] = (),
    adapters: Sequence[str] = (),
) -> List[str]:
    withheld = [a for a, r in records.items() if r.get("distribution") == "withheld"]
    selected = list(withheld)
    if only:
        wanted = {item.strip() for value in only for item in value.split(",") if item.strip()}
        by_action: Dict[str, List[str]] = {}
        for asset_id in withheld:
            by_action.setdefault(str(records[asset_id].get("action_id")), []).append(asset_id)
        chosen = set()
        unknown = []
        for item in sorted(wanted):
            if item in records and records[item].get("distribution") == "withheld":
                chosen.add(item)
            elif item in by_action:
                chosen.update(by_action[item])
            elif item in records:
                unknown.append(f"{item} (distribution {records[item].get('distribution')})")
            else:
                unknown.append(item)
        if unknown:
            raise SystemExit("not withheld asset or action ids: " + ", ".join(unknown))
        selected = [a for a in selected if a in chosen]
    if license_basis:
        keys = [value.lower() for value in license_basis]
        selected = [
            a
            for a in selected
            if any(str(records[a].get("license_basis") or "").lower().startswith(k) for k in keys)
        ]
    if adapters:
        selected = [a for a in selected if str(records[a].get("adapter")) in set(adapters)]
    return sorted(selected)


# ------------------------------------------------------------------- reporting


def _environment() -> Dict[str, Any]:
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "numpy": np.__version__,
    }
    for module in ("scipy", "yaml", "mujoco", "torch"):
        try:
            imported = __import__(module)
            info[module] = getattr(imported, "__version__", "unknown")
        except Exception:  # noqa: BLE001
            continue
    return info


def summarize(results: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_verdict: Dict[str, int] = {}
    by_adapter: Dict[str, Dict[str, int]] = {}
    files: Dict[str, int] = {}
    largest = {"max_abs_diff": 0.0, "max_abs_diff_lower_bound": 0.0}
    unproven_assets = 0
    fingerprint_files = 0
    for row in results:
        verdict = str(row.get("verdict") or row.get("status"))
        by_verdict[verdict] = by_verdict.get(verdict, 0) + 1
        adapter = by_adapter.setdefault(str(row.get("adapter")), {})
        adapter[verdict] = adapter.get(verdict, 0) + 1
        if row.get("equivalence_proven") is False:
            unproven_assets += 1
        for info in dict(row.get("files") or {}).values():
            files[info["status"]] = files.get(info["status"], 0) + 1
            fingerprint_files += int(_fingerprint_judged(info))
            for key in largest:
                if key in info:
                    largest[key] = max(largest[key], float(info[key]))
    return {
        "assets": len(results),
        "by_verdict": by_verdict,
        "by_adapter": by_adapter,
        "files_by_status": files,
        # measured exactly against --reference-root
        "largest_max_abs_diff": largest["max_abs_diff"],
        # implied by the manifest fingerprints; the true difference can be larger
        "largest_max_abs_diff_lower_bound": largest["max_abs_diff_lower_bound"],
        "files_judged_by_fingerprint": fingerprint_files,
        "equivalent_assets_not_proven": unproven_assets,
    }


def _print_summary(mode: str, summary: Mapping[str, Any], report_path: Optional[Path]) -> None:
    print(f"[{mode}] {summary['assets']} assets")
    for verdict, count in sorted(summary["by_verdict"].items()):
        print(f"  {verdict:30s} {count}")
    if summary.get("files_by_status"):
        print("  files: " + ", ".join(f"{k}={v}" for k, v in sorted(summary["files_by_status"].items())))
    for adapter, counts in sorted(summary["by_adapter"].items()):
        print(f"  {adapter}: " + ", ".join(f"{k}={v}" for k, v in sorted(counts.items())))
    if summary.get("largest_max_abs_diff"):
        print(f"  largest max |diff| against --reference-root: {summary['largest_max_abs_diff']:.3g}")
    if summary.get("files_judged_by_fingerprint"):
        print(
            f"  note: {summary['files_judged_by_fingerprint']} files of "
            f"{summary['equivalent_assets_not_proven']} assets were judged equivalent from the manifest "
            "fingerprints only (necessary, not sufficient: a difference confined to a few elements "
            "can pass); only --reference-root measures max |diff| exactly"
        )
    if report_path is not None:
        print(f"report: {report_path}")


def _write_report(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=1, default=str) + "\n", encoding="utf-8")
    os.replace(temporary, path)


# ------------------------------------------------------------------- commands


def command_write_fingerprints(
    manifest_path: Path, records: Mapping[str, Mapping[str, Any]], selected: Sequence[str], reference_root: Path
) -> int:
    """Owner tool: record fingerprints of the original payloads in the manifest."""
    fingerprints: Dict[str, Dict[str, Any]] = {}
    for asset_id in selected:
        record = records[asset_id]
        entry_dir = reference_root / asset_id
        for relpath, expected in dict(record["withheld_files"]).items():
            path = entry_dir / relpath
            if not path.is_file() or sha256_file(path) != expected:
                raise SystemExit(f"{path}: missing or SHA-256 differs from the manifest; not writing")
        fingerprints[asset_id] = asset_fingerprints(entry_dir, record["withheld_files"])
    text = manifest_path.read_text(encoding="utf-8")
    updated = insert_fingerprints(text, fingerprints)
    temporary = manifest_path.with_name(manifest_path.name + ".tmp")
    temporary.write_text(updated, encoding="utf-8")
    os.replace(temporary, manifest_path)
    print(f"wrote fingerprints of {len(fingerprints)} assets into {manifest_path}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="plan only: report rebuildable assets and missing sources")
    mode.add_argument("--verify-only", action="store_true", help="verify payload files already present; rebuild nothing")
    mode.add_argument(
        "--write-fingerprints",
        action="store_true",
        help="owner tool: store fingerprints of the original payloads (--reference-root) in --manifest",
    )
    parser.add_argument("--gmt-root", type=Path, help="checkout of github.com/zixuan417/humanoid-general-motion-tracking")
    parser.add_argument("--lafan1-root", type=Path, help="checkout of huggingface.co/datasets/lvhaidong/LAFAN1_Retargeting_Dataset")
    parser.add_argument("--openhe-root", type=Path, help="checkout of huggingface.co/datasets/openhe/g1-retargeted-motions")
    parser.add_argument("--amass-root", type=Path, help="AMASS SMPL-X N (stageii) root holding ACCAD/, BMLmovi/, ...")
    parser.add_argument("--gmr-root", type=Path, help="checkout of github.com/YanjieZe/GMR (AMASS assets only)")
    parser.add_argument("--gmr-python", type=Path, help="python of the isolated GMR environment (AMASS assets only)")
    parser.add_argument("--smplx-model-root", type=Path, help="directory holding smplx/SMPLX_*.npz body models (AMASS only)")
    parser.add_argument("--smplx-device", choices=("cpu", "cuda", "auto"), default="cpu")
    parser.add_argument("--only", action="append", default=[], help="asset_id or action_id (repeatable, comma-separated)")
    parser.add_argument("--license-basis", action="append", default=[], help="AMASS, LAFAN1 or GMT (prefix, repeatable)")
    parser.add_argument("--adapter", action="append", default=[], help="manifest adapter name (repeatable)")
    parser.add_argument("--skills-root", type=Path, default=DEFAULT_SKILLS_ROOT, help="library to write into (default: %(default)s)")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST, help="release manifest (default: %(default)s)")
    parser.add_argument(
        "--reference-root",
        type=Path,
        help="directory <asset_id>/<file> with original payloads: exact max-abs-diff comparison (owner use)",
    )
    parser.add_argument("--atol", type=float, default=DEFAULT_ATOL, help="absolute tolerance (default: %(default)s)")
    parser.add_argument("--rtol", type=float, default=DEFAULT_RTOL, help="tolerance relative to the array's max |value| (default: %(default)s)")
    parser.add_argument("--jobs", type=int, default=1, help="parallel worker processes (default: 1)")
    parser.add_argument("--report", type=Path, default=Path("regeneration_report.json"), help="JSON report path (default: %(default)s)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    if args.jobs < 1:
        raise SystemExit("--jobs must be >= 1")
    manifest_path = args.manifest.resolve()
    _, records = load_manifest(manifest_path)
    selected = select_assets(
        records, only=args.only, license_basis=args.license_basis, adapters=args.adapter
    )
    if not selected:
        raise SystemExit("no withheld asset matches the selection")
    if args.write_fingerprints:
        if args.reference_root is None:
            raise SystemExit("--write-fingerprints needs --reference-root with the original payloads")
        return command_write_fingerprints(manifest_path, records, selected, args.reference_root.resolve())

    skills_root = args.skills_root.resolve()
    shipped_root = DEFAULT_SKILLS_ROOT
    tolerance = Tolerance(args.atol, args.rtol)
    reference_root = args.reference_root.resolve() if args.reference_root else None
    report: Dict[str, Any] = {
        "schema": REPORT_SCHEMA,
        "generated": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "command": [sys.executable, *sys.argv],
        "mode": "dry_run" if args.dry_run else "verify_only" if args.verify_only else "regenerate",
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "skills_root": str(skills_root),
        "reference_root": str(reference_root) if reference_root else None,
        "tolerance": tolerance.as_dict(),
        "environment": _environment(),
    }

    if args.verify_only:
        results = []
        for asset_id in selected:
            record = records[asset_id]
            row = {
                "asset_id": asset_id,
                "action_id": record.get("action_id"),
                "adapter": record.get("adapter"),
                "license_basis": record.get("license_basis"),
            }
            row.update(verify_asset(skills_root / asset_id, record, reference_root=reference_root, tolerance=tolerance))
            results.append(row)
        report["assets"] = results
        report["summary"] = summarize(results)
        _write_report(args.report, report)
        _print_summary("verify-only", report["summary"], args.report)
        bad = {DIFFERENT, MISSING}
        return 1 if any(r["verdict"] in bad for r in results) else 0

    roots = SourceRoots(
        gmt_root=args.gmt_root.resolve() if args.gmt_root else None,
        lafan1_root=args.lafan1_root.resolve() if args.lafan1_root else None,
        openhe_root=args.openhe_root.resolve() if args.openhe_root else None,
        amass_root=args.amass_root.resolve() if args.amass_root else None,
        gmr_root=args.gmr_root.resolve() if args.gmr_root else None,
        gmr_python=args.gmr_python.absolute() if args.gmr_python else None,
        smplx_model_root=args.smplx_model_root.resolve() if args.smplx_model_root else None,
        smplx_device=args.smplx_device,
    )
    report["inputs"] = roots.as_dict()
    plans = build_plan(records, selected, skills_root=skills_root, shipped_root=shipped_root, roots=roots)
    if args.dry_run:
        rows = list(plans.values())
        report["assets"] = rows
        counts: Dict[str, int] = {}
        for row in rows:
            counts[row["status"]] = counts.get(row["status"], 0) + 1
        report["summary"] = {
            "assets": len(rows),
            "by_verdict": counts,
            "by_adapter": {
                adapter: {
                    status: sum(1 for r in rows if r["adapter"] == adapter and r["status"] == status)
                    for status in sorted({r["status"] for r in rows if r["adapter"] == adapter})
                }
                for adapter in sorted({r["adapter"] for r in rows})
            },
        }
        _write_report(args.report, report)
        _print_summary("dry-run", report["summary"], args.report)
        return 0

    runnable = [a for a, p in plans.items() if p["status"] == "ready"]
    results: List[Dict[str, Any]] = [
        {**plans[a], "verdict": plans[a]["status"]} for a in plans if plans[a]["status"] != "ready"
    ]
    done: Dict[str, Dict[str, Any]] = {}
    for level in dependency_levels(plans, runnable):
        tasks = []
        for asset_id in level:
            failed_deps = [d for d in plans[asset_id]["depends_on"] if done.get(d, {}).get("status") != "regenerated"]
            if failed_deps:
                done[asset_id] = {
                    **plans[asset_id],
                    "status": "skipped",
                    "verdict": "skipped",
                    "reason": "dependency failed: " + ", ".join(failed_deps),
                }
                continue
            seed_shipped_files(asset_id, skills_root, shipped_root)
            tasks.append(
                {
                    "asset_id": asset_id,
                    "recipe": plans[asset_id]["recipe"],
                    "record": dict(records[asset_id]),
                    "metadata": read_shipped_metadata(asset_id, skills_root, shipped_root),
                    "sources": plans[asset_id]["sources"],
                    "depends_on": plans[asset_id]["depends_on"],
                    "skills_root": str(skills_root),
                    "roots": roots.as_dict(),
                    "tolerance": tolerance.as_dict(),
                    "reference_root": str(reference_root) if reference_root else None,
                }
            )
        if args.jobs == 1 or len(tasks) <= 1:
            outputs = [regenerate_asset(task) for task in tasks]
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.jobs) as pool:
                outputs = list(pool.map(regenerate_asset, tasks))
        for output in outputs:
            asset_id = output["asset_id"]
            done[asset_id] = {**plans[asset_id], **output}
            print(f"{asset_id} {plans[asset_id]['adapter']}: {done[asset_id].get('verdict')}", flush=True)
    results.extend(done.values())
    results.sort(key=lambda row: row["asset_id"])
    report["assets"] = results
    report["summary"] = summarize(results)
    _write_report(args.report, report)
    _print_summary("regenerate", report["summary"], args.report)
    bad = {DIFFERENT, MISSING, "failed"}
    return 1 if any(r.get("verdict") in bad for r in results if r.get("status") != "unsupported") else 0


if __name__ == "__main__":
    raise SystemExit(main())
