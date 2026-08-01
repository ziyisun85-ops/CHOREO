from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
import urllib.parse
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REPO = ROOT / "external_baselines/sonic"
G1 = REPO / "gear_sonic/data/robot_model/model_data/g1"
RESULT = ROOT / "experiments/main_table/results/sonic_g1_lfs_validation.json"
REVISION = "4141c34280abb67c82e115342a8720f4a83d750d"
MEDIA_ROOT = f"https://media.githubusercontent.com/media/NVlabs/GR00T-WholeBodyControl/{REVISION}/"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def pointer(path: Path) -> tuple[str, int] | None:
    lines = path.read_text(encoding="ascii", errors="ignore").splitlines()
    if not lines or lines[0] != "version https://git-lfs.github.com/spec/v1":
        return None
    if len(lines) != 3 or not lines[1].startswith("oid sha256:") or not lines[2].startswith("size "):
        raise ValueError(f"invalid LFS pointer: {path}")
    return lines[1].removeprefix("oid sha256:"), int(lines[2].removeprefix("size "))


def validate(entries: list[dict[str, object]]) -> None:
    assert entries, "no SONIC G1 LFS files recorded"
    for entry in entries:
        path = REPO / str(entry["path"])
        assert path.is_relative_to(G1) and path.is_file()
        assert path.stat().st_size == entry["bytes"]
        assert sha256(path) == entry["sha256"]
        assert pointer(path) is None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proxy")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()

    if args.check:
        report = json.loads(RESULT.read_text(encoding="utf-8"))
        validate(report["files"])
        print(json.dumps({"status": "passed", "files": len(report["files"])}, indent=2))
        return 0

    pointers = [(path, value) for path in sorted(G1.rglob("*")) if path.is_file() and (value := pointer(path))]
    assert pointers, "SONIC G1 LFS pointers are already hydrated or absent"
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({"http": args.proxy, "https": args.proxy}) if args.proxy else urllib.request.ProxyHandler()
    )
    entries: list[dict[str, object]] = []
    for index, (path, (expected_sha, expected_size)) in enumerate(pointers, 1):
        relative = path.relative_to(REPO).as_posix()
        url = MEDIA_ROOT + urllib.parse.quote(relative)
        temporary = path.with_suffix(path.suffix + ".lfs.part")
        for attempt in range(1, 6):
            try:
                request = urllib.request.Request(url, headers={"User-Agent": "HumaSkill-Table1"})
                with opener.open(request, timeout=120) as response, temporary.open("wb") as output:
                    while chunk := response.read(1024 * 1024):
                        output.write(chunk)
                if temporary.stat().st_size != expected_size or sha256(temporary) != expected_sha:
                    raise ValueError(f"official LFS hash/size mismatch: {relative}")
                os.replace(temporary, path)
                break
            except Exception:
                temporary.unlink(missing_ok=True)
                if attempt == 5:
                    raise
                time.sleep(attempt)
        entry = {"path": relative, "bytes": expected_size, "sha256": expected_sha, "url": url}
        entries.append(entry)
        print(json.dumps({"status": "verified", "index": index, **entry}, sort_keys=True))

    validate(entries)
    report = {
        "status": "passed",
        "method": "sonic",
        "official_repository": "https://github.com/NVlabs/GR00T-WholeBodyControl",
        "revision": REVISION,
        "files": entries,
        "total_bytes": sum(int(entry["bytes"]) for entry in entries),
    }
    RESULT.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
