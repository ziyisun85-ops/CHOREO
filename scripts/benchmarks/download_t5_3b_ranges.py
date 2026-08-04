"""Resumable official T5-3B download for proxies that stall on 11.4 GB responses."""

from __future__ import annotations

import concurrent.futures
import hashlib
import os
import time
import urllib.request
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "external_baselines/omg/models/t5-3b-local/model.safetensors"
URL = (
    "https://huggingface.co/google-t5/t5-3b/resolve/"
    "bed96aab9ee46012a5046386105ee5fd0ac572f0/model.safetensors?download=true"
)
SIZE = 11_406_460_256
SHA256 = "a0e6c24ae12dd1c39e454fede314b20311c9e83e9e785b0141e8586010ef7766"
CHUNK_SIZE = 64 * 1024 * 1024


def download_chunk(index: int, chunk_dir: Path) -> tuple[int, int]:
    start = index * CHUNK_SIZE
    end = min(SIZE, start + CHUNK_SIZE) - 1
    expected = end - start + 1
    path = chunk_dir / f"{index:04d}.part"
    if path.exists() and path.stat().st_size == expected:
        return index, expected
    temporary = path.with_suffix(".tmp")
    for attempt in range(1, 9):
        try:
            request = urllib.request.Request(
                f"{URL}&chunk={index}&attempt={attempt}",
                headers={"Range": f"bytes={start}-{end}", "User-Agent": "humaskill-table1/1"},
            )
            with urllib.request.urlopen(request, timeout=180) as response, temporary.open("wb") as stream:
                while block := response.read(1024 * 1024):
                    stream.write(block)
            if temporary.stat().st_size != expected:
                raise OSError(f"chunk {index} has {temporary.stat().st_size} bytes, expected {expected}")
            os.replace(temporary, path)
            return index, expected
        except Exception:
            if attempt == 8:
                raise
            time.sleep(5)
    raise AssertionError("unreachable")


def main() -> None:
    if OUTPUT.exists() and OUTPUT.stat().st_size == SIZE:
        print(f"already downloaded: {OUTPUT}")
        return
    chunk_dir = OUTPUT.parent / ".t5_3b_range_chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)
    count = (SIZE + CHUNK_SIZE - 1) // CHUNK_SIZE
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as executor:
        futures = [executor.submit(download_chunk, index, chunk_dir) for index in range(count)]
        completed = 0
        for future in concurrent.futures.as_completed(futures):
            index, size = future.result()
            completed += size
            print(f"chunk={index:04d} complete={completed / SIZE:.1%}", flush=True)

    temporary = OUTPUT.with_suffix(".safetensors.tmp")
    digest = hashlib.sha256()
    with temporary.open("wb") as target:
        for index in range(count):
            path = chunk_dir / f"{index:04d}.part"
            with path.open("rb") as source:
                for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                    target.write(block)
                    digest.update(block)
    if temporary.stat().st_size != SIZE or digest.hexdigest() != SHA256:
        raise ValueError("assembled T5-3B size or SHA256 mismatch")
    os.replace(temporary, OUTPUT)
    for index in range(count):
        (chunk_dir / f"{index:04d}.part").unlink()
    chunk_dir.rmdir()
    print(f"downloaded={OUTPUT} bytes={SIZE} sha256={SHA256}")


if __name__ == "__main__":
    main()
