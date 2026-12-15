"""Validate the files actually published by the official UniAct release."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / "external_baselines/uniact/checkpoints"
OUTPUT = ROOT / "experiments/main_table/results/uniact_release_validation.json"
PUBLISHED = [
    CHECKPOINTS / "decoder.pt",
    CHECKPOINTS / "policy.pt",
    *sorted((CHECKPOINTS / "motion-genorator").glob("*")),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(256 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    assert len(PUBLISHED) == 13 and all(path.is_file() and path.stat().st_size for path in PUBLISHED)
    index = json.loads(
        (CHECKPOINTS / "motion-genorator/model.safetensors.index.json").read_text()
    )
    missing = sorted({
        name for name in index["weight_map"].values()
        if not (CHECKPOINTS / "motion-genorator" / name).is_file()
    })
    decoder = torch.jit.load(CHECKPOINTS / "decoder.pt", map_location="cpu").eval()
    policy = torch.jit.load(CHECKPOINTS / "policy.pt", map_location="cpu").eval()
    with torch.inference_mode():
        policy_output = policy(torch.zeros(1, 151))
    result = {
        "status": "published_files_verified_motion_generator_incomplete",
        "published_files": [str(path.relative_to(ROOT)).replace("\\", "/") for path in PUBLISHED],
        "hashes": {
            str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
            for path in PUBLISHED
        },
        "missing_weight_shards": missing,
        "missing_weight_bytes": index["metadata"]["total_size"],
        "decoder_schema": str(decoder.forward.schema),
        "policy_schema": str(policy.forward.schema),
        "policy_output_shape": list(policy_output.shape),
        "torch_version": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    assert missing == [
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    ]
    OUTPUT.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
