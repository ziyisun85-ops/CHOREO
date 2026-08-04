"""Cache the 100 Table 1 text labels for OMG's frozen motion-language evaluator."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import T5Config, T5EncoderModel, T5Tokenizer


ROOT = Path(__file__).resolve().parents[2]
T5_REVISION = "bed96aab9ee46012a5046386105ee5fd0ac572f0"
T5_SHA256 = "a0e6c24ae12dd1c39e454fede314b20311c9e83e9e785b0141e8586010ef7766"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _drop_file_cache(path: Path) -> None:
    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        with path.open("rb") as stream:
            os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def ensure_encoder_shards(
    model_path: Path,
    shard_root: Path,
    required: set[str],
    source_sha256: str,
    *,
    max_shard_bytes: int = 256 * 1024 * 1024,
) -> list[Path]:
    """Copy required tensors into small safetensors files without mmap'ing the source."""
    manifest_path = shard_root / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        paths = [shard_root / item["name"] for item in manifest["shards"]]
        if (
            manifest.get("source_sha256") == source_sha256
            and manifest.get("max_shard_bytes") == max_shard_bytes
            and set(manifest.get("tensors", [])) == required
            and all(path.is_file() and path.stat().st_size == item["bytes"]
                    for path, item in zip(paths, manifest["shards"]))
        ):
            return paths

    with model_path.open("rb") as source:
        header_length = int.from_bytes(source.read(8), "little")
        header = json.loads(source.read(header_length))
    available = set(header) - {"__metadata__"}
    missing = required - available
    if missing:
        raise KeyError(f"T5-3B checkpoint is missing encoder parameters: {sorted(missing)}")
    data_start = 8 + header_length
    entries = sorted(
        ((name, header[name]) for name in required),
        key=lambda item: int(item[1]["data_offsets"][0]),
    )
    groups: list[list[tuple[str, dict]]] = []
    group: list[tuple[str, dict]] = []
    group_bytes = 0
    for name, spec in entries:
        start, end = map(int, spec["data_offsets"])
        tensor_bytes = end - start
        if group and group_bytes + tensor_bytes > max_shard_bytes:
            groups.append(group)
            group, group_bytes = [], 0
        group.append((name, spec))
        group_bytes += tensor_bytes
    if group:
        groups.append(group)

    shard_root.mkdir(parents=True, exist_ok=True)
    shard_records = []
    with model_path.open("rb") as source:
        for index, tensors in enumerate(groups, 1):
            name = f"encoder-{index:05d}-of-{len(groups):05d}.safetensors"
            path = shard_root / name
            temporary = path.with_suffix(".tmp")
            shard_header: dict[str, dict | dict[str, str]] = {
                "__metadata__": {
                    "source_sha256": source_sha256,
                    "derived": "Table 1 T5 encoder streaming shard",
                }
            }
            target_offset = 0
            for tensor_name, spec in tensors:
                start, end = map(int, spec["data_offsets"])
                shard_header[tensor_name] = {
                    "dtype": spec["dtype"],
                    "shape": spec["shape"],
                    "data_offsets": [target_offset, target_offset + end - start],
                }
                target_offset += end - start
            encoded = json.dumps(
                shard_header, separators=(",", ":"), ensure_ascii=False
            ).encode("utf-8")
            encoded += b" " * ((-len(encoded)) % 8)
            with temporary.open("wb") as target:
                target.write(len(encoded).to_bytes(8, "little"))
                target.write(encoded)
                for _, spec in tensors:
                    start, end = map(int, spec["data_offsets"])
                    source.seek(data_start + start)
                    remaining = end - start
                    while remaining:
                        block = source.read(min(8 * 1024 * 1024, remaining))
                        if not block:
                            raise EOFError("unexpected end of official T5-3B safetensors")
                        target.write(block)
                        remaining -= len(block)
                    if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                        os.posix_fadvise(
                            source.fileno(),
                            data_start + start,
                            end - start,
                            os.POSIX_FADV_DONTNEED,
                        )
                target.flush()
                os.fsync(target.fileno())
                if hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
                    os.posix_fadvise(target.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            os.replace(temporary, path)
            shard_records.append({"name": name, "bytes": path.stat().st_size})

    manifest = {
        "format": "humaskill.table1.t5_encoder_streaming_shards",
        "source": model_path.name,
        "source_sha256": source_sha256,
        "max_shard_bytes": max_shard_bytes,
        "tensors": sorted(required),
        "shards": shard_records,
    }
    temporary = manifest_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, manifest_path)
    return [shard_root / item["name"] for item in shard_records]


def raw_encode_streaming(
    model_root: Path,
    source_sha256: str,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    config = T5Config.from_pretrained(model_root, local_files_only=True)
    with torch.device("meta"):
        model = T5EncoderModel(config)
    model.half()
    required = {
        "shared.weight" if name == "encoder.embed_tokens.weight" else name
        for name, _ in model.named_parameters()
    }
    shards = ensure_encoder_shards(
        model_root / "model.safetensors",
        model_root / "encoder_shards",
        required,
        source_sha256,
    )
    locations = {}
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as weights:
            locations.update({name: shard for name in weights.keys()})

    def load_module(module: nn.Module, prefix: str) -> nn.Module:
        module.to_empty(device="cuda").eval()
        parameters = {prefix + name: parameter for name, parameter in module.named_parameters()}
        by_shard: dict[Path, list[str]] = {}
        for name in parameters:
            by_shard.setdefault(locations[name], []).append(name)
        for shard, names in by_shard.items():
            with safe_open(shard, framework="pt", device="cpu") as weights:
                for name in names:
                    parameters[name].data.copy_(
                        weights.get_tensor(name).to(
                            device="cuda", dtype=parameters[name].dtype
                        )
                    )
            _drop_file_cache(shard)
        return module

    device = torch.device("cuda")
    input_ids = input_ids.to(device)
    attention_mask = attention_mask.to(device)
    embedding = load_module(model.shared, "shared.")
    hidden_states = embedding(input_ids)
    model.shared = nn.Embedding(1, 1, device="meta")
    model.encoder.embed_tokens = None
    del embedding
    torch.cuda.empty_cache()

    causal_mask = attention_mask[:, None, None, :].to(hidden_states.dtype)
    causal_mask = (1.0 - causal_mask) * torch.finfo(hidden_states.dtype).min
    cache_position = torch.arange(hidden_states.shape[1], device=device)
    position_bias = None
    for index in range(len(model.encoder.block)):
        block = load_module(model.encoder.block[index], f"encoder.block.{index}.")
        outputs = block(
            hidden_states,
            attention_mask=causal_mask,
            position_bias=position_bias,
            use_cache=False,
            output_attentions=False,
            return_dict=True,
            cache_position=cache_position,
        )
        hidden_states, position_bias = outputs[:2]
        model.encoder.block[index] = nn.Identity()
        del block, outputs
        torch.cuda.empty_cache()

    final_norm = load_module(model.encoder.final_layer_norm, "encoder.final_layer_norm.")
    hidden_states = final_norm(hidden_states)
    mask = attention_mask.to(hidden_states.dtype).unsqueeze(-1)
    pooled = (
        (hidden_states * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
    ).float().cpu()
    del model, final_norm, hidden_states, position_bias, causal_mask
    torch.cuda.empty_cache()
    return pooled


def self_check() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "source.safetensors"
        expected = {
            "a": torch.arange(40, dtype=torch.float32).reshape(10, 4),
            "b": torch.arange(24, dtype=torch.float32).reshape(6, 4),
        }
        save_file(expected, source)
        shards = ensure_encoder_shards(
            source, root / "shards", set(expected), sha256(source), max_shard_bytes=128
        )
        actual = {}
        for shard in shards:
            with safe_open(shard, framework="pt", device="cpu") as weights:
                actual.update({name: weights.get_tensor(name) for name in weights.keys()})
        assert len(shards) == 2
        assert all(torch.equal(actual[name], value) for name, value in expected.items())

        model_root = root / "tiny_t5"
        model_root.mkdir()
        config = T5Config(
            vocab_size=32,
            d_model=16,
            d_ff=32,
            num_layers=2,
            num_heads=4,
            d_kv=4,
            dropout_rate=0.0,
        )
        config.save_pretrained(model_root)
        full = T5EncoderModel(config).half().to("cuda").eval()
        model_path = model_root / "model.safetensors"
        save_file(
            {name: parameter.detach().float().cpu() for name, parameter in full.named_parameters()},
            model_path,
        )
        input_ids = torch.tensor([[1, 2, 3, 0], [4, 5, 0, 0]])
        attention_mask = (input_ids != 0).long()
        with torch.inference_mode():
            hidden = full(
                input_ids=input_ids.to("cuda"),
                attention_mask=attention_mask.to("cuda"),
            ).last_hidden_state
            mask = attention_mask.to("cuda", dtype=hidden.dtype).unsqueeze(-1)
            expected_raw = (
                (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
            ).float().cpu()
        del full, hidden
        torch.cuda.empty_cache()
        actual_raw = raw_encode_streaming(
            model_root, sha256(model_path), input_ids, attention_mask
        )
        assert torch.allclose(actual_raw, expected_raw, atol=2e-3, rtol=2e-3)


def main() -> None:
    model_root = ROOT / "external_baselines/omg/models/t5-3b-local"
    model_path = model_root / "model.safetensors"
    evaluator_path = ROOT / "external_baselines/omg/evaluator/step_004000.pt"
    ontology_path = ROOT / "experiments/main_table/data/action_ontology.yaml"
    output_path = ROOT / "external_baselines/omg/evaluator/table1_label_embeddings.pt"

    self_check()
    model_sha256 = sha256(model_path)
    if model_path.stat().st_size != 11_406_460_256 or model_sha256 != T5_SHA256:
        raise ValueError("official google-t5/t5-3b safetensors size or SHA256 mismatch")
    torch.cuda.reset_peak_memory_stats()
    ontology = yaml.safe_load(ontology_path.read_text(encoding="utf-8"))
    labels = [str(item["canonical_action_id"]) for item in ontology["actions"]]
    captions = [
        str(item["description"]).strip().rstrip(".") + "."
        for item in ontology["actions"]
    ]
    if len(labels) != 100 or len(set(labels)) != 100:
        raise ValueError("Table 1 ontology must contain exactly 100 unique labels")

    checkpoint = torch.load(evaluator_path, map_location="cpu", weights_only=False)
    tokenizer = T5Tokenizer.from_pretrained(model_root, local_files_only=True)
    tokens = tokenizer(
        captions,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=100,
    )
    with torch.inference_mode():
        raw_embeddings = raw_encode_streaming(
            model_root,
            model_sha256,
            tokens["input_ids"],
            tokens["attention_mask"],
        )

    projection = nn.Sequential(nn.Linear(1024, 512), nn.LayerNorm(512))
    projection.load_state_dict(checkpoint["text_proj_state_dict"], strict=True)
    with torch.inference_mode():
        embeddings = F.normalize(projection(raw_embeddings), dim=-1).cpu()
    if tuple(embeddings.shape) != (100, 512) or not torch.isfinite(embeddings).all():
        raise ValueError(f"invalid Table 1 label embedding tensor: {tuple(embeddings.shape)}")

    payload = {
        "format": "humaskill.table1.omg_motion_language_labels",
        "labels": labels,
        "captions": captions,
        "embeddings": embeddings,
        "checkpoint_step": int(checkpoint["step"]),
        "checkpoint_sha256": sha256(evaluator_path),
        "motion_input": "body_pos_local",
        "segment_frames": 60,
        "segment_fps": 30.0,
        "t5_repository": "google-t5/t5-3b",
        "t5_revision": T5_REVISION,
        "t5_model_sha256": T5_SHA256,
        "ontology_sha256": sha256(ontology_path),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    os.replace(temporary, output_path)
    result = {
        "status": "passed",
        "output": str(output_path),
        "output_sha256": sha256(output_path),
        "shape": list(embeddings.shape),
        "finite": bool(torch.isfinite(embeddings).all()),
        "embedding_norm_min": float(embeddings.norm(dim=-1).min()),
        "embedding_norm_max": float(embeddings.norm(dim=-1).max()),
        "checkpoint_step": int(checkpoint["step"]),
        "t5_revision": T5_REVISION,
        "t5_model_sha256": T5_SHA256,
        "gpu_peak_allocated_mib": round(torch.cuda.max_memory_allocated() / 2**20, 2),
    }
    result_path = ROOT / "experiments/main_table/results/omg_evaluator_cache_validation.json"
    result_temporary = result_path.with_suffix(".json.tmp")
    result_temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    os.replace(result_temporary, result_path)
    print(result)


if __name__ == "__main__":
    main()
