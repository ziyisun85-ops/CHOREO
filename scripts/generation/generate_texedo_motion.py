"""Run the released TEXEDO text-to-G1 model in its isolated environment."""
from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import types
from unittest.mock import patch

import numpy as np
import torch
import yaml


ROOT = Path(__file__).resolve().parents[2]
TEXEDO = ROOT / "external/motion_sources/diffusion_models/texedo"
REPO = TEXEDO / "repo"
ASSETS = TEXEDO / "assets"
REVISION = "8c5beb5e18fcf9ce24ff1df61899e731fdae225a"
CHECKPOINT_SHA256 = "5b183e2366b146e40ce470706fb25fcd06f1e748f8a1b5ae65e6ff7667467337"


class _InferenceDataModule:
    njoints = 36

    @staticmethod
    def feats2joints(features):
        return features


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    checkpoint = ASSETS / "generator/epoch=489.ckpt"
    revision = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise RuntimeError(f"TEXEDO source revision mismatch: {revision}")
    if not checkpoint.is_file() or _sha256(checkpoint) != CHECKPOINT_SHA256:
        raise RuntimeError("TEXEDO checkpoint missing or SHA256 mismatch")

    os.environ["TSD_ASSETS"] = str(ASSETS)
    os.environ["TSD_DATA"] = str(output.parent / "unused_data")
    os.environ["TSD_SKIP_METRICS"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    sys.path[:0] = [str(REPO), str(REPO / "generator")]
    os.chdir(REPO / "generator")
    sys.argv = ["demo.py", "--cfg", "configs/config_fsq_multitask.yaml",
                "--cfg_assets", "configs/assets.yaml"]

    from texedo_generator.config import parse_args
    from texedo_generator.models.build_model import build_model
    from utilities.motion_format import FPS, JOINT_NAMES, NFEATS

    # Upstream eagerly imports training metrics even when generation skips them.
    metrics = types.ModuleType("texedo_generator.metrics")
    metrics.BaseMetrics = type("BaseMetrics", (), {})
    sys.modules["texedo_generator.metrics"] = metrics
    from transformers import T5Config, T5ForConditionalGeneration

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    config = parse_args(phase="test")
    config.language_model.default.params.model_path = str(ASSETS / "flan-t5-base")
    # The released checkpoint contains the complete T5 weights. Construct from
    # the official config/tokenizer, then strictly restore every model tensor.
    with patch.object(T5ForConditionalGeneration, "from_pretrained",
                      lambda path, **_: T5ForConditionalGeneration(T5Config.from_pretrained(path))):
        model = build_model(config, _InferenceDataModule())
    for name in ("mGPT", "mGPT.data", "mGPT.data.humanml", "mGPT.data.humanml.utils",
                 "mGPT.data.humanml.utils.word_vectorizer"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["mGPT.data.humanml.utils.word_vectorizer"].WordVectorizer = type(
        "WordVectorizer", (), {})
    state = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)["state_dict"]
    model.load_state_dict(state, strict=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.eval().to(device)
    model.lm.set_sampling_params(temperature=0.9, top_k=50, top_p=0.95)

    with torch.no_grad():
        batch = model.lm.generate_conditional(
            texts=[args.prompt], task="t2m", stage="test", tasks=None)
    ids = [int(token) for token in batch[0].tolist()
           if 0 <= int(token) < model.lm.m_codebook_size]
    if not ids:
        raise RuntimeError("TEXEDO returned no motion tokens")
    with torch.no_grad():
        raw = model.vae.decode(torch.tensor(ids, dtype=torch.long, device=device)[None]).squeeze(0).cpu().numpy()
    if raw.ndim != 2 or raw.shape[1] != NFEATS or len(raw) < 2 or not np.isfinite(raw).all():
        raise ValueError(f"TEXEDO returned invalid G1 motion: {raw.shape}")

    target_names = yaml.safe_load((ROOT / "configs/trackers/gmt_g1.yaml").read_text())["native_joint_names"]
    if len(target_names) != 23 or not set(target_names) <= set(JOINT_NAMES):
        raise ValueError("TEXEDO and GMT G1 joint names are incompatible")
    norm = np.linalg.norm(raw[:, 3:7], axis=1)
    if float(np.min(norm)) < 1e-5:
        raise ValueError("TEXEDO returned a zero root quaternion")
    qpos = np.empty((len(raw), 30), dtype=np.float32)
    qpos[:, :3] = raw[:, :3]
    qpos[:, 3:7] = raw[:, [4, 5, 6, 3]] / norm[:, None]
    qpos[:, 7:] = raw[:, 7 + np.asarray([JOINT_NAMES.index(name) for name in target_names])]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output.with_name(output.stem + "_raw_29dof.npy"), raw.astype(np.float32))
    np.savez(output, qpos=qpos, fps=np.float32(FPS), robot="g1",
             joint_order="gmt_g1_23", prompt=args.prompt, model="TEXEDO",
             architecture="autoregressive_motion_tokens", seed=np.int64(args.seed),
             upstream_revision=REVISION, checkpoint_sha256=CHECKPOINT_SHA256)
    print(f"TEXEDO_GENERATED={output} frames={len(raw)} fps={FPS} tokens={len(ids)} device={device}")


if __name__ == "__main__":
    main()
