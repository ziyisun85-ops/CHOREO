"""Run frozen official ParCo HumanML3D weights and export 22-joint motion."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np


SOURCE_COMMIT = "0fa4af0d61167fd51e638fcfdc2c01902e4b9df6"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--weights-root", type=Path, required=True)
    parser.add_argument("--clip-weights", type=Path, required=True)
    parser.add_argument("--mean", type=Path, required=True)
    parser.add_argument("--std", type=Path, required=True)
    parser.add_argument("--prompt")
    parser.add_argument("--seed", type=int, default=201)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--batch-json", type=Path)
    parser.add_argument("--output-root", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check-resources", action="store_true")
    args = parser.parse_args()
    if args.batch_json:
        if not args.output_root:
            parser.error("--output-root is required for --batch-json")
        trials = json.loads(args.batch_json.read_text())["trials"]
    else:
        if not args.prompt or not args.output:
            parser.error("--prompt and --output are required for a single sample")
        trials = [{"name": args.output.parent.name, "prompt": args.prompt, "seed": args.seed}]

    repo = args.repo.resolve()
    weights_root = args.weights_root.resolve()
    trans_config_files = list(weights_root.rglob("train_config.json"))
    trans_config_files = [p for p in trans_config_files if "Trans-" in p.parent.name]
    if len(trans_config_files) != 1:
        parser.error(f"expected one official transformer config, got {trans_config_files}")
    trans_dir = trans_config_files[0].parent
    vq_dir = trans_dir.parent
    transformer_weight = trans_dir / "net_best_fid.pth"
    vae_weight = vq_dir / "net_best_fid.pth"
    files = {
        "transformer": transformer_weight,
        "vae": vae_weight,
        "config": trans_config_files[0],
        "clip": args.clip_weights.resolve(),
        "mean": args.mean.resolve(),
        "std": args.std.resolve(),
    }
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        parser.error("missing official dependencies: " + ", ".join(missing))
    if args.check_resources:
        print(json.dumps({key: {"path": str(path), "sha256": sha256(path)} for key, path in files.items()}, indent=2))
        return

    # The upstream 2024 NumPy helper still refers to removed aliases.
    np.float = float  # type: ignore[attr-defined]
    np.int = int  # type: ignore[attr-defined]
    import clip
    import torch

    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("requested CUDA device is unavailable")
    original_clip_load = clip.load

    def local_clip(name, *positional, **keyword):
        if name != "ViT-B/32":
            raise ValueError(f"unexpected CLIP model: {name}")
        return original_clip_load(str(files["clip"]), *positional, **keyword)

    clip.load = local_clip
    sys.path.insert(0, str(repo))
    from dataset.dataset_VQ_bodypart import parts2whole
    from models.vqvae_bodypart import HumanVQVAEBodyPart
    from models.t2m_trans_bodypart import TransformerFuseHiddenDim
    from utils.misc import EasyDict
    from utils.motion_process import recover_from_ric

    config = EasyDict(json.loads(trans_config_files[0].read_text()))
    vq_args = EasyDict(config.vqvae_train_args)
    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip.model.convert_weights(clip_model)
    clip_model.eval().requires_grad_(False)
    vae = HumanVQVAEBodyPart(
        vq_args,
        vq_args["vqvae_arch_cfg"]["parts_code_nb"],
        vq_args["vqvae_arch_cfg"]["parts_code_dim"],
        vq_args["vqvae_arch_cfg"]["parts_output_dim"],
        vq_args["vqvae_arch_cfg"]["parts_hidden_dim"],
        vq_args["down_t"], vq_args["stride_t"], vq_args["depth"],
        vq_args["dilation_growth_rate"], vq_args["vq_act"], vq_args["vq_norm"],
    )
    vae_state = torch.load(vae_weight, map_location="cpu", weights_only=False)
    vae.load_state_dict(vae_state["net"], strict=True)
    vae.to(device).eval().requires_grad_(False)

    transformer = TransformerFuseHiddenDim(
        clip_dim=config.clip_dim,
        block_size=config.block_size,
        num_layers=config.num_layers,
        n_head=config.n_head_gpt,
        drop_out_rate=config.drop_out_rate,
        fc_rate=config.ff_rate,
        use_fuse=config.use_fuse,
        fuse_ver=config.fuse_ver,
        alpha=config.alpha,
        parts_code_nb=config.trans_arch_cfg["parts_code_nb"],
        parts_embed_dim=config.trans_arch_cfg["parts_embed_dim"],
        num_mlp_layers=config.trans_arch_cfg["num_mlp_layers"],
        fusev2_sub_mlp_out_features=config.trans_arch_cfg["fusev2_sub_mlp_out_features"],
        fusev2_sub_mlp_num_layers=config.trans_arch_cfg["fusev2_sub_mlp_num_layers"],
        fusev2_head_mlp_num_layers=config.trans_arch_cfg["fusev2_head_mlp_num_layers"],
    )
    trans_state = torch.load(transformer_weight, map_location="cpu", weights_only=False)
    transformer.load_state_dict(trans_state["trans"], strict=True)
    transformer.to(device).train().requires_grad_(False)  # upstream inference uses train mode

    mean = torch.from_numpy(np.load(files["mean"])).to(device)
    std = torch.from_numpy(np.load(files["std"])).to(device)
    if mean.shape != (263,) or std.shape != (263,):
        raise RuntimeError("expected HumanML3D 263D normalization")
    hashes = {name: sha256(path) for name, path in files.items()}

    for case in trials:
        name, prompt, seed = case["name"], case["prompt"], int(case["seed"])
        output = args.output_root / name / "results.npy" if args.batch_json else args.output
        if output.exists() and output.with_suffix(".json").exists():
            print(json.dumps({"name": name, "status": "already_generated"}), flush=True)
            continue
        torch.manual_seed(seed)
        np.random.seed(seed)
        try:
            with torch.no_grad():
                text = clip.tokenize([prompt], truncate=True).to(device)
                embedding = clip_model.encode_text(text).float()
                indices = transformer.sample(embedding[:1], True)
                if not indices or any(not isinstance(x, torch.Tensor) or x.shape[1] < 5 for x in indices):
                    raise RuntimeError("official sampler returned fewer than five tokens")
                parts = vae.forward_decoder(indices)
                features = parts2whole(parts)
                joints = recover_from_ric((features * std + mean).float(), 22)
                joints = joints.reshape(1, -1, 22, 3).detach().cpu().numpy()[0]
            if not 20 <= joints.shape[0] <= 200 or not np.isfinite(joints).all():
                raise RuntimeError(f"invalid generated joints: {joints.shape}")
            output.parent.mkdir(parents=True, exist_ok=True)
            np.save(output, {
                "motion": joints.transpose(1, 2, 0)[None],
                "fps": 20.0,
                "text": [prompt],
            })
            report = {
                "name": name,
                "status": "generated",
                "source": "https://github.com/qrzou/ParCo",
                "source_commit": SOURCE_COMMIT,
                "model_type": "part-coordinated text-to-motion generation",
                "checkpoint_sha256": hashes,
                "prompt": prompt,
                "seed": seed,
                "shape": list(joints.shape),
                "fps": 20.0,
                "output_sha256": sha256(output),
                "test_time_gradient_updates": 0,
            }
            output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
            print(json.dumps(report), flush=True)
        except Exception as exc:
            failure = {"name": name, "status": "generation_failed", "prompt": prompt, "seed": seed, "error": repr(exc)}
            output.parent.mkdir(parents=True, exist_ok=True)
            output.with_suffix(".failure.json").write_text(json.dumps(failure, indent=2) + "\n")
            print(json.dumps(failure), flush=True)


if __name__ == "__main__":
    main()
