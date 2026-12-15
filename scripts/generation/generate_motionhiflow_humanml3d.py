"""Run pinned frozen MotionHiFlow inference into CHOREO's HumanML3D bridge."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback

import numpy as np

EXPECTED = {
    "logs/t2m_tmdit_16d/checkpoints/net_best_fid.tar": "05af680153a26c0da511915956b554a41f6d3f1b9a8c865570045677d18a5da9",
    "logs/t2m_vae_agcn_16d/checkpoints/net_best_fid.tar": "2c0ce87bccc03e905f57209cdf44fa0be1a8dbd32fa34e56aac1164423ef5bba",
    "deps/clip-vit-base-patch32/pytorch_model.bin": "a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f",
    "deps/evaluators/t2m/Comp_v6_KLD005/meta/mean.npy": "0bdb5ba69a3a9e34d71990db15bc535ebc024c8d95ddb5574196f96058faa7d3",
    "deps/evaluators/t2m/Comp_v6_KLD005/meta/std.npy": "6a5f7d60301c9465972fc225f8ad0ee8f957e7720431189123eb6d15873a9557",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--requests-jsonl", type=Path)
    parser.add_argument("--trials-jsonl", type=Path)
    parser.add_argument("--prompt")
    parser.add_argument("--frames", type=int, default=80)
    parser.add_argument("--duration", type=float)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--check-resources", action="store_true")
    args = parser.parse_args()
    repo = args.repo.resolve()
    weights = {}
    for relative, expected in EXPECTED.items():
        path = repo / relative
        if not path.is_file():
            parser.error(f"missing official resource: {path}")
        actual = sha256(path)
        if actual != expected:
            parser.error(f"SHA256 mismatch: {path}: {actual}")
        weights[relative] = actual
    if args.check_resources:
        print(json.dumps({"status": "resources_verified", "sha256": weights}))
        return
    if args.requests_jsonl:
        requests = [json.loads(line) for line in args.requests_jsonl.read_text().splitlines() if line.strip()]
        trials_file = args.trials_jsonl or args.requests_jsonl.with_name("raw_trials.jsonl")
    elif args.prompt and args.output:
        requests = [{"prompt": args.prompt, "frames": round(args.duration * 20) if args.duration else args.frames,
                     "seed": args.seed, "output": str(args.output.resolve())}]
        trials_file = args.trials_jsonl or args.output.parent / "generation_trials.jsonl"
    else:
        parser.error("provide --requests-jsonl or both --prompt and --output")
    for request in requests:
        request["output"] = str(Path(request["output"]).resolve())
    trials_file = trials_file.resolve()

    import torch

    torch.set_num_threads(4)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable")
    os.chdir(repo)  # The official CLIP loader resolves its local checkpoint from ./deps.
    sys.path.insert(0, str(repo))
    from src.utils import load_model, seed_everything
    from src.utils.motion_process import recover_from_ric

    flow = load_model(repo / "logs/t2m_tmdit_16d").to(args.device).eval()
    vae = load_model(repo / "logs/t2m_vae_agcn_16d").to(args.device).eval()
    mean = np.load(repo / "deps/evaluators/t2m/Comp_v6_KLD005/meta/mean.npy")
    std = np.load(repo / "deps/evaluators/t2m/Comp_v6_KLD005/meta/std.npy")
    assert mean.shape == std.shape == (263,)
    trials_file.parent.mkdir(parents=True, exist_ok=True)
    for request in requests:
        prompt = str(request["prompt"])
        frames = int(request.get("frames", 80))
        seed = int(request.get("seed", 42))
        output = Path(request["output"])
        key = hashlib.sha256(f"MotionHiFlow|{prompt}|{frames}|{seed}".encode()).hexdigest()[:16]
        trial = {"trial_key": key, "prompt": prompt, "frames": frames, "fps": 20, "seed": seed, "output": str(output)}
        try:
            if frames < 20 or frames > 196 or frames % 4:
                raise ValueError("frames must be a multiple of 4 in [20, 196]")
            seed_everything(seed)
            lengths = torch.tensor([frames // 4], dtype=torch.long, device=args.device)
            with torch.no_grad():
                latents, predicted = flow.generate(
                    text=[prompt], m_lengths=lengths, time_steps=12,
                    cond_scale=4.5, cfg_interval=[0.0, 1.0],
                )
                decoded = vae.decode(latents)
            actual_frames = min(frames, int(predicted[0].item()) * 4)
            feature = decoded[0, :actual_frames].detach().cpu().numpy() * std + mean
            joints = recover_from_ric(torch.from_numpy(feature).float(), 22).numpy()
            if joints.shape != (actual_frames, 22, 3) or not np.isfinite(joints).all():
                raise ValueError(f"invalid generated 22-joint motion: {joints.shape}")
            output.parent.mkdir(parents=True, exist_ok=True)
            np.save(output, {"motion": joints.transpose(1, 2, 0)[None], "fps": 20.0, "text": [prompt]})
            trial.update(status="GENERATED", actual_frames=actual_frames,
                         joints_sha256=sha256(output), root_displacement_m=float(np.linalg.norm(joints[-1, 0, [0, 2]] - joints[0, 0, [0, 2]])))
        except Exception as exc:
            trial.update(status="FAILED", failure_type="model_or_runtime", reason=str(exc), traceback=traceback.format_exc())
        with trials_file.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(trial, ensure_ascii=False) + "\n")
        print(json.dumps({key: trial[key] for key in ("trial_key", "status", "prompt", "actual_frames", "reason") if key in trial}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
