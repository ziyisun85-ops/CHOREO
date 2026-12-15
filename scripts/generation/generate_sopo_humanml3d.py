"""Generate frozen SoPo HumanML3D motion for the CHOREO SourceAdapter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import types

import numpy as np
import torch

# Upstream HumanML3D quaternion helper still references the removed NumPy alias.
np.float = float

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "external/motion_sources/generation_models/sopo/source_git"
WEIGHTS = ROOT / "external/motion_sources/generation_models/sopo/weights"
CLIP = ROOT / "external/motion_sources/diffusion_models/mdm/clip_cache/ViT-B-32.pt"
STATS = ROOT / "external/motion_sources/generation_models/flowmdm/weights/humanml"
sys.path.insert(0, str(SOURCE))

# HumanML3D uses recover_from_ric, whose result is already XYZ. MDM nevertheless
# constructs an SMPL model at init; that model is never used on this inference path.
rotation_module = types.ModuleType("model.rotation2xyz")
class Rotation2xyz:
    def __init__(self, device, dataset):
        self.smpl_model = torch.nn.Module()
    def __call__(self, x, *, pose_rep, **kwargs):
        assert pose_rep == "xyz"
        return x
rotation_module.Rotation2xyz = Rotation2xyz
sys.modules["model.rotation2xyz"] = rotation_module

# Preference-score helpers are imported by the shared diffusion file but only
# called from SoPo's training loss, never from the frozen sampling loop.
tmr_module = types.ModuleType("src_tmr.model.tmr")
def training_only(*args, **kwargs):
    raise RuntimeError("TMR preference scoring is training-only")
tmr_module.get_score_matrix = training_only
tmr_module.get_score_vector = training_only
sys.modules["src_tmr"] = types.ModuleType("src_tmr")
sys.modules["src_tmr.model"] = types.ModuleType("src_tmr.model")
sys.modules["src_tmr.model.tmr"] = tmr_module
tmr_collate_module = types.ModuleType("src_tmr.data.collate")
tmr_collate_module.collate_x_dict = training_only
sys.modules["src_tmr.data"] = types.ModuleType("src_tmr.data")
sys.modules["src_tmr.data.collate"] = tmr_collate_module

import clip
original_clip_load = clip.load
def local_clip_load(name, *args, **kwargs):
    assert name == "ViT-B/32"
    return original_clip_load(str(CLIP), *args, **kwargs)
clip.load = local_clip_load

from data_loaders.humanml.scripts.motion_process import recover_from_ric
from data_loaders.tensors import collate
from model.cfg_sampler import ClassifierFreeSampleModel
from utils.model_util import create_model_and_diffusion, load_model_wo_clip

def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def main():
    p = argparse.ArgumentParser()
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--jobs", type=Path)
    group.add_argument("--prompt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--duration", type=float, default=4.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--check-resources", action="store_true")
    a = p.parse_args()
    assert sha(WEIGHTS / "model_range.pt") == "b86b22d5df3aa9ef2bb0c49f387450718835d7864667354e186ad35e1db73b2c"
    assert sha(WEIGHTS / "args.json") == "924adeca8b21dbf2779101ae2dd896f2187715d4a184449230f74508ceffbeae"
    assert CLIP.is_file() and (STATS / "Mean.npy").is_file() and (STATS / "Std.npy").is_file()
    if a.check_resources:
        print(json.dumps({"status": "resources_ready", "checkpoint_sha256": sha(WEIGHTS / "model_range.pt"),
                          "source_commit": "c496db23b41d7b168603ee4ca8109b7f4a1257aa"}))
        return
    args = types.SimpleNamespace(**json.loads((WEIGHTS / "args.json").read_text()))
    dummy_data = types.SimpleNamespace(dataset=types.SimpleNamespace())
    model, diffusion = create_model_and_diffusion(args, dummy_data)
    state = torch.load(WEIGHTS / "model_range.pt", map_location="cpu", weights_only=True)
    load_model_wo_clip(model, state)
    print(json.dumps({"strict_non_clip_match": True, "weight_keys": len(state),
                      "parameters": sum(p.numel() for p in model.parameters()),
                      "diffusion_steps": diffusion.num_timesteps,
                      "checkpoint_sha256": sha(WEIGHTS / "model_range.pt"),
                      "clip_sha256": sha(CLIP), "stats_mean_sha256": sha(STATS / "Mean.npy"),
                      "stats_std_sha256": sha(STATS / "Std.npy")}), flush=True)
    device = torch.device(a.device)
    model = ClassifierFreeSampleModel(model).to(device).eval()
    mean = torch.from_numpy(np.load(STATS / "Mean.npy")).float()
    std = torch.from_numpy(np.load(STATS / "Std.npy")).float()
    if a.jobs:
        jobs = json.loads(a.jobs.read_text())
        output_dir = a.output
    else:
        frames = round(a.duration * 20)
        assert 16 <= frames <= 196
        jobs = [{"name": a.output.stem, "prompt": a.prompt, "seed": a.seed, "frames": frames}]
        output_dir = a.output.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    for job in jobs:
        path = output_dir / (job["name"] + ".npy")
        if path.exists():
            print(json.dumps({"name": job["name"], "status": "already_exists"}), flush=True)
            continue
        seed, frames, prompt = job["seed"], job["frames"], job["prompt"]
        assert 1 <= frames <= 196
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        _, kwargs = collate([{"inp": torch.zeros(frames), "tokens": None,
                              "lengths": frames, "text": prompt}])
        kwargs["y"]["scale"] = torch.tensor([2.5], device=device)
        with torch.no_grad():
            sample = diffusion.p_sample_loop(
                model, (1, 263, 1, 196), clip_denoised=False,
                model_kwargs=kwargs, skip_timesteps=0, init_image=None,
                progress=False, dump_steps=None, noise=None, const_noise=False)
            sample = sample.cpu().permute(0, 2, 3, 1) * std + mean
            joints = recover_from_ric(sample, 22).float()
            joints = joints.view(-1, *joints.shape[2:]).permute(0, 2, 3, 1)
        motion = joints[:, :, :, :frames].numpy()
        assert motion.shape == (1, 22, 3, frames) and np.isfinite(motion).all()
        np.save(path, {"motion": motion, "text": [prompt],
                       "lengths": np.array([frames]), "num_samples": 1,
                       "num_repetitions": 1})
        report = {"name": job["name"], "prompt": prompt, "seed": seed,
                  "frames": frames, "fps": 20, "shape": list(motion.shape),
                  "root_displacement_xyz": (motion[0, 0, :, -1] - motion[0, 0, :, 0]).tolist(),
                  "output_sha256": sha(path),
                  "source_commit": "c496db23b41d7b168603ee4ca8109b7f4a1257aa",
                  "checkpoint_sha256": sha(WEIGHTS / "model_range.pt"),
                  "base_args_sha256": sha(WEIGHTS / "args.json"),
                  "clip_sha256": sha(CLIP), "test_time_gradient_updates": 0}
        path.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)

if __name__ == "__main__":
    main()
