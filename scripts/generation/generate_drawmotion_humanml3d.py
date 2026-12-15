"""Generate one frozen DrawMotion HumanML3D sample for CHOREO SourceAdapter."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

p = argparse.ArgumentParser()
p.add_argument("--repo", type=Path, required=True)
p.add_argument("--checkpoint", type=Path, required=True)
p.add_argument("--clip-weights", type=Path, required=True)
p.add_argument("--prompt", required=True)
p.add_argument("--duration", type=float, default=4.0)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--forward-distance-m", type=float, default=0.0)
p.add_argument("--locus-axis", type=int, choices=(0, 1), default=0)
p.add_argument("--output", type=Path, required=True)
p.add_argument("--device", default="cuda:0")
p.add_argument("--check-resources", action="store_true")
a = p.parse_args()
a.repo = a.repo.resolve()
a.checkpoint = a.checkpoint.resolve()
a.clip_weights = a.clip_weights.resolve()
a.output = a.output.resolve()
frames = round(a.duration * 20)
if not 16 <= frames <= 196:
    p.error("duration must produce 16..196 frames at 20 FPS")
job = {"name": a.output.stem, "prompt": a.prompt, "seed": a.seed,
       "frames": frames, "forward_distance_m": a.forward_distance_m,
       "locus_axis": a.locus_axis}
required = [a.repo / "configs/remodiffuse/remodiffuse_t2m.py",
            a.repo / "mid_feat/t2m/mid_feat.pt",
            a.repo / "stickman/weight/real_init/t2m/stickman_encoder.ckpt",
            a.repo / "data/datasets/human_ml3d/mean.npy",
            a.repo / "data/datasets/human_ml3d/std.npy", a.checkpoint, a.clip_weights]
missing = [str(x) for x in required if not x.is_file()]
if missing:
    p.error("missing resources: " + ", ".join(missing))
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
assert sha(a.checkpoint) == "811c15377dc8b4c64e7c8e2088573328c1fe5d36e52c980b4014d67a5d2d79df"
assert sha(a.repo / "mid_feat/t2m/mid_feat.pt") == "aeaa67ba61a39325646e2968406ef38e3b2cbf5c88cf31207f02f2244da878d7"
assert sha(a.repo / "stickman/weight/real_init/t2m/stickman_encoder.ckpt") == "1495c7dfc1978de4bb4c1939116dd90fd488c126b1620545f06844cff589d8b2"
if a.check_resources:
    print(json.dumps({"status": "resources_ready", "checkpoint_sha256": sha(a.checkpoint)}))
    raise SystemExit

import torch
from mmcv import Config
os.chdir(a.repo)
sys.path.insert(0, str(a.repo.resolve()))
import clip

original_clip_load = clip.load
def local_clip(name, *args, **kwargs):
    assert name == "ViT-B/32", name
    return original_clip_load(str(a.clip_weights), *args, **kwargs)
clip.load = local_clip
from mogen.apis.lg_train import LgModel
from stickman.eval_with_eye import motion2joint

torch.set_num_threads(2)
cfg = Config.fromfile(str(a.repo / "configs/remodiffuse/remodiffuse_t2m.py"))
cfg.model.guidance.repeat = 0  # no test-time feature optimization or gradients
cfg.model.guidance.scale = 0
model = LgModel(cfg)
state = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
load_result = model.load_state_dict(state["state_dict"], strict=False)
print(json.dumps({"checkpoint_load": {"missing_keys": load_result.missing_keys,
                                    "unexpected_keys": load_result.unexpected_keys}}), flush=True)
device = torch.device(a.device)
model.model.to(device).eval()
model.model.others_cuda()
a.output.parent.mkdir(parents=True, exist_ok=True)
for job in (job,):
    torch.manual_seed(int(job["seed"]))
    np.random.seed(int(job["seed"]))
    frames = int(job["frames"])
    max_len = int(cfg.max_seq_len)
    batch = {
        "motion": torch.zeros(1, max_len, 263, device=device),
        "motion_mask": torch.zeros(1, max_len, device=device),
        "motion_length": torch.tensor([[frames]], device=device),
        "clip_feat": None,
        "sample_idx": torch.tensor([0], device=device),
        "text_idx": torch.tensor([0], device=device),
        "stickman_tracks": torch.zeros(1, max_len, 6, 64, 2, device=device),
        "locus": torch.zeros(1, max_len, 2, device=device),
        "stick_mask": torch.zeros(1, max_len, 1, device=device),
        "motion_metas": [{"text": job["prompt"], "token": None}],
    }
    batch["motion_mask"][0, :frames] = 1
    distance = float(job.get("forward_distance_m", 0))
    axis = int(job.get("locus_axis", 0))
    assert axis in (0, 1)
    batch["locus"][0, :frames, axis] = torch.linspace(0, distance, frames, device=device)
    batch["locus"][0, frames:] = batch["locus"][0, frames - 1]
    with torch.no_grad():
        result = model.model(return_loss=False, **batch)[0]
        predicted = result["pred_motion"][:frames].cpu()
        joints = motion2joint(predicted, joints_num=22)
    assert joints.shape == (frames, 22, 3) and np.isfinite(joints).all()
    target = a.output
    np.save(target, {"motion": joints.transpose(1, 2, 0)[None], "fps": 20.0, "text": [job["prompt"]]})
    report = {"name": job["name"], "prompt": job["prompt"], "seed": job["seed"],
              "frames": frames, "fps": 20.0, "joint_shape": list(joints.shape),
              "source_commit": "e7f150290ecd9ac1deb1fc78417e76b6ac80ad92",
              "weight_revision": "f9bed69f59288251bcb4c82b80d7d1ed981757aa",
              "checkpoint_sha256": sha(a.checkpoint), "clip_sha256": sha(a.clip_weights),
              "test_time_gradient_updates": 0, "guidance_repeat": 0,
              "output_sha256": sha(target)}
    target.with_suffix(".json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False), flush=True)
