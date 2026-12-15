"""Generate one G1 qpos motion with the official G1-MotionFlow checkpoints."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import ModuleType

import numpy as np
import yaml


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "external/motion_sources/generation_models/g1_motionflow"
REPO = SOURCE / "repo"
REVISION = "fd3bcb60cb191432663858db1075824e4cd8fdf1"
LM_CHECKPOINT = REPO / "experiments/mgpt/Pretrain_UnitreeG1_363/checkpoints/epoch=119.ckpt"
VAE_CHECKPOINT = REPO / "experiments/mgpt/VQVAE_UnitreeG1_v4/checkpoints/epoch=999-v1.ckpt"
META = REPO / "datasets/unitreeg1/meta"
T5_BASE = REPO / "deps/flan-t5-base/model.safetensors"
XML = REPO / "tracker/source/textop_tracker/textop_tracker/assets/unitree_description/mjcf/g1_act_fixed.xml"
HASHES = SOURCE / "checkpoint_hashes.json"
T5_BASE_SHA256 = "1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_resources() -> dict[str, str]:
    actual_revision = subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()
    if actual_revision != REVISION:
        raise RuntimeError(f"G1-MotionFlow source revision mismatch: {actual_revision}")
    if not HASHES.is_file():
        raise RuntimeError(f"verified official checkpoint hashes unavailable: {HASHES}")
    expected = json.loads(HASHES.read_text(encoding="utf-8"))
    if not T5_BASE.is_file() or _sha256(T5_BASE) != T5_BASE_SHA256 or expected["t5_base"] != T5_BASE_SHA256:
        raise RuntimeError("official FLAN-T5-Base artifact missing or SHA256 mismatch")
    for name, path in {"lm": LM_CHECKPOINT, "vae": VAE_CHECKPOINT}.items():
        if not path.is_file():
            raise RuntimeError(f"official {name} checkpoint unavailable: {path}")
        if _sha256(path) != expected[name]:
            raise RuntimeError(f"official {name} checkpoint SHA256 mismatch: {path}")
    if not XML.is_file():
        raise RuntimeError(f"official G1 XML unavailable: {XML}")
    for filename in ("Mean.npy", "Std.npy"):
        path = META / filename
        if not path.is_file() or _sha256(path) != expected[filename]:
            raise RuntimeError(f"official normalizer missing or SHA256 mismatch: {path}")
    return expected


def _source_joint_names(xml_path: Path) -> list[str]:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(xml_path))
    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, index)
        for index in range(1, model.njnt)
    ]
    if model.nq != 36 or len(names) != 29 or len(set(names)) != 29:
        raise ValueError("official G1-MotionFlow XML is not a 29-DoF G1 layout")
    return names


def _convert_g1_qpos(raw: np.ndarray, source_names: list[str], target_names: list[str]) -> np.ndarray:
    """Map official 29-joint wxyz qpos into the named GMT 23-joint xyzw layout."""
    if raw.ndim != 2 or raw.shape[1] != 36 or not np.isfinite(raw).all():
        raise ValueError(f"G1-MotionFlow returned invalid qpos: {raw.shape}")
    if len(source_names) != 29 or len(set(source_names)) != 29:
        raise ValueError("G1-MotionFlow source joints are invalid")
    if len(target_names) != 23 or len(set(target_names)) != 23 or not set(target_names) <= set(source_names):
        raise ValueError("G1-MotionFlow and GMT G1 joint names are incompatible")
    norms = np.linalg.norm(raw[:, 3:7], axis=1)
    if float(np.min(norms)) < 1e-5:
        raise ValueError("G1-MotionFlow returned a zero root quaternion")
    result = np.empty((len(raw), 30), dtype=np.float32)
    result[:, :3] = raw[:, :3]
    result[:, 3:7] = raw[:, [4, 5, 6, 3]] / norms[:, None]
    result[:, 7:] = raw[:, 7 + np.asarray([source_names.index(name) for name in target_names])]
    return result


def _allow_missing_upstream_renderer() -> None:
    """The fixed upstream commit imports an absent renderer only for unused visuals."""
    import mGPT

    render = ModuleType("mGPT.render")
    render.__path__ = []
    matplot = ModuleType("mGPT.render.matplot")
    matplot.__path__ = []
    plot = ModuleType("mGPT.render.matplot.plot_3d_global")
    mGPT.render = render
    render.matplot = matplot
    matplot.plot_3d_global = plot
    sys.modules[render.__name__] = render
    sys.modules[matplot.__name__] = matplot
    sys.modules[plot.__name__] = plot


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    output = args.out.resolve()
    expected = _check_resources()

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.chdir(REPO)
    sys.path.insert(0, str(REPO))
    import torch
    _allow_missing_upstream_renderer()
    from text_to_token_online import clean_tokens, load_inference_model
    from token_to_tracker_online import (
        BODY_NAME_MAP_INV,
        compute_tracker_data_online,
        decode_token_to_features,
        inv_rename_transform,
        load_vae_model,
    )
    from feature_to_joints import recover_g1_motion

    if not torch.cuda.is_available():
        raise RuntimeError("G1-MotionFlow official model loader requires CUDA")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda")
    with torch.inference_mode():
        lm = load_inference_model()
        tokens, _ = lm.lm.generate_direct([args.prompt], do_sample=False, max_length=120)
        clean = clean_tokens(tokens[0])
        if clean.ndim != 1 or len(clean) < 2:
            raise ValueError(f"G1-MotionFlow returned too few motion tokens: {len(clean)}")
        del lm
        gc.collect()
        torch.cuda.empty_cache()

        vae = load_vae_model(str(VAE_CHECKPOINT), "configs/config_ug1_stage1.yaml", device)
        features, mean, std = decode_token_to_features(vae, clean, str(META), device)
        positions, rotations = recover_g1_motion(features, mean=mean, std=std)
        global_pos = positions[0].detach().cpu().numpy()
        global_rot = rotations[0].detach().cpu().numpy()
        root_pos, root_rot = inv_rename_transform(global_pos[:, 0, :], global_rot[:, 0, :])
        _, joints_global_rot = inv_rename_transform(global_pos[:, 0, :], global_rot[:, 1:, :])
        motion = compute_tracker_data_online(root_pos, root_rot, joints_global_rot, str(XML))
    if motion is None:
        raise RuntimeError("official G1-MotionFlow decoder returned no motion")
    raw = np.asarray(motion["qpos"], dtype=np.float32)
    target_names = yaml.safe_load((ROOT / "configs/trackers/gmt_g1.yaml").read_text())["native_joint_names"]
    source_names = _source_joint_names(XML)
    decoder_names = [BODY_NAME_MAP_INV[index].replace("_link", "_joint") for index in range(1, 30)]
    if source_names != decoder_names:
        raise ValueError("official decoder joint order differs from its G1 MuJoCo XML")
    qpos = _convert_g1_qpos(raw, source_names, target_names)

    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output.with_name(output.stem + "_raw_29dof.npy"), raw)
    np.savez(
        output, qpos=qpos, fps=np.float32(60.0), robot="g1",
        joint_order="gmt_g1_23", prompt=args.prompt, seed=np.int64(args.seed),
        model="G1-MotionFlow", architecture="t5_vqvae", token_count=np.int64(len(clean)),
        upstream_revision=REVISION, lm_checkpoint_sha256=expected["lm"],
        vae_checkpoint_sha256=expected["vae"], t5_base_sha256=T5_BASE_SHA256,
    )
    print(f"G1_MOTIONFLOW_GENERATED={output} frames={len(qpos)} fps=60 tokens={len(clean)}")


if __name__ == "__main__":
    main()
