"""Generate one native G1 motion with the released Motius HYMotion-G1 model."""

from __future__ import annotations

import argparse
import gc
import hashlib
import os
from pathlib import Path
import subprocess

import numpy as np
import torch
import yaml
from xml.etree import ElementTree


ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "external/motion_sources/generation_models/motius_hymotion"
REPO = SOURCE / "repo"
ASSETS = SOURCE / "assets"
REVISION = "8ace07573153067079358e6da34e4377bc951001"
ARTIFACT_REVISION = "e3ee16b4c41e8654f4ae061c78dbfdaac2b36963"
CHECKPOINT_SHA256 = "af87f89cba03157dd938678a5095d1c8b76e4b74b865809487296c8d067c8c5c"
TEXT_ENCODER_SHA256 = {
    "text_encoder/llm/model-00001-of-00005.safetensors": "31d6a825ae35f11fb85b195b4c42c146c051e446433125a215336abdf95cbf5f",
    "text_encoder/llm/model-00002-of-00005.safetensors": "5991236cea6fe21f3d43cab0f0e84448734fbbe0789816202989f2ddc9d18282",
    "text_encoder/llm/model-00003-of-00005.safetensors": "c5185c4794be2d8a9784d5753c9922db38df478ce11f9ed0b415b7304d896836",
    "text_encoder/llm/model-00004-of-00005.safetensors": "b5ee7de71fbf17db3d5704e0c8f2bc7d005ca9e1d7ca2aeb19827b0cfcaa917a",
    "text_encoder/llm/model-00005-of-00005.safetensors": "20c2d6366ab85c90786ccdd829cd2b9e7d30ef3b2ebbb998280e7e4014b542ff",
    "text_encoder/sentence/model.safetensors": "a2bf730a0c7debf160f7a6b50b3aaf3703e7e88ac73de7a314903141db026dcb",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_joint_names() -> list[str]:
    xml_path = REPO / "motius/simulators/mujoco/assets/unitree_g1/g1_mjx.xml"
    root = ElementTree.parse(xml_path).getroot()
    names = [joint.attrib["name"] for joint in root.findall(".//worldbody//joint")
             if joint.attrib.get("type") != "free"]
    if len(names) != 29 or len(set(names)) != 29:
        raise ValueError("Official Motius G1 XML does not define 29 unique joints")
    return names


def _convert_g1_qpos(raw: np.ndarray, source_names: list[str], target_names: list[str]) -> np.ndarray:
    """Map official 29-DOF MuJoCo qpos to GMT's named 23-DOF layout."""
    if raw.ndim != 2 or raw.shape[1] != 36 or not np.isfinite(raw).all():
        raise ValueError(f"HYMotion-G1 returned invalid qpos: {raw.shape}")
    if len(source_names) != 29 or len(set(source_names)) != 29:
        raise ValueError("HYMotion-G1 source joint layout is invalid")
    if len(target_names) != 23 or len(set(target_names)) != 23 or not set(target_names) <= set(source_names):
        raise ValueError("Motius G1 and GMT G1 joint names are incompatible")
    quat_norm = np.linalg.norm(raw[:, 3:7], axis=1)
    if float(np.min(quat_norm)) < 1e-5:
        raise ValueError("HYMotion-G1 returned a zero root quaternion")
    qpos = np.empty((len(raw), 30), dtype=np.float32)
    qpos[:, :3] = raw[:, :3]
    qpos[:, 3:7] = raw[:, [4, 5, 6, 3]] / quat_norm[:, None]
    qpos[:, 7:] = raw[:, 7 + np.asarray([source_names.index(name) for name in target_names])]
    return qpos


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--frames", type=int, default=180)
    parser.add_argument("--cpu-text-encoder", action="store_true",
                        help="Encode text on CPU, then run the frozen motion model on CUDA")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if not 2 <= args.frames <= 360:
        raise ValueError("frames must be between 2 and 360")

    revision = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
    if revision != REVISION:
        raise RuntimeError(f"Motius source revision mismatch: {revision}")
    checkpoint = ASSETS / "motion_transformer.safetensors"
    if not checkpoint.is_file() or _sha256(checkpoint) != CHECKPOINT_SHA256:
        raise RuntimeError("HYMotion-G1 checkpoint missing or SHA256 mismatch")
    index = ASSETS / "text_encoder/llm/model.safetensors.index.json"
    if not index.is_file():
        raise RuntimeError(f"HYMotion-G1 artifact incomplete: {index}")
    for name in TEXT_ENCODER_SHA256:
        required = ASSETS / name
        if not required.is_file():
            raise RuntimeError(f"HYMotion-G1 artifact incomplete: {required}")
    for name, expected in TEXT_ENCODER_SHA256.items():
        required = ASSETS / name
        if _sha256(required) != expected:
            raise RuntimeError(f"HYMotion-G1 artifact SHA256 mismatch: {required}")
    if not torch.cuda.is_available():
        raise RuntimeError("HYMotion-G1 inference requires a CUDA device")

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    from motius import Pipeline

    if args.cpu_text_encoder:
        pipe = Pipeline.from_pretrained(str(ASSETS), device="cpu", local_files_only=True)
        pipe.bundle.eval()
        text_features = pipe.bundle.encode_text([args.prompt])
        pipe.bundle._text_encoder = None
        gc.collect()
        pipe.bundle.to("cuda")
        out = pipe.infer_text_to_motion(args.prompt, num_frames=args.frames, **text_features)
    else:
        pipe = Pipeline.from_pretrained(str(ASSETS), device="cuda", local_files_only=True)
        pipe.bundle.eval()
        out = pipe.infer_text_to_motion(args.prompt, num_frames=args.frames)
    raw = out["g1_qpos"]
    if isinstance(raw, torch.Tensor):
        raw = raw.detach().cpu().numpy()
    raw = np.asarray(raw, dtype=np.float32)
    if raw.ndim == 3 and raw.shape[0] == 1:
        raw = raw[0]
    if raw.shape != (args.frames, 36):
        raise ValueError(f"HYMotion-G1 returned invalid qpos: {raw.shape}")

    source_names = _source_joint_names()
    target_names = yaml.safe_load((ROOT / "configs/trackers/gmt_g1.yaml").read_text())["native_joint_names"]
    qpos = _convert_g1_qpos(raw, source_names, target_names)

    output = args.out.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.save(output.with_name(output.stem + "_raw_29dof.npy"), raw)
    np.savez(output, qpos=qpos, fps=np.float32(30), robot="g1",
             joint_order="gmt_g1_23", prompt=args.prompt, model="Motius HYMotion-G1",
             architecture="flow_matching_mmdit", seed=np.int64(args.seed),
             text_encoder_device="cpu" if args.cpu_text_encoder else "cuda",
             upstream_revision=REVISION, artifact_revision=ARTIFACT_REVISION,
             checkpoint_sha256=CHECKPOINT_SHA256)
    print(f"HYMOTION_G1_GENERATED={output} frames={args.frames} fps=30 device=cuda")


if __name__ == "__main__":
    main()
