"""Download the pinned, inference-critical official Table 1 artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import time
import urllib.parse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def curl_binary() -> str:
    """Resolve the official downloader on Windows or a native Linux host."""
    for name in ("curl.exe", "curl"):
        resolved = shutil.which(name)
        if resolved:
            return resolved
    raise OSError("curl.exe/curl is required to acquire official artifacts")

# ponytail: Keep the audited release inventory here; add an external manifest only
# if another benchmark needs to consume it.
RELEASES = {
    "textop": (
        "dataset",
        "Yochish/TextOp-Data",
        "bb9604ce36ad4c0a77b5cccde89ebbb7c3ca93c9",
        [
            ("TextOpRobotMDAR/logs/pretrained/checkpoint/ckpt_200000.pth", 223633892, "9c514d8e61d6f24b9e5b6b278b9987c9d768c7c86883e834f51e0f0c2a18f00f"),
            ("TextOpRobotMDAR/logs/pretrained/checkpoint/vae.pth", 513354942, "6522ab17b8904d1ea6a1dcdef241090000706b485312a319007dc4bb3eac8955"),
            ("TextOpTracker/logs/rsl_rl/Pretrained/checkpoints/model_75000.pt", 87408687, "0043c99ca89b1e45e49be7fdc95dec261ab9df9a6dfeaf11cca739390421aa52"),
            ("TextOpTracker/logs/rsl_rl/Pretrained/checkpoints/latest.onnx", 14080545, "8df6371cce677a6ef8fd7124d082fbf98df11735b9e1aa5808f1bf9d3152b582"),
            ("TextOpDeploy/src/textop_ctrl/models/motion.npz", 628994, "dd704428e91c2d5ffd4a6608ed2c07bee269f261d200fbcd4b417fe2f29f50a0"),
            ("TextOpRobotMDAR/dataset/BABEL-AMASS-ROBOT-23dof-FULL-50fps/action_statistics.json", None, None),
        ],
    ),
    "omg": (
        "model",
        "THU-MARS/OMG",
        "0dd88abd8367d3e20f4cc1c569c2b3be146240d1",
        [
            ("checkpoints/paper/50m/sstep=090000.ckpt", 1106432846, "389fae1aa2ba31234e0ef621706362a19387ac485dce1f929408e06a3b012b2c"),
            ("evaluator/step_004000.pt", 251412122, "e346790c5ce33c42840aa19f7fcc2891a4cab27e0d92e23bfaff7d48cb339c40"),
            ("SHA256SUMS", None, None),
        ],
    ),
    "omg_holomotion": (
        "model",
        "HorizonRobotics/HoloMotion_models",
        "ad1765db87c5191c08778c74b0973b5f1086ef2d",
        [
            ("HoloMotion_motion_tracking_model_v1.3.2/config.yaml", 50424, None),
            ("HoloMotion_motion_tracking_model_v1.3.2/exported/motion_tracking_model.onnx", 1640360076, "f3fa8cecf98080fe255348fd94627038f90db64246ca7309de15e80ad6bc6f22"),
            ("HoloMotion_velocity_tracking_model/config.yaml", None, None),
            ("HoloMotion_velocity_tracking_model/exported/velocity_model.onnx", 3773280, "574f729452d7a62a6a5cd5425d53bec96c297881a091f78777a0ab5ac7a71bd3"),
        ],
    ),
    "omg_t5": (
        "model",
        "google-t5/t5-base",
        "a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1",
        [
            ("config.json", None, None),
            ("generation_config.json", None, None),
            ("model.safetensors", 891646390, "a90903540cc02cbeb7ff9f823f1a80eb778c7e22426a0e620b01c77a5ec8f5b4"),
            ("spiece.model", None, None),
            ("tokenizer.json", None, None),
        ],
    ),
    "ardy": (
        "model",
        "nvidia/ARDY-G1-RP-25FPS-Horizon8",
        "334a8a9cdbafc962dcd304c26f31e6b17a869355",
        [
            ("config.yaml", None, None),
            ("denoiser.safetensors", 631581872, "d296e312897d793678b91d204565ffd816d050b24e43bd300895fa83b6ad93f8"),
            ("tokenizer.safetensors", 143166728, "6f2f75f738b8d6fb1b196d3253c7accc90494b9c12669b35968425fef54c8896"),
        ],
    ),
    "sonic": (
        "model",
        "nvidia/GEAR-SONIC",
        "7c90a56cfe04788c4f041daeef5b1e12930675ad",
        [
            ("model_encoder.onnx", 50100513, "013ab0287236aa2721e13f1e936d699db982302d0de0bfcdae76d5c3245362d3"),
            ("model_decoder.onnx", 40900688, "c7241a123eaa36b5d64bad19540efde93cac1ad443bd4572fd12ca99898118ed"),
            ("observation_config.yaml", None, None),
            ("planner_sonic.onnx", 773952989, "39b553e197f62f077975ba38512bc04781a3fc37c2af7c6756e04629f760edea"),
        ],
    ),
    "from_w1": (
        "model",
        "OpenMOSS-Team/FRoM-W1",
        "c3c162263f52db7466841b6194695d7bd1c50478",
        [
            ("hgpt/motionx/lora/llama-3.1-cot/adapter_config.json", None, None),
            ("hgpt/motionx/lora/llama-3.1-cot/adapter_model.safetensors", 2302784256, "fc564575f8fbc594bb3aac3064c382532ab5234bd810007761d9607b4316c606"),
            ("hgpt/motionx/lora/llama-3.1-cot/special_tokens_map.json", None, None),
            ("hgpt/motionx/lora/llama-3.1-cot/tokenizer.json", 17307482, "b8636a6e43c7fcbd40a00130ca75d6177c337d841ddb312363d14fffbd577a6e"),
            ("hgpt/motionx/lora/llama-3.1-cot/tokenizer_config.json", None, None),
            ("hgpt/motionx/VQVAE_MotionX_2Kx1K_2024-12-20-16-56-10/checkpoints/last.ckpt", 964443382, "0c705e6cb86806658c20fefdd4630c4c8b47dba9ec062ef186b8aa5b9cda39fa"),
            ("hgpt/motionx/VQVAE_MotionX_2Kx1K_2024-12-20-16-56-10/config_2024-12-19-22-23-43_train.yaml", None, None),
            ("hact/g1/25_12_11_18-18-10_OmniH2O_STUDENT_FILTER/env_cfg.json", None, None),
            ("hact/g1/25_12_11_18-18-10_OmniH2O_STUDENT_FILTER/model_50000.pt", 8964514, "89ae4c2c1ecaf58e4caed6b0155c56de9df5fd28e312b162015f90b6339cf974"),
            ("hact/g1/25_12_11_18-18-10_OmniH2O_STUDENT_FILTER/train_cfg.json", None, None),
        ],
    ),
}

UNIACT_DRIVE = [
    ("checkpoints/decoder.pt", "1yJ_xKAsuEsioJZB_Ctk94U-9OmLqvRf5", 46844289),
    ("checkpoints/policy.pt", "1ORWNVBVku-lYNRJs_J-oEKm7P_6NZmcG", 12424148),
    ("checkpoints/motion-genorator/added_tokens.json", "1r9lhx5fmEyE7O0SPr7l6Mm5e-JNeArEJ", None),
    ("checkpoints/motion-genorator/chat_template.jinja", "1DYgEnAyIdfNTo_GFee4GnybASUpp_xR9", None),
    ("checkpoints/motion-genorator/config.json", "1vU8nk-xIPVqq5ZVu9PSpTFYMwc71H_kH", None),
    ("checkpoints/motion-genorator/generation_config.json", "1UaQIcPAhdtGRvhIxuUTDQKQVOd9q1RdC", None),
    ("checkpoints/motion-genorator/merges.txt", "19PrhzsvTB6H5H-q_s4QYIzBdgjhAoXOp", None),
    ("checkpoints/motion-genorator/model.safetensors.index.json", "1880wK2-8q08MsRoIwRUvAO0Wbr6rJO3-", None),
    ("checkpoints/motion-genorator/preprocessor_config.json", "1a_hIxcYaGsNJJVe98sZu3jqlHrj8b3o8", None),
    ("checkpoints/motion-genorator/special_tokens_map.json", "1zzlYwA3hswwdvnInz72Y_7KVMvAuTVt_", None),
    ("checkpoints/motion-genorator/tokenizer_config.json", "1376h9RN9U2MQL4ua4F4TNBY1kM5Hb2QS", None),
    ("checkpoints/motion-genorator/training_args.bin", "1FgHFD3KqJbw25Jb21Nxq8JSWYZXVegDf", None),
    ("checkpoints/motion-genorator/vocab.json", "1BKFnKR8fyMQbcdKG03Hm5tSzvDu6mgOt", None),
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(256 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def destination(method: str, name: str) -> Path:
    if method == "omg_holomotion":
        mapped = {
            "HoloMotion_motion_tracking_model_v1.3.2/config.yaml": "models/holomotion/motion_tracking/config.yaml",
            "HoloMotion_motion_tracking_model_v1.3.2/exported/motion_tracking_model.onnx": "models/holomotion/motion_tracking/model.onnx",
            "HoloMotion_velocity_tracking_model/config.yaml": "models/holomotion/velocity_tracking/config.yaml",
            "HoloMotion_velocity_tracking_model/exported/velocity_model.onnx": "models/holomotion/velocity_tracking/model.onnx",
        }[name]
        return ROOT / "external_baselines" / "omg" / mapped
    if method == "omg_t5":
        return ROOT / "external_baselines" / "omg" / "models" / "t5-base-local" / name
    if method == "ardy":
        return ROOT / "external_baselines" / method / "checkpoints" / "ARDY-G1-RP-25FPS-Horizon8" / name
    if method == "sonic":
        mapped = {
            "model_encoder.onnx": "gear_sonic_deploy/policy/release/model_encoder.onnx",
            "model_decoder.onnx": "gear_sonic_deploy/policy/release/model_decoder.onnx",
            "observation_config.yaml": "gear_sonic_deploy/policy/release/observation_config.yaml",
            "planner_sonic.onnx": "gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx",
        }[name]
        return ROOT / "external_baselines" / method / mapped
    return ROOT / "external_baselines" / method / name


def valid(path: Path, size: int | None, expected_hash: str | None) -> bool:
    return path.is_file() and (size is None or path.stat().st_size == size) and (
        expected_hash is None or sha256(path) == expected_hash
    )


def emit(**record: object) -> None:
    print(json.dumps(record, sort_keys=True), flush=True)


def download(method: str, kind: str, repo: str, revision: str, name: str, size: int | None, expected_hash: str | None, proxy: str | None) -> None:
    target = destination(method, name)
    if valid(target, size, expected_hash):
        emit(method=method, artifact=name, status="verified_existing", path=str(target), sha256=sha256(target))
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    base = "datasets/" if kind == "dataset" else ""
    url = f"https://huggingface.co/{base}{repo}/resolve/{revision}/{urllib.parse.quote(name)}?download=true"
    for attempt in range(1, 25):
        offset = partial.stat().st_size if partial.exists() else 0
        try:
            command = [curl_binary()]
            if proxy:
                command += ["--proxy", proxy]
            command += [
                    "--location",
                    "--fail",
                    "--silent",
                    "--show-error",
                    "--max-time",
                    "55",
                    "--continue-at",
                    "-",
                    "--output",
                    str(partial),
                    url,
                ]
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
            )
            if result.returncode:
                raise OSError(f"curl exit {result.returncode}: {result.stderr.strip()}")
            if size is not None and partial.stat().st_size != size:
                raise OSError(f"size mismatch: {partial.stat().st_size} != {size}")
            actual_hash = sha256(partial)
            if expected_hash is not None and actual_hash != expected_hash:
                raise OSError(f"SHA256 mismatch: {actual_hash} != {expected_hash}")
            partial.replace(target)
            emit(method=method, artifact=name, status="downloaded", path=str(target), bytes=target.stat().st_size, sha256=actual_hash, url=url)
            return
        except Exception as error:
            emit(method=method, artifact=name, status="retry", attempt=attempt, offset=offset, error=repr(error))
            if attempt == 24:
                raise
            time.sleep(min(2**attempt, 8))


def download_uniact(name: str, file_id: str, size: int | None, proxy: str | None) -> None:
    target = destination("uniact", name)
    if target.is_file() and target.stat().st_size > 0 and (
        size is None or target.stat().st_size == size
    ):
        emit(method="uniact", artifact=name, status="verified_existing", path=str(target), sha256=sha256(target))
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    url = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm=t"
    command = [curl_binary()]
    if proxy:
        command += ["--proxy", proxy]
    command += [
        "--location", "--fail", "--silent", "--show-error", "--retry", "4",
        "--retry-all-errors", "--continue-at", "-", "--output", str(partial), url,
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode:
        raise OSError(f"curl exit {result.returncode}: {result.stderr.strip()}")
    if not partial.is_file() or partial.stat().st_size == 0:
        raise OSError(f"empty download: {name}")
    if size is not None and partial.stat().st_size != size:
        raise OSError(f"size mismatch: {partial.stat().st_size} != {size}")
    actual_hash = sha256(partial)
    partial.replace(target)
    emit(method="uniact", artifact=name, status="downloaded", path=str(target), bytes=target.stat().st_size, sha256=actual_hash, url=url)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("methods", nargs="*", choices=sorted([*RELEASES, "uniact"]))
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--proxy")
    parser.add_argument(
        "--artifact",
        action="append",
        default=[],
        help=(
            "Download/check only this exact official artifact path; repeat the option "
            "for a bounded inference subset."
        ),
    )
    args = parser.parse_args()
    selected_methods = args.methods or sorted([*RELEASES, "uniact"])
    if args.artifact and len(selected_methods) != 1:
        parser.error("--artifact requires exactly one method")
    for method in selected_methods:
        if method == "uniact":
            files = UNIACT_DRIVE
            if args.artifact:
                available = {name for name, _, _ in files}
                unknown = sorted(set(args.artifact) - available)
                if unknown:
                    parser.error(f"unknown artifact for uniact: {unknown}")
                files = [item for item in files if item[0] in set(args.artifact)]
            for name, file_id, size in files:
                target = destination(method, name)
                if args.check:
                    ok = target.is_file() and target.stat().st_size > 0 and (
                        size is None or target.stat().st_size == size
                    )
                    emit(method=method, artifact=name, status="verified" if ok else "missing_or_invalid", path=str(target))
                else:
                    download_uniact(name, file_id, size, args.proxy)
            continue
        kind, repo, revision, files = RELEASES[method]
        if args.artifact:
            available = {name for name, _, _ in files}
            unknown = sorted(set(args.artifact) - available)
            if unknown:
                parser.error(f"unknown artifact for {method}: {unknown}")
            files = [item for item in files if item[0] in set(args.artifact)]
        for name, size, expected_hash in files:
            target = destination(method, name)
            if args.check:
                emit(method=method, artifact=name, status="verified" if valid(target, size, expected_hash) else "missing_or_invalid", path=str(target))
            else:
                download(method, kind, repo, revision, name, size, expected_hash, args.proxy)


if __name__ == "__main__":
    main()
