"""Lightweight inspector for a downloaded external motion source.

Read-only: reports just enough to judge CHOREO compatibility (shapes, dof,
fps hints) without importing the source's training stack. Handles the formats
the discovery manifest flags as relevant:

  - .pt / .pth   TorchScript or state_dict policy checkpoint (file size + load probe)
  - .onnx        ONNX policy (file size; opset/io if `onnx` is installed)
  - .csv         LAFAN1-style retargeted clip (column count -> base+joints split)
  - .npz / .npy  array dumps (array names + shapes)
  - .pkl         GMT-style motion (keys + shapes if it is a plain dict)

Usage:
  python scripts/inspect_external_motion_source.py <path> [<path> ...]
"""
import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
GMT_G1_DOF = 23  # CHOREO target; LAFAN1 G1 CSV carries the fuller ~29-dof set


def human_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.1f}{unit}"
        size /= 1024
    return f"{size:.1f}GB"


def inspect_csv(path: Path) -> None:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        header = handle.readline()
        rows = sum(1 for _ in handle) + 1
    ncols = len(header.split(","))
    print(f"  csv: {ncols} columns, ~{rows} rows")
    if ncols >= 8:
        joints = ncols - 7
        print(f"  LAFAN1-style guess: 7 floating-base cols + {joints} joint cols")
        print(f"  CHOREO note: GMT g1 uses {GMT_G1_DOF} dof; "
              f"{joints} joints needs a subset/order mapping to gmt_g1_23")


def inspect_npz(path: Path) -> None:
    import numpy as np
    data = np.load(str(path), allow_pickle=True)
    if hasattr(data, "files"):
        for key in data.files:
            arr = data[key]
            print(f"  {key}: shape={getattr(arr, 'shape', None)} dtype={getattr(arr, 'dtype', None)}")
    else:
        print(f"  array: shape={data.shape} dtype={data.dtype}")


def inspect_pkl(path: Path) -> None:
    import pickle
    with path.open("rb") as handle:
        obj = pickle.load(handle)
    if isinstance(obj, dict):
        for key, val in obj.items():
            shape = getattr(val, "shape", None)
            print(f"  {key}: {'shape=' + str(shape) if shape is not None else type(val).__name__}")
    else:
        print(f"  pickled object of type {type(obj).__name__}")


def inspect_checkpoint(path: Path) -> None:
    try:
        import torch
    except ImportError:
        print("  torch not available; size-only probe")
        return
    try:
        obj = torch.jit.load(str(path), map_location="cpu")
        print("  loads as TorchScript (torch.jit.load OK) — rollout-ready format")
        params = sum(p.numel() for p in obj.parameters())
        if params:
            print(f"  ~{params/1e6:.2f}M parameters")
        return
    except Exception:
        pass
    try:
        obj = torch.load(str(path), map_location="cpu", weights_only=False)
        if isinstance(obj, dict):
            keys = list(obj.keys())[:10]
            print(f"  state_dict / dict with keys (first 10): {keys}")
        else:
            print(f"  loads as {type(obj).__name__} (not TorchScript)")
    except Exception as exc:
        print(f"  could not load with torch: {exc}")


def inspect_onnx(path: Path) -> None:
    try:
        import onnx
    except ImportError:
        print("  onnx not installed; size-only probe")
        return
    model = onnx.load(str(path))
    print(f"  onnx ir_version={model.ir_version}")
    for inp in model.graph.input:
        print(f"  input: {inp.name}")
    for out in model.graph.output:
        print(f"  output: {out.name}")


DISPATCH = {
    ".csv": inspect_csv,
    ".npz": inspect_npz,
    ".npy": inspect_npz,
    ".pkl": inspect_pkl,
    ".pt": inspect_checkpoint,
    ".pth": inspect_checkpoint,
    ".onnx": inspect_onnx,
}


def inspect_path(path: Path) -> None:
    if not path.exists():
        print(f"{path}: MISSING")
        return
    print(f"{path}  ({human_size(path.stat().st_size)})")
    handler = DISPATCH.get(path.suffix.lower())
    if handler is None:
        print(f"  no inspector for suffix {path.suffix!r}; size only")
        return
    try:
        handler(path)
    except Exception as exc:
        print(f"  inspection error: {exc}")


def inspect_source(name: str) -> None:
    """Report status of a named source via its diffusion config or the manifest."""
    import yaml
    cfg_path = REPO_ROOT / "configs" / "sources" / f"diffusion_{name}.yaml"
    # also accept the exact source_name used in a diffusion config
    if not cfg_path.exists():
        for candidate in (REPO_ROOT / "configs" / "sources").glob("diffusion_*.yaml"):
            data = yaml.safe_load(candidate.read_text(encoding="utf-8"))
            if data.get("source_name") == name or data.get("model", {}).get("name") == name:
                cfg_path = candidate
                break
    if cfg_path.exists():
        from middle_architecture.source_adapters.diffusion_motion import (
            DiffusionMotionAdapter, DiffusionSourceConfig,
        )
        config = DiffusionSourceConfig.from_yaml(str(cfg_path))
        adapter = DiffusionMotionAdapter(config)
        availability = adapter.model_available()
        print(f"diffusion source: {config.source_name} (model={config.model_name})")
        print(f"  config: {cfg_path.relative_to(REPO_ROOT).as_posix()}")
        print(f"  license: {config.license}  skeleton: {config.skeleton}  fps: {config.fps}")
        print(f"  repo present: {availability['repo_present']} ({availability['repo_dir']})")
        print(f"  checkpoint present: {availability['checkpoint_present']} "
              f"({availability['checkpoint_path']})")
        print(f"  model available for generation: {availability['available']}")
        print(f"  SkillMotion conversion supported: {adapter.conversion_supported}")
        print(f"  supported retarget profiles: {sorted(adapter.supported_retarget_profiles)}")
        print("  full-body SMPL/HumanML3D -> G1 retargeting: not implemented")
        return
    # fall back to the discovery manifest
    manifest = REPO_ROOT / "external" / "motion_sources" / "sources_manifest.yaml"
    if manifest.exists():
        data = yaml.safe_load(manifest.read_text(encoding="utf-8"))
        for src in data.get("sources") or []:
            if src.get("name") == name:
                print(f"manifest source: {name}")
                for key in ("source_type", "category", "license", "download_status",
                            "can_export_qpos_qvel", "conversion_path"):
                    print(f"  {key}: {src.get(key)}")
                return
    print(f"unknown source: {name} (no diffusion config or manifest entry)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="*", help="files to inspect")
    parser.add_argument("--source", default=None,
                        help="report status of a named source (diffusion config or manifest)")
    args = parser.parse_args()
    if args.source:
        inspect_source(args.source)
    if not args.paths and not args.source:
        parser.error("provide file path(s) and/or --source NAME")
    for raw in args.paths:
        inspect_path(Path(raw))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
