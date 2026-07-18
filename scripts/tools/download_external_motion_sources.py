"""Controlled downloader for CHOREO external motion sources.

Asset-discovery helper, not a runtime dependency. Reads
external/motion_sources/sources_manifest.yaml and fetches the small, safe,
license-clean candidates on request.

Safety rules (match the discovery task constraints):
  - DRY RUN BY DEFAULT. Nothing is fetched without --execute.
  - Only an explicit allowlist of sources can be downloaded
    (--source NAME, repeatable). No "download everything" mode.
  - Idempotent: existing clones are left in place (or `git pull` with --update).
  - Downloads land under external/motion_sources/<subdir>/ which is gitignored,
    so binaries are never accidentally committed.
  - Large/gated sources (ProtoMotions, AMASS, diffusion checkpoints) are marked
    not downloadable here and must be handled manually after license review.

Examples:
  # show what would happen (no network)
  python scripts/tools/download_external_motion_sources.py
  # actually clone the Unitree RL Gym repo (small; pretrained G1 policy inside)
  python scripts/tools/download_external_motion_sources.py --source unitree_rl_gym --execute
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
MANIFEST = REPO_ROOT / "external" / "motion_sources" / "sources_manifest.yaml"
EXTERNAL_ROOT = REPO_ROOT / "external" / "motion_sources"

# Allowlist of sources this script will fetch, with the method and target dir.
# Anything not listed here is intentionally manual-only (license/size review).
DOWNLOADABLE = {
    "unitree_rl_gym": {
        "method": "git_clone",
        "url": "https://github.com/unitreerobotics/unitree_rl_gym.git",
        "dest": "rl_policies/unitree_rl_gym",
        "note": "Small repo; pretrained G1 walking policy ships inside it.",
    },
    "unitree_lafan1_retargeting_dataset": {
        "method": "hf_dataset",
        "url": "https://huggingface.co/datasets/unitreerobotics/LAFAN1_Retargeting_Dataset",
        "dest": "datasets/lafan1_retargeting",
        "note": "CC-BY-4.0; large. Requires `huggingface_hub` or git-lfs. "
                "Consider fetching a few CSVs first rather than the whole set.",
    },
    "mdm_motion_diffusion_model": {
        "method": "git_clone",
        "url": "https://github.com/GuyTevet/motion-diffusion-model.git",
        "dest": "diffusion_models/mdm/repo",
        "note": "MIT code repo only (small). The checkpoint + SMPL body models "
                "(gated login) + HumanML3D deps are MANUAL and must be set up in an "
                "isolated env; see external/motion_sources/diffusion_models/mdm/README.md.",
    },
}

MANUAL_ONLY = {
    "nvlabs_protomotions": "Heavy NVIDIA/Isaac stack; verify NVIDIA license before download.",
    "phc_perpetual_humanoid_control": "SMPL/Isaac Gym; not a G1 source.",
    "mld_motion_latent_diffusion": "MIT code, but checkpoint download + SMPL retarget pipeline; manual.",
    "amass": "Research-only license, account registration required. Do not auto-download.",
    "gmt_humanoid_general_motion_tracking": "Already vendored at assets/trackers/gmt_g1/pretrained.pt.",
}


def load_manifest_names():
    data = yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))
    return {s["name"] for s in (data.get("sources") or [])}


def git_clone(spec, dest: Path, execute: bool, update: bool) -> str:
    if dest.exists():
        if update and execute:
            subprocess.check_call(["git", "-C", str(dest), "pull", "--ff-only"])
            return f"updated existing clone at {dest}"
        return f"already present at {dest} (use --update to git pull)"
    if not execute:
        return f"[dry-run] would `git clone {spec['url']}` -> {dest}"
    if shutil.which("git") is None:
        return "ERROR: git not found on PATH"
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(["git", "clone", "--depth", "1", spec["url"], str(dest)])
    return f"cloned -> {dest}"


def hf_dataset(spec, dest: Path, execute: bool, update: bool) -> str:
    if dest.exists() and any(dest.iterdir()):
        return f"already present at {dest}"
    if not execute:
        return (f"[dry-run] would download HF dataset {spec['url']} -> {dest} "
                f"(large; CC-BY-4.0). {spec['note']}")
    try:
        from huggingface_hub import snapshot_download
    except ImportError:
        return ("ERROR: huggingface_hub not installed; "
                "`pip install huggingface_hub` or fetch CSVs manually. "
                f"{spec['note']}")
    dest.mkdir(parents=True, exist_ok=True)
    repo_id = spec["url"].split("huggingface.co/datasets/", 1)[1]
    snapshot_download(repo_id=repo_id, repo_type="dataset", local_dir=str(dest))
    return f"downloaded HF dataset -> {dest}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", action="append", default=[],
                        help="source name to download (repeatable); see manifest")
    parser.add_argument("--execute", action="store_true",
                        help="actually download (default is dry-run)")
    parser.add_argument("--dry-run", action="store_true",
                        help="explicit no-op; dry-run is already the default without --execute")
    parser.add_argument("--update", action="store_true",
                        help="git pull existing clones instead of skipping")
    parser.add_argument("--list", action="store_true",
                        help="list downloadable vs manual-only sources and exit")
    args = parser.parse_args()

    manifest_names = load_manifest_names()

    if args.list or not args.source:
        print("Downloadable (allowlisted) sources:")
        for name, spec in DOWNLOADABLE.items():
            print(f"  - {name}  [{spec['method']}] -> external/motion_sources/{spec['dest']}")
            print(f"      {spec['note']}")
        print("\nManual-only sources (not auto-downloaded):")
        for name, reason in MANUAL_ONLY.items():
            print(f"  - {name}: {reason}")
        if not args.source:
            print("\nNo --source given; nothing to do. "
                  "Add --source NAME [--execute]. (Dry-run unless --execute.)")
            return 0

    unknown = [s for s in args.source if s not in manifest_names]
    if unknown:
        print(f"ERROR: not in manifest: {', '.join(unknown)}")
        return 1

    if not args.execute:
        print("DRY RUN (pass --execute to download)\n")

    rc = 0
    for name in args.source:
        if name in MANUAL_ONLY:
            print(f"{name}: manual-only — {MANUAL_ONLY[name]}")
            continue
        spec = DOWNLOADABLE.get(name)
        if spec is None:
            print(f"{name}: not in the downloadable allowlist; handle manually.")
            continue
        dest = EXTERNAL_ROOT / spec["dest"]
        if spec["method"] == "git_clone":
            result = git_clone(spec, dest, args.execute, args.update)
        elif spec["method"] == "hf_dataset":
            result = hf_dataset(spec, dest, args.execute, args.update)
        else:
            result = f"unknown method {spec['method']}"
        if result.startswith("ERROR"):
            rc = 1
        print(f"{name}: {result}")

    if args.execute:
        print("\nReminder: record downloaded files in "
              "external/motion_sources/sources_manifest.yaml and "
              "assets/external_policies/manifest.yaml.")
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
