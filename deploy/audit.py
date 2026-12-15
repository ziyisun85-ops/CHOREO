from __future__ import annotations

from datetime import datetime, timezone
import importlib.metadata
import importlib.util
import os
import platform
import subprocess
import sys

from deploy.config import ROOT, load_config, load_profile, resolve_path, sha256, hardware_blockers
from deploy.joints import G1_29, GMT_23
from deploy.policies import require_profile
from deploy.contracts import LIVE_ADAPTER_IDS


def git_output(*args, cwd=ROOT):
    result = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, timeout=15)
    return result.stdout.strip() if result.returncode == 0 else None


def environment():
    packages = {}
    for module, distribution in (
        ("numpy", "numpy"),
        ("yaml", "PyYAML"),
        ("scipy", "scipy"),
        ("torch", "torch"),
        ("onnxruntime", "onnxruntime"),
        ("unitree_sdk2py", "unitree-sdk2py"),
    ):
        available = importlib.util.find_spec(module) is not None
        try:
            version = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            version = None
        packages[module] = {"available": available, "version": version}
    return {
        "python": sys.executable,
        "python_realpath": str(resolve_path(sys.executable).resolve()),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
    }


def preflight(config_path):
    config_path = resolve_path(config_path).resolve()
    config = load_config(config_path)
    resources, errors = [], []
    adapter_notes = []
    for tracker_id, profile_path in config["trackers"].items():
        try:
            if tracker_id not in LIVE_ADAPTER_IDS:
                adapter_notes.append(
                    f"{tracker_id}: no native real-robot SDK2 policy adapter; "
                    "simulation support is not hardware admission"
                )
                continue
            p = load_profile(profile_path, tracker_id)
            require_profile(
                p,
                GMT_23 if tracker_id == "gmt_g1" else G1_29,
                2154 if tracker_id == "gmt_g1" else 1762,
            )
            for key in ("checkpoint", "secondary_checkpoint", "robot_model", "runtime_python"):
                if not p.get(key):
                    continue
                path = resolve_path(p[key])
                row = {
                    "tracker": tracker_id,
                    "kind": key,
                    "path": str(path),
                    "resolved_path": str(path.resolve()),
                    "exists": path.is_file(),
                }
                if path.is_file():
                    row["sha256"] = sha256(path)
                    expected = p.get(key + "_sha256")
                    if expected and expected != row["sha256"]:
                        errors.append(f"{tracker_id}: {key} hash mismatch")
                else:
                    errors.append(f"{tracker_id}: missing {key}: {path}")
                resources.append(row)
            if tracker_id != "gmt_g1" and p.get("upstream_root"):
                upstream = resolve_path(p["upstream_root"])
                resources.append(
                    {
                        "tracker": tracker_id,
                        "kind": "upstream_root",
                        "path": str(upstream),
                        "resolved_path": str(upstream.resolve()),
                        "exists": upstream.is_dir(),
                        "expected_revision": p.get("upstream_revision"),
                        "actual_revision": (
                            git_output("rev-parse", "HEAD", cwd=upstream)
                            if (upstream / ".git").exists()
                            else None
                        ),
                        "dirty": (
                            bool(git_output("status", "--porcelain", cwd=upstream))
                            if (upstream / ".git").exists()
                            else None
                        ),
                    }
                )
                if not upstream.is_dir():
                    errors.append(f"{tracker_id}: missing upstream source")
                elif resources[-1]["actual_revision"] not in {None, p.get("upstream_revision")}:
                    errors.append(f"{tracker_id}: upstream revision mismatch")
            if tracker_id == "sonic_g1":
                from deploy.sonic_contract import verify_layout

                obs_path = resolve_path(p["checkpoint"]).parent / "observation_config.yaml"
                verify_layout(obs_path)
                resources.append(
                    {
                        "tracker": tracker_id,
                        "kind": "release_observation_config",
                        "path": str(obs_path),
                        "exists": True,
                        "sha256": sha256(obs_path),
                    }
                )
        except (ValueError, KeyError, OSError) as exc:
            errors.append(f"{tracker_id}: {exc}")
    env = environment()
    for name in ("numpy", "yaml", "scipy", "torch", "onnxruntime"):
        if not env["packages"][name]["available"]:
            errors.append(f"current interpreter missing {name}")
    paths = [
        resolve_path(config_path),
        ROOT / "agent.md",
        resolve_path(config["simulation_routing_config"]),
    ]
    paths += [resolve_path(p) for p in config["trackers"].values()]
    paths += sorted((ROOT / "deploy").glob("*.py"))
    paths += sorted((ROOT / "execution_runtime").rglob("*.py"))
    paths += [
        ROOT / "deploy/install.sh",
        ROOT / "deploy/python",
        ROOT / "deploy/install.ps1",
        ROOT / "deploy/python.ps1",
        ROOT / "deploy/requirements.txt",
    ]
    hashes = {}
    for path in paths:
        if path.is_file():
            hashes[str(path)] = sha256(path)
        else:
            errors.append(f"missing input: {path}")
    blockers = hardware_blockers(config)
    blockers.extend(adapter_notes)
    if not env["packages"]["unitree_sdk2py"]["available"]:
        blockers.append("SDK2 Python is not installed in the current interpreter")
    if os.name == "nt":
        crc_dll = ROOT / "deploy/vendor/choreo-crc-install/bin/choreo_crc.dll"
        if not crc_dll.is_file():
            errors.append(f"missing Windows native CRC library: {crc_dll}")
        else:
            hashes[str(crc_dll)] = sha256(crc_dll)
    return {
        "kind": "deployment_static_audit",
        "benchmark_result": False,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "resource_status": "passed" if not errors else "failed",
        "hardware_ready": False,
        "configuration_ready": not blockers and not errors,
        "hardware_blockers": blockers,
        "adapter_contract_notes": adapter_notes,
        "errors": errors,
        "resources": resources,
        "environment": env,
        "input_sha256": hashes,
        "git_sha": git_output("rev-parse", "HEAD"),
        "git_dirty": bool(git_output("status", "--porcelain", "--untracked-files=normal")),
        "command": [sys.executable, *sys.argv],
        "notes": [
            "GMT uses bundled checkpoint/model; its legacy Windows upstream_root is provenance only.",
            "This audits resources; it neither loads policies nor opens DDS.",
            "Static checks cannot establish physical qualification; run consumes explicit commissioning routes.",
        ],
    }
