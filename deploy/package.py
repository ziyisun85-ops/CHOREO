"""Build a relocatable deployment directory; dereference model symlinks explicitly."""
import os
from pathlib import Path
import shutil
import yaml
from deploy.config import ROOT, load_config, load_profile, resolve_path, sha256
from deploy.bundle import load_bundle
from deploy.io import write_json


def export_package(config_path, output_dir, bundle_path=None):
    config = load_config(config_path)
    from deploy.policies import require_live_adapters

    require_live_adapters(config, config["trackers"])
    output = Path(output_dir).resolve()
    if output == ROOT or ROOT.is_relative_to(output):
        raise ValueError("output must be a new package directory, not a repository ancestor")
    output.mkdir(parents=True, exist_ok=False)
    # Prune generated directories before traversal; never walk installed environments
    # or recursively discover older exports while creating a new one.
    excluded = {"artifacts", "vendor", ".venv", "__pycache__", ".git"}
    for directory in ("deploy", "execution_runtime"):
        for parent, directories, filenames in os.walk(ROOT / directory, followlinks=False):
            directories[:] = sorted(
                name
                for name in directories
                if name not in excluded
                and not (Path(parent) / name).is_symlink()
                and not (directory == "deploy" and name == "configs")
            )
            for name in sorted(filenames):
                source = Path(parent) / name
                if source.is_symlink():
                    continue
                if source.suffix not in {".py", ".md", ".sh", ".ps1", ".txt", ".c"} and name != "python":
                    continue
                target = output / source.relative_to(ROOT)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)
    for source in (ROOT / "agent.md", ROOT / "LICENSE"):
        if source.is_file():
            shutil.copy2(source, output / source.name)
    if (ROOT / "THIRD_PARTY_LICENSES").is_dir():
        shutil.copytree(ROOT / "THIRD_PARTY_LICENSES", output / "THIRD_PARTY_LICENSES")
    source_profiles = {}
    for name, profile_path in config["trackers"].items():
        profile = load_profile(profile_path, name, verify_models=True)
        source_profiles[name] = {
            "sha256": sha256(resolve_path(profile_path)),
            "profile": dict(profile),
        }
        if name == "sonic_g1" and profile.get("upstream_root"):
            license_path = resolve_path(profile["upstream_root"]) / "LICENSE"
            if license_path.is_file():
                license_target = output / "THIRD_PARTY_LICENSES/sonic/LICENSE"
                license_target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(license_path, license_target)
        asset_dir = output / "assets/trackers" / name
        asset_dir.mkdir(parents=True)
        for key in ("checkpoint", "secondary_checkpoint"):
            if profile.get(key):
                source = resolve_path(profile[key])
                target = asset_dir / source.name
                shutil.copy2(source, target)
                if sha256(target) != profile[key + "_sha256"]:
                    raise ValueError("checkpoint changed during export")
                profile[key] = str(target.relative_to(output))
        if name == "sonic_g1":
            obs = (
                resolve_path(source_profiles[name]["profile"]["checkpoint"]).parent
                / "observation_config.yaml"
            )
            shutil.copy2(obs, asset_dir / obs.name)
        # These are simulation-only locations, not hardware runtime dependencies.
        for key in ("robot_model", "runtime_python", "runtime_imports", "upstream_root"):
            profile.pop(key, None)
        target = output / "configs/trackers" / f"{name}.yaml"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(yaml.safe_dump(profile, sort_keys=False))
        config["trackers"][name] = str(target.relative_to(output))
    provenance = output / "provenance"
    provenance.mkdir()
    from deploy.catalog import project_catalog

    write_json(provenance / "tracker_catalog.json", project_catalog())
    write_json(provenance / "source_profiles.json", source_profiles)
    routing = resolve_path(config["simulation_routing_config"])
    shutil.copy2(routing, provenance / "simulation_routing.yaml")
    config["simulation_routing_config"] = "provenance/simulation_routing.yaml"
    target_config = output / "deploy/configs/g1_29dof.yaml"
    target_config.parent.mkdir(parents=True, exist_ok=True)
    target_config.write_text(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    shutil.copy2(
        ROOT / "deploy/configs/recipe.example.yaml", target_config.parent / "recipe.example.yaml"
    )
    if bundle_path:
        manifest, _ = load_bundle(bundle_path)
        base = Path(bundle_path).resolve().parent
        destination = output / "bundle"
        destination.mkdir()
        shutil.copy2(bundle_path, destination / "bundle.json")
        plan_name = manifest["plan_provenance"]["file"]
        (destination / plan_name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(base / plan_name, destination / plan_name)
        for row in manifest["segments"]:
            target = destination / row["reference"]
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(base / row["reference"], target)
        load_bundle(destination / "bundle.json")
    manifest = {
        str(p.relative_to(output)): sha256(p) for p in sorted(output.rglob("*")) if p.is_file()
    }
    write_json(output / "package_sha256.json", manifest)
    return {
        "output": str(output),
        "files": len(manifest),
        "bytes": sum(p.stat().st_size for p in output.rglob("*") if p.is_file()),
        "hardware_ready": False,
        "note": "Run the platform installer and validate on the actual target computer.",
    }
