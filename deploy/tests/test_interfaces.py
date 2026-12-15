"""Public command, configuration and export boundaries; no motor I/O."""
import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import yaml

from deploy.cli import main
from deploy.catalog import project_catalog, tracker_status
from deploy.config import ROOT, hardware_blockers, load_config, sha256, validate_live_config
from deploy.contracts import PROTOCOL, SDK_REVISION, CYCLONEDDS_VERSION, CYCLONEDDS_REVISION
from deploy.policies import require_live_adapters
from deploy.io import write_json
from deploy.package import export_package
from deploy.tests.test_live import live_config


class InterfaceTests(unittest.TestCase):
    def test_project_catalog_keeps_six_trackers_separate_from_live_adapters(self):
        catalog = project_catalog()
        self.assertEqual(len(catalog), 6)
        self.assertEqual(
            {name for name, row in catalog.items() if row["simulation_integration_enabled"]},
            {"gmt_g1", "sonic_g1"},
        )
        status = tracker_status()
        self.assertEqual(status["live_adapter_count"], 2)
        self.assertFalse(
            next(r for r in status["trackers"] if r["tracker_id"] == "twist2_g1")[
                "software_executable_with_config"
            ]
        )
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(io.StringIO()):
            path = Path(temp) / "status.json"
            self.assertEqual(main(["tracker-status", "--output", str(path)]), 0)
            self.assertEqual(json.loads(path.read_text())["project_tracker_count"], 6)

    def test_unimplemented_tracker_is_rejected_before_motor_writer(self):
        config = live_config()
        config["trackers"]["opentrack_g1"] = "configs/trackers/opentrack_g1.yaml"
        with self.assertRaisesRegex(ValueError, "native real-robot policy adapter"):
            require_live_adapters(config, ["opentrack_g1"])
        with self.assertRaisesRegex(ValueError, "no configured profile"):
            require_live_adapters(live_config(), ["opentrack_g1"])
        with tempfile.TemporaryDirectory() as temp:
            from deploy.runner import run

            base = Path(temp)
            config_path = base / "config.yaml"
            config_path.write_text(yaml.safe_dump(config))
            with patch(
                "deploy.runner.load_bundle",
                return_value=(
                    {"segments": [{"tracker_id": "opentrack_g1"}]},
                    [({"tracker_id": "opentrack_g1"}, None)],
                ),
            ), patch("deploy.runner.Writer") as writer:
                with self.assertRaisesRegex(ValueError, "native real-robot policy adapter"):
                    run(config_path, base / "bundle.json", base / "run", PROTOCOL)
                writer.assert_not_called()
                self.assertFalse((base / "run").exists())

    def test_offline_imports_do_not_load_runner_or_sdk(self):
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import deploy.cli; import deploy.diagnostics; "
                'assert not ({"deploy.runner", "deploy.transport", "deploy.unitree", '
                '"unitree_sdk2py", "torch", "onnxruntime"} & sys.modules.keys())',
            ],
            check=True,
        )

    def test_check_reports_failure_and_preserves_existing_output(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stdout(
            io.StringIO()
        ), contextlib.redirect_stderr(io.StringIO()):
            path = Path(temp) / "report.json"
            with patch("deploy.audit.preflight", return_value={"resource_status": "failed"}):
                self.assertEqual(main(["check", "--output", str(path)]), 2)
                self.assertEqual(main(["check", "--output", str(path)]), 2)
            self.assertEqual(json.loads(path.read_text()), {"resource_status": "failed"})

    def test_live_template_rejected_before_writer_creation(self):
        with tempfile.TemporaryDirectory() as temp, contextlib.redirect_stderr(io.StringIO()):
            with patch("deploy.runner.Writer") as writer:
                self.assertEqual(
                    main(
                        [
                            "run",
                            "--config",
                            str(ROOT / "deploy/configs/g1_29dof.yaml"),
                            "--bundle",
                            str(Path(temp) / "absent.json"),
                            "--output-dir",
                            str(Path(temp) / "run"),
                            "--protocol",
                            PROTOCOL,
                        ]
                    ),
                    2,
                )
                writer.assert_not_called()
                self.assertFalse((Path(temp) / "run").exists())

    def test_missing_live_numbers_have_field_specific_errors(self):
        for invalid in (None, "1.0", True, float("nan")):
            config = live_config()
            config["live"]["gain_ramp_s"] = invalid
            with self.subTest(value=invalid), self.assertRaisesRegex(
                ValueError, "live.gain_ramp_s"
            ):
                validate_live_config(config)
        config = live_config()
        config["hardware"]["max_kd"] = None
        self.assertTrue(hardware_blockers(config))

    def test_installer_reads_the_same_pins_as_runtime(self):
        result = subprocess.run(
            [sys.executable, str(ROOT / "deploy/contracts.py")],
            check=True,
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            result.stdout.split(), [SDK_REVISION, CYCLONEDDS_VERSION, CYCLONEDDS_REVISION]
        )
        self.assertIn(
            f"cyclonedds=={CYCLONEDDS_VERSION}", (ROOT / "deploy/requirements.txt").read_text()
        )

    def test_report_rejects_nan_without_creating_a_file(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / "report.json"
            with self.assertRaises(ValueError):
                write_json(target, {"time": float("nan")})
            self.assertFalse(target.exists())

    def test_export_excludes_generated_and_private_files(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp) / "source"
            root.mkdir()
            (root / "agent.md").write_text("test protocol")
            for name in (
                "deploy/__main__.py",
                "deploy/contracts.py",
                "deploy/install.ps1",
                "deploy/python.ps1",
                "deploy/native_crc/CMakeLists.txt",
                "deploy/native_crc/crc.c",
                "execution_runtime/__init__.py",
                "deploy/artifacts/old/__main__.py",
                "deploy/vendor/unused.py",
                "deploy/.venv/environment.py",
                "deploy/configs/private_machine.yaml",
            ):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("# test fixture")
            (root / "deploy/configs/recipe.example.yaml").write_text("schema_version: 1")
            (root / "routing.yaml").write_text("test: true")
            config = load_config()
            config["simulation_routing_config"] = str(root / "routing.yaml")
            for name in config["trackers"]:
                assets = root / "models" / name
                assets.mkdir(parents=True)
                profile = {"name": name, "control_frequency_hz": 50}
                keys = (
                    ("checkpoint", "secondary_checkpoint")
                    if name == "sonic_g1"
                    else ("checkpoint",)
                )
                for key in keys:
                    asset = assets / (key + ".bin")
                    asset.write_bytes(b"test model bytes; never inferred")
                    profile[key], profile[key + "_sha256"] = str(asset), sha256(asset)
                (assets / "observation_config.yaml").write_text("test: true")
                path = root / (name + ".yaml")
                path.write_text(yaml.safe_dump(profile))
                config["trackers"][name] = str(path)
            (root / "config.yaml").write_text(yaml.safe_dump(config))
            with patch("deploy.package.ROOT", root):
                destination = Path(temp) / "package"
                export_package(root / "config.yaml", destination)
            manifest = json.loads((destination / "package_sha256.json").read_text())
            self.assertIn("provenance/tracker_catalog.json", manifest)
            self.assertIn("deploy/contracts.py", manifest)
            self.assertIn("deploy/install.ps1", manifest)
            self.assertIn("deploy/python.ps1", manifest)
            self.assertIn("deploy/native_crc/crc.c", manifest)
            self.assertIn("execution_runtime/__init__.py", manifest)
            self.assertFalse(
                any(
                    token in p
                    for p in manifest
                    for token in ("private_machine", "artifacts", "vendor", ".venv")
                )
            )
            self.assertTrue(
                all(sha256(destination / p) == digest for p, digest in manifest.items())
            )
            self.assertFalse(any(p.is_symlink() for p in destination.rglob("*")))


if __name__ == "__main__":
    unittest.main()
