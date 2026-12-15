"""N4 smoke validation for RLPolicyRolloutAdapter placeholder mode.

Checks (no real policy assets required, no runtime changes):
  1. The example source config parses and validates.
  2. Invalid configs raise ValueError naming the file and key.
  3. Placeholder conversion produces a Skill with source.type=rl_rollout,
     role metadata, explicit placeholder marks, and reused feature extraction.
  4. DOF / joint-order / quaternion-order incompatibilities fail before export.
  5. The exported entry round-trips through save/load.
  6. The CLI script exports the placeholder entry with exit 0.
  7. No CHOREO runtime module imports the RL rollout adapter (offline only).
"""
import copy
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from source_adapter.skill import load_skill
from source_adapter.rl.rl_policy_rollout import (
    RLPolicyRolloutAdapter,
    RLRolloutSourceConfig,
    make_placeholder_recording,
)

CONFIG_PATH = REPO_ROOT / "configs" / "sources" / "rl_rollout_example.yaml"
SMOKE_ROOT = REPO_ROOT / "outputs" / "rl_rollout_smoke"


def expect_value_error(build, must_mention):
    try:
        build()
    except ValueError as exc:
        message = str(exc)
        for token in must_mention:
            assert token in message, f"ValueError must mention {token!r}: {message}"
        return
    raise AssertionError(f"expected ValueError mentioning {must_mention}")


def main() -> int:
    # 1. example config parses
    config = RLRolloutSourceConfig.from_yaml(str(CONFIG_PATH))
    assert config.mode == "placeholder"
    assert config.joint_order == "gmt_g1_23"
    assert config.role.skill_type == "recovery"
    assert config.role.recovery_tag == "safe_reentry"
    print("config parse OK")

    # 2. invalid configs raise ValueError naming file and key
    base = yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as tmp:
        bad_path = Path(tmp) / "bad.yaml"

        broken = copy.deepcopy(base)
        del broken["rollout"]["joint_order"]
        bad_path.write_text(yaml.safe_dump(broken), encoding="utf-8")
        expect_value_error(
            lambda: RLRolloutSourceConfig.from_yaml(str(bad_path)),
            ["bad.yaml", "joint_order"],
        )

        broken = copy.deepcopy(base)
        broken["mode"] = "imaginary"
        bad_path.write_text(yaml.safe_dump(broken), encoding="utf-8")
        expect_value_error(
            lambda: RLRolloutSourceConfig.from_yaml(str(bad_path)),
            ["bad.yaml", "mode"],
        )

        broken = copy.deepcopy(base)
        broken["recording"]["root_quat_order"] = "wxyz"
        bad_path.write_text(yaml.safe_dump(broken), encoding="utf-8")
        expect_value_error(
            lambda: RLRolloutSourceConfig.from_yaml(str(bad_path)),
            ["bad.yaml", "root_quat_order"],
        )
    print("invalid config rejection OK")

    # 3. placeholder conversion
    recording = make_placeholder_recording(config)
    assert recording.placeholder is True
    adapter = RLPolicyRolloutAdapter(config)
    motion = adapter.convert(recording)
    assert motion.name == f"{config.skill_name}_placeholder"
    assert motion.source.type == "rl_rollout"
    assert motion.source.adapter == "RLPolicyRolloutAdapter"
    assert motion.source.metadata.get("placeholder") is True
    assert motion.source.metadata.get("placeholder_basis") == config.placeholder_base_skill
    assert motion.semantic_metadata.get("placeholder") is True
    assert "PLACEHOLDER" in motion.semantic_metadata.get("description", "")
    assert motion.tracker_audit["gmt_g1"]["status"] == "placeholder_not_playable"
    assert motion.role.skill_type == "recovery"
    assert motion.role.recovery_tag == "safe_reentry"
    assert motion.role.target_safe_state == "stand_ready"
    for feature_key in ("qvel", "heading", "left_foot_contact", "right_foot_contact",
                        "entry_window", "exit_window"):
        assert feature_key in motion.features, f"missing feature: {feature_key}"
    assert motion.qpos.shape == (config.placeholder_num_frames, 7 + config.dof)
    assert motion.qvel.shape == (config.placeholder_num_frames, 6 + config.dof)
    print("placeholder conversion OK")

    # 4. compatibility failures happen before export
    bad = make_placeholder_recording(config)
    bad.qpos = bad.qpos[:, :-1]
    expect_value_error(lambda: adapter.convert(bad), ["qpos shape", "dof=23"])

    bad = make_placeholder_recording(config)
    bad.qvel = bad.qvel[:, :-2]
    expect_value_error(lambda: adapter.convert(bad), ["qvel shape"])

    bad = make_placeholder_recording(config)
    bad.root_quat_order = "wxyz"
    expect_value_error(lambda: adapter.convert(bad), ["root_quat_order"])

    bad_config = copy.deepcopy(config)
    bad_config.joint_order = "isaac_g1_29"
    expect_value_error(
        lambda: RLPolicyRolloutAdapter(bad_config).convert(make_placeholder_recording(config)),
        ["joint_order"],
    )
    print("compatibility checks OK")

    # 5 + 6. CLI export to a scratch library, then round-trip load
    if SMOKE_ROOT.exists():
        shutil.rmtree(SMOKE_ROOT)
    SMOKE_ROOT.mkdir(parents=True)
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / "rollout_rl_policy_to_skill.py"),
         "--config", str(CONFIG_PATH), "--output", str(SMOKE_ROOT)],
        cwd=str(REPO_ROOT), stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    output = result.stdout.decode("utf-8", errors="replace")
    assert result.returncode == 0, f"CLI failed:\n{output}"
    assert "PLACEHOLDER MODE" in output, output
    exported = [path.parent for path in SMOKE_ROOT.glob("*/metadata.yaml")]
    assert len(exported) == 1, exported
    loaded = load_skill(str(SMOKE_ROOT), exported[0].name)
    assert loaded.action_id == config.skill_name
    assert loaded.asset_id == exported[0].name
    assert loaded.source.type == "rl_rollout"
    assert loaded.source.metadata.get("placeholder") is True
    assert loaded.role.recovery_tag == "safe_reentry"
    expected_frames = int(
        round((config.placeholder_num_frames - 1) * 30.0 / config.fps)
    ) + 1
    assert loaded.fps == 30.0
    assert loaded.num_frames == expected_frames
    assert loaded.source.metadata["temporal_normalization"]["source_fps"] == config.fps
    print("CLI export + round-trip OK")

    # 7. the runtime loop does not import the RL rollout adapter
    runtime_modules = [
        REPO_ROOT / "execution_runtime" / "orchestrator.py",
        REPO_ROOT / "execution_runtime" / "tracker" / "gmt_runner.py",
        REPO_ROOT / "execution_runtime" / "tracker" / "adapter.py",
    ]
    for module in runtime_modules:
        text = module.read_text(encoding="utf-8")
        assert "rl_policy_rollout" not in text, (
            f"{module.name} must not reference the RL rollout adapter (offline only)"
        )
    print("no online RL execution in runtime loop OK")

    print("RL rollout adapter smoke validation passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
