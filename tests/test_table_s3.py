"""Tracker profiles must match paper Table S3."""
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
TABLE_S3 = {
    "sonic_g1": (1762, 29, 50, 50, 500),
    "mimiclite_g1": (839, 29, 50, 50, 200),
    "twist2_g1": (1432, 29, 100, 50, 1000),
    "opentrack_g1": (162, 29, 50, 50, 500),
    "hact_g1": (1821, 21, 50, 50, 1000),
    "holomotion_g1": (604, 29, 50, 50, 500),
    "protomotions_gtp_g1": ("auto", 29, 50, 50, 1000),
    "humanoid_gpt_g1": (136, 29, 50, 50, 250),
}


@pytest.mark.parametrize("tracker", sorted(TABLE_S3))
def test_profile_matches_table_s3(tracker):
    cfg = yaml.safe_load((ROOT / "configs/trackers" / f"{tracker}.yaml").read_text())
    obs, out, ctrl, ref, sim = TABLE_S3[tracker]
    assert cfg["observation_dimension"] == obs
    assert cfg["policy_output_dimension"] == out
    assert float(cfg["control_frequency_hz"]) == ctrl
    assert float(cfg["reference_frequency_hz"]) == ref
    assert float(cfg["simulation_frequency_hz"]) == sim


def test_tie_break_order_matches_app_c():
    assert sorted(TABLE_S3) == [
        "hact_g1", "holomotion_g1", "humanoid_gpt_g1", "mimiclite_g1",
        "opentrack_g1", "protomotions_gtp_g1", "sonic_g1", "twist2_g1",
    ]
