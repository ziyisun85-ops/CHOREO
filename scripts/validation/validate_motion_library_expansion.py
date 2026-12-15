"""Small structural check for the motion-library expansion runner."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np

from scripts.expand_motion_library import _fingerprint, _load_source_motion, _semantic_label
from source_adapter.segmentation.labeling import source_label_hint
from source_adapter.qpos.qpos_clip import canonical_g1_dof
from source_adapter.onboarding.asset_inspector import inspect_asset


qpos = np.zeros((2, 30), dtype=np.float32)
assert _fingerprint(qpos) == _fingerprint(qpos + 0.00001)
assert _fingerprint(qpos) != _fingerprint(qpos + 0.001)
assert _semantic_label("lafan1_run_subject2") == "running"
assert _semantic_label("three_complete_jumps") == "jumping"
assert _semantic_label("dance_waltz") == "dancing"
assert source_label_hint("official/dance/B_LongDance.pkl") == "dance"
assert source_label_hint("official/karate/M_Move1.pkl") == "fight"
assert source_label_hint("official/bonus/B_Fence1.pkl") == "fight"
mapped, mapping = canonical_g1_dof(np.arange(29, dtype=np.float32)[None, :])
assert mapped.shape == (1, 23)
assert mapping["source_dof"] == 29
assert mapping["dropped_joints"] == [
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
openhe_samples = sorted(
    (Path("external_assets/motion_sources/openhe_g1/raw")).rglob("*.pkl")
)
if openhe_samples:
    openhe = inspect_asset(openhe_samples[0])
    assert openhe.source_type == "openhe_qpos"
    assert openhe.offline_convertible and openhe.dof == 23
legacy_samples = sorted(Path("assets/actions/candidates/semantic").glob("*/metadata.yaml"))
if legacy_samples:
    source = legacy_samples[0].parent
    before = legacy_samples[0].read_text(encoding="utf-8")
    motion = _load_source_motion(source, Path("outputs/validation/motion_library_legacy"))
    assert motion.action_id
    assert legacy_samples[0].read_text(encoding="utf-8") == before
print("Motion library expansion dedup and semantic classification passed.")
