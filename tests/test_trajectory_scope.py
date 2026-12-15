"""Paper trajectory scope: 3,102 valid assets (Motion 2,950 / RL 76 / Generate 76)."""
import collections
import hashlib
import json
from pathlib import Path

LIST = Path(__file__).resolve().parents[1] / "experiments/trajectory_scope/assets_3102.json"


def test_frozen_3102_asset_list():
    assert hashlib.sha256(LIST.read_bytes()).hexdigest().startswith("3ac3b78d250b56c1")
    rows = [r for r in json.loads(LIST.read_text()) if r["valid"]]
    assert len(rows) == len({r["asset_id"] for r in rows}) == 3102
    assert collections.Counter(r["source"] for r in rows) == {"motion": 2950, "rl": 76, "generate": 76}
