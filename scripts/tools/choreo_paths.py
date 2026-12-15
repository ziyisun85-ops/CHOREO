"""Location of experiment outputs, shared by the paper-reproduction scripts.

Set ``CHOREO_OUTPUTS`` to the directory that holds the frozen runs
(``outline_transition_nogmt_20261105_v3`` etc.). Defaults to ``<repo>/outputs``.
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUTPUTS = Path(os.environ.get("CHOREO_OUTPUTS") or ROOT / "outputs").expanduser()
