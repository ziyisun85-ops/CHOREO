"""Strict UTF-8 report output shared by offline tools and live execution."""
import json
from pathlib import Path


def write_json(path, value):
    """Create a new report; reject non-finite values and existing files."""
    text = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        stream.write(text)
