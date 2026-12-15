"""Small runnable check for the Table 1 Phase 1 contract."""
from __future__ import annotations

import json
from pathlib import Path
import sys

import yaml


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.main_table.methods import MethodExecutionResult


def main() -> None:
    base = ROOT / "experiments" / "main_table"
    required = [
        base / "config" / "main_table.yaml",
        base / "methods" / "base.py",
        base / "schemas" / "prompt.schema.json",
        base / "schemas" / "method_execution_result.schema.json",
        base / "schemas" / "raw_trial.schema.json",
        base / "results" / "phase1_local_audit.json",
    ]
    assert all(path.is_file() for path in required)

    config = yaml.safe_load(required[0].read_text(encoding="utf-8"))
    assert config["methods"] == ["textop", "uniact", "omg", "ardy_sonic", "from_w1", "choreo"]
    assert config["sequence_lengths"] == [1, 2, 3, 5, 8]
    assert len(config["seeds"]) == config["repetitions"] == 1
    assert config["prompt_variants_per_task"] == 1
    assert config["execution"]["zero_test_time_adaptation"] is True
    assert config["gpu"]["preserve_library_expansion_resources"] is True

    schemas = [json.loads(path.read_text(encoding="utf-8")) for path in required[2:5]]
    assert all(schema["type"] == "object" and schema["required"] for schema in schemas)
    assert "gold_action_ids" not in schemas[1]["properties"]

    result = MethodExecutionResult(method="choreo", prompt="Walk forward.").to_dict()
    assert result["method"] == "choreo" and "gold_action_ids" not in result
    print(json.dumps({"phase": 1, "status": "passed", "checked_files": len(required)}))


if __name__ == "__main__":
    main()
