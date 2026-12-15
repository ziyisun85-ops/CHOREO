#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT=${CHOREO_ROOT}
RUNTIME_PYTHON=${CONDA_ROOT}/envs/tangshengyi_env/bin/python
CHECK_PYTHON=${CONDA_ROOT}/bin/python
OUTPUT_DIR="$REPO_ROOT/experiments/transition/outputs_table3_full400x5_gmt_cpu_20260825"
SMOKE_DIR="$REPO_ROOT/experiments/transition/outputs_table3_full400x5_gmt_cpu_smoke_20260825"
LOG_PATH="$OUTPUT_DIR/tmux_run.log"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export PYTHONUNBUFFERED=1

MIN_FREE_KIB=$((8 * 1024 * 1024))
FREE_KIB=$(df -Pk "$REPO_ROOT" | awk 'NR == 2 {print $4}')
if [[ -z "$FREE_KIB" || "$FREE_KIB" -lt "$MIN_FREE_KIB" ]]; then
  echo "Need at least 8 GiB free under $REPO_ROOT; found ${FREE_KIB:-unknown} KiB." >&2
  exit 1
fi

mkdir -p "$OUTPUT_DIR"
exec > >(tee -a "$LOG_PATH") 2>&1

cd "$REPO_ROOT"

echo "[$(date --iso-8601=seconds)] phase=preflight"
echo "[$(date --iso-8601=seconds)] free_space_kib=$FREE_KIB"
"$RUNTIME_PYTHON" -m py_compile \
  experiments/transition/run.py \
  scripts/benchmarks/analyze_transition_significance.py \
  scripts/benchmarks/validate_transition_full400_five_method.py
"$RUNTIME_PYTHON" experiments/transition/run.py --self-check
"$CHECK_PYTHON" - <<'PY'
import importlib.machinery
import sys
import types

# These unit tests exercise routing logic without instantiating a real tracker.
# The actual benchmark below uses the real torch-enabled runtime environment.
torch_stub = types.ModuleType("torch")
torch_stub.__spec__ = importlib.machinery.ModuleSpec("torch", loader=None)
sys.modules["torch"] = torch_stub
import pytest
raise SystemExit(pytest.main([
    "-q", "tests/test_transition_mainline.py", "tests/test_tracker_routing.py"
]))
PY

if [[ ! -f "$SMOKE_DIR/run_manifest.json" ]]; then
  echo "[$(date --iso-8601=seconds)] phase=current-five-method-smoke"
  "$RUNTIME_PYTHON" experiments/transition/run.py \
    --methods direct fixed_hermite fixed_stand_bridge motion_matching choreo \
    --device cpu \
    --protocol transition_only \
    --smoke \
    --output-dir "$SMOKE_DIR" \
    --no-resume
fi

"$RUNTIME_PYTHON" - "$SMOKE_DIR/raw_trials.jsonl" <<'PY'
import collections
import json
import pathlib
import sys

rows = [json.loads(line) for line in pathlib.Path(sys.argv[1]).read_text().splitlines() if line]
counts = collections.Counter((row["method"], row["sequence_length"]) for row in rows)
assert len(rows) == 20, len(rows)
assert len({row["trial_key"] for row in rows}) == 20
assert set(counts.values()) == {1}
assert not [row for row in rows if row.get("failure_category") in {"resource_failure", "runtime_failure", "scope_exclusion"}]
print("PASS current five-method smoke: 20 unique records, one task per method/length")
PY

echo "[$(date --iso-8601=seconds)] phase=full400x5"
"$RUNTIME_PYTHON" experiments/transition/run.py \
  --methods direct fixed_hermite fixed_stand_bridge motion_matching choreo \
  --device cpu \
  --protocol transition_only \
  --output-dir "$OUTPUT_DIR" \
  --resume

echo "[$(date --iso-8601=seconds)] phase=validation"
"$RUNTIME_PYTHON" scripts/benchmarks/validate_transition_full400_five_method.py \
  --output-dir "$OUTPUT_DIR"

echo "[$(date --iso-8601=seconds)] phase=heldout-significance"
"$RUNTIME_PYTHON" scripts/benchmarks/analyze_transition_significance.py \
  --raw "$OUTPUT_DIR/raw_trials.jsonl" \
  --exclude-task-manifest experiments/transition/config/fair_transition_tasks_130.json \
  --output-dir "$OUTPUT_DIR/results/significance_heldout270" \
  --bootstrap-iterations 10000

echo "[$(date --iso-8601=seconds)] status=complete"
