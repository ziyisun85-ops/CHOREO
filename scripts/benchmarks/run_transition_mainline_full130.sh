#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON=${CHOREO_HOME}/jingwen/anaconda3/envs/choreo/bin/python
PYTEST=${CONDA_ROOT}/bin/pytest
DEVICE="${CHOREO_TRANSITION_DEVICE:-cpu}"
PREFLIGHT="experiments/transition/outputs_transition_mainline_preflight_actionscoped_continuity_cpu_20260825"
FULL="experiments/transition/outputs_transition_mainline_full130_actionscoped_continuity_cpu_20260825"

cd "$ROOT"

if [[ "$DEVICE" != "cpu" ]]; then
  echo "Canonical final_93p8_v1 validation must run on CPU; got device=$DEVICE" >&2
  exit 2
fi

if [[ -e "$PREFLIGHT" || -e "$FULL" ]]; then
  echo "Refusing to overwrite an existing mainline output directory." >&2
  echo "preflight=$PREFLIGHT" >&2
  echo "full=$FULL" >&2
  exit 2
fi

mkdir -p "$FULL"
exec > >(tee -a "$FULL/tmux_run.log") 2>&1

echo "phase=mainline_validation started_at=$(date --iso-8601=seconds) device=$DEVICE"
df -h /data
nvidia-smi --query-gpu=index,name,memory.total,memory.used,memory.free,utilization.gpu \
  --format=csv,noheader,nounits || true

available_bytes="$(df --output=avail -B1 /data | tail -1 | tr -d ' ')"
required_bytes=$((2 * 1024 * 1024 * 1024))
if (( available_bytes < required_bytes )); then
  echo "Insufficient disk space: available=$available_bytes required=$required_bytes" >&2
  exit 3
fi

export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

"$PYTHON" -m py_compile \
  experiments/transition/run.py \
  execution_runtime/matcher.py \
  execution_runtime/orchestrator.py \
  execution_runtime/transition/planner.py \
  execution_runtime/tracker/gmt_runner.py \
  scripts/benchmarks/validate_final_transition_run.py
"$PYTEST" -q -p no:cacheprovider \
  tests/test_transition_mainline.py \
  tests/test_tracker_routing.py \
  tests/test_cleanup_contracts.py \
  tests/test_entry_phase_contracts.py
"$PYTHON" experiments/transition/run.py --self-check
"$PYTHON" scripts/validation/validate_transition_planner.py

echo "phase=closed_loop_preflight started_at=$(date --iso-8601=seconds)"
"$PYTHON" experiments/transition/run.py \
  --device "$DEVICE" \
  --methods choreo \
  --protocol final_93p8_v1 \
  --task-id sequence_8_032_v0 \
  --output-dir "$PREFLIGHT" \
  --no-resume
jq --exit-status --slurp '
  length == 1
  and all(.[]; .sequence_success == true)
  and all(.[]; (.action_successes | (length == 8 and all(.[]; . == true))))
  and all(.[]; .failure_category != "resource_failure")
  and all(.[]; .failure_category != "runtime_failure")
  and all(.[]; .protocol == "final_93p8_v1")
  and all(.[]; .tracker_aware == false)
' "$PREFLIGHT/raw_trials.jsonl" >/dev/null

echo "phase=full130 started_at=$(date --iso-8601=seconds)"
"$PYTHON" experiments/transition/run.py \
  --device "$DEVICE" \
  --methods choreo \
  --protocol final_93p8_v1 \
  --task-manifest experiments/transition/config/fair_transition_tasks_130.json \
  --output-dir "$FULL" \
  --no-resume

echo "phase=final_validation started_at=$(date --iso-8601=seconds)"
"$PYTHON" scripts/benchmarks/validate_final_transition_run.py \
  --output-dir "$FULL"

echo "phase=complete completed_at=$(date --iso-8601=seconds)"
