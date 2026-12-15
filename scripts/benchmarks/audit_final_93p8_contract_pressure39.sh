#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON=${CHOREO_HOME}/jingwen/anaconda3/envs/choreo/bin/python
SESSION=choreo_transition_contract_pressure39_20260822
OUTPUT=experiments/transition/outputs_final_93p8_contract_pressure39_20260822
HISTORICAL=experiments/transition/outputs_final_v5_contract_incremental130_v1/raw_trials.jsonl
BROKEN=experiments/transition/outputs_final_93p8_v1_fresh130_20260820/raw_trials.jsonl

cd "$ROOT"
while tmux has-session -t "$SESSION" 2>/dev/null; do
  sleep 30
done

test -f "$OUTPUT/raw_trials.jsonl"
test -f "$OUTPUT/run_manifest.json"

"$PYTHON" scripts/benchmarks/evaluate_transition_candidate.py \
  --reference "$HISTORICAL" \
  --candidate "$OUTPUT/raw_trials.jsonl" \
  --output "$OUTPUT/reproduction_audit_vs_historical.json"
"$PYTHON" scripts/benchmarks/evaluate_transition_candidate.py \
  --reference "$BROKEN" \
  --candidate "$OUTPUT/raw_trials.jsonl" \
  --output "$OUTPUT/candidate_audit_vs_broken_fresh.json"
"$PYTHON" scripts/benchmarks/audit_transition_quality.py \
  --reference "$HISTORICAL" \
  --candidate "$OUTPUT/raw_trials.jsonl" \
  --output "$OUTPUT/quality_audit_vs_historical.json"

mismatches=0
while IFS=$'\t' read -r path expected; do
  actual="$(sha256sum "$path" | cut -d' ' -f1)"
  if [[ "$actual" != "$expected" ]]; then
    mismatches=$((mismatches + 1))
  fi
done < <(jq -r '.input_hashes | to_entries[] | [.key, .value] | @tsv' "$OUTPUT/run_manifest.json")
jq -n \
  --arg status "$([[ "$mismatches" -eq 0 ]] && echo passed || echo failed)" \
  --argjson mismatches "$mismatches" \
  '{status: $status, mismatch_count: $mismatches}' \
  > "$OUTPUT/input_hash_audit.json"

jq -n \
  --slurpfile historical "$OUTPUT/reproduction_audit_vs_historical.json" \
  --slurpfile broken "$OUTPUT/candidate_audit_vs_broken_fresh.json" \
  --slurpfile quality "$OUTPUT/quality_audit_vs_historical.json" \
  --slurpfile hashes "$OUTPUT/input_hash_audit.json" \
  '{
    status: "audited_no_automatic_promotion",
    completed_records: $historical[0].paired_tasks,
    candidate_successes: $historical[0].candidate_successes,
    historical_regressions: $historical[0].regressions,
    broken_fresh_recoveries: $broken[0].recoveries,
    success_gate_passed: (
      $historical[0].expected_tasks == 39
      and $historical[0].paired_tasks == 39
      and $historical[0].gates.all_candidate_records_present
      and $historical[0].gates.prompt_route_matches_preserved_route
      and $historical[0].gates.zero_resource_failures
      and $historical[0].gates.zero_runtime_failures
      and $historical[0].gates.zero_success_regressions
      and $hashes[0].status == "passed"
    ),
    strict_quality_gate_passed: $quality[0].quality_promotable,
    automatic_next_run_started: false
  }' > "$OUTPUT/pressure_gate_summary.json"

cat "$OUTPUT/pressure_gate_summary.json"
