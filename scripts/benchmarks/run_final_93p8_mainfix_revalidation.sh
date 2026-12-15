#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON=${CHOREO_HOME}/jingwen/anaconda3/envs/choreo/bin/python
PRESSURE_SESSION=choreo_transition_contract_pressure39_20260822
PRESSURE_DIR=experiments/transition/outputs_final_93p8_contract_pressure39_20260822
TRADEOFF_DIR=experiments/transition/outputs_final_93p8_contract_fresh_only_success3_20260822
FULL_DIR=experiments/transition/outputs_final_93p8_contract_fresh130_20260822
HISTORICAL=experiments/transition/outputs_final_v5_contract_incremental130_v1/raw_trials.jsonl
BROKEN_FRESH=experiments/transition/outputs_final_93p8_v1_fresh130_20260820/raw_trials.jsonl

cd "$ROOT"

check_frozen_inputs() {
  sha256sum --check --strict <<'EOF'
820c0886ca1c8ada113b1193dcf1c7af3a2236980769acbef3a19ee35ef6797b  experiments/main_table/data/action_ontology.yaml
edcaf0e4c421421c9089ac34218e0f2e4255831ad270e8e6e483a0078ed95499  experiments/main_table/data/sequence_2_prompts.jsonl
b53c5c6c56289a6fc5e212d52c545a791879a5e7f31aba6e6529e3469e2bf2e8  experiments/main_table/data/sequence_3_prompts.jsonl
4d209fd3207e732196049fc78c6c2941b7b7ff79def80bb14dcf8a3b610b46aa  experiments/main_table/data/sequence_5_prompts.jsonl
b4b57c8fdd76b64b7f2ee671cce93df9d68c8faf675ccd81a282f0f6d352456e  experiments/main_table/data/sequence_8_prompts.jsonl
d532b1a79dd40d0cf00df4b2a54274edb0f356b6212db444d390baf4b818673e  experiments/main_table/config/skills_formal_snapshot.yaml
b7760fbfa757ef8d4d4183a4f5c594c95b96ed7e306a32dd6d15cec3c532bdf5  configs/harness.yaml
232476a963e21dfb3f3403949b3372f5b50eab3627cc0261f1ebaa50a9fcca83  configs/production_assets.json
7169d7820f82fe7bba7c1c764bf45579aa5eb7e54fbc2c7e1090d4730535df72  configs/transitions.yaml
03afbf789b53e382841872b7450bd43835b43cc7096f84677883c3838e030df2  configs/trackers/gmt_g1.yaml
98aa499d3ce9c1fdad547d8c93494d43bb554f47263680f5ac90fc53101e6f97  experiments/transition/run.py
487ca1900f05b5ca59916299452a123777baf321ea69925a08e65dee68251e54  execution_runtime/matcher.py
40bd6f1bb9ea8ee31f297b666eaaeea4cce6302cc60694024c2bd752c739adff  execution_runtime/orchestrator.py
8354419aabbd935da8537095f04fd7337ca5b7ab5d62a682d272d36ebd39ba13  execution_runtime/robot_state.py
6a20ddd04288e0abd8537a59040eaaa652aea8496daa5661ae563331cec85953  execution_runtime/transition/planner.py
92bd981f77788be6bc13cb44b9426b4f9a20c47a5f4e1558bcd6841403a47c47  execution_runtime/tracker/gmt_runner.py
d79aa513be9670b30c7fbc835d4e68c73c962fce6c66cdcd730fe0fc3fa30707  experiments/transition/config/final_93p8_v1.yaml
3eb14f9893ba88cc5239be9fa691256b79669cbe158920488ffeac6559131279  experiments/transition/config/asset_quality_overrides_c3_b23_b24_dance_throw_c13_c14_c16_c19_c26_v5.json
6ec04c641fa5c14cb29e7d29a6cfd22f51407326c01a12cecc56f1606090c0aa  experiments/transition/config/fair_transition_tasks_130.json
bb36ae816aebde854b5b3378d33e85962f38bca4168610ac6305011620e0a241  experiments/transition/config/final_93p8_speedfix_pressure39.json
aef8bfc1ed29f1c9f467df081a0aee0328c8fd89a169133e70bee4bbcca64383  experiments/transition/config/final_93p8_speedfix_fresh_only_success3.json
EOF
}

audit_candidate() {
  local reference=$1
  local candidate=$2
  local output=$3
  "$PYTHON" scripts/benchmarks/evaluate_transition_candidate.py \
    --reference "$reference" \
    --candidate "$candidate" \
    --output "$output"
}

gate_complete_without_regression() {
  local report=$1
  local expected=$2
  jq --exit-status --argjson expected "$expected" '
    .expected_tasks == $expected
    and .paired_tasks == $expected
    and .gates.all_candidate_records_present
    and .gates.prompt_route_matches_preserved_route
    and .gates.zero_resource_failures
    and .gates.zero_runtime_failures
    and .gates.zero_success_regressions
  ' "$report" >/dev/null
}

while tmux has-session -t "$PRESSURE_SESSION" 2>/dev/null; do
  sleep 30
done

test -f "$PRESSURE_DIR/raw_trials.jsonl"
audit_candidate \
  "$BROKEN_FRESH" \
  "$PRESSURE_DIR/raw_trials.jsonl" \
  "$PRESSURE_DIR/candidate_audit_vs_broken_fresh.json"
jq --exit-status '.promote_to_full_run == true' \
  "$PRESSURE_DIR/candidate_audit_vs_broken_fresh.json" >/dev/null

audit_candidate \
  "$HISTORICAL" \
  "$PRESSURE_DIR/raw_trials.jsonl" \
  "$PRESSURE_DIR/reproduction_audit_vs_historical.json"
gate_complete_without_regression \
  "$PRESSURE_DIR/reproduction_audit_vs_historical.json" 39

check_frozen_inputs
"$PYTHON" experiments/transition/run.py \
  --device cpu \
  --methods choreo \
  --protocol final_93p8_v1 \
  --task-manifest experiments/transition/config/final_93p8_speedfix_fresh_only_success3.json \
  --output-dir "$TRADEOFF_DIR" \
  --no-resume
audit_candidate \
  "$HISTORICAL" \
  "$TRADEOFF_DIR/raw_trials.jsonl" \
  "$TRADEOFF_DIR/reproduction_audit_vs_historical.json"
gate_complete_without_regression \
  "$TRADEOFF_DIR/reproduction_audit_vs_historical.json" 3

check_frozen_inputs
"$PYTHON" experiments/transition/run.py \
  --device cpu \
  --methods choreo \
  --protocol final_93p8_v1 \
  --task-manifest experiments/transition/config/fair_transition_tasks_130.json \
  --output-dir "$FULL_DIR" \
  --no-resume
audit_candidate \
  "$HISTORICAL" \
  "$FULL_DIR/raw_trials.jsonl" \
  "$FULL_DIR/reproduction_audit_vs_historical.json"
gate_complete_without_regression \
  "$FULL_DIR/reproduction_audit_vs_historical.json" 130
audit_candidate \
  "$BROKEN_FRESH" \
  "$FULL_DIR/raw_trials.jsonl" \
  "$FULL_DIR/candidate_audit_vs_broken_fresh.json"
