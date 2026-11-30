#!/usr/bin/env bash
set -euo pipefail
output=${OUTPUT_DIR:-/out}
plan=()
if [[ ${1:-} == --plan-only ]]; then plan=(--plan-only); fi
mkdir -p "$output"
run_group() {
  local label=$1 policy=$2 placement=$3 modes=$4 batches=$5 budget=$6
  export DAMER_POLICY_LABEL="$policy"
  if [[ "$policy" == disabled ]]; then
    unset DAMER_DESCRIPTOR_POLICY
  else
    export DAMER_DESCRIPTOR_POLICY="build/spark-fabric/policies/$policy.bin"
  fi
  if [[ ${#plan[@]} == 0 ]]; then
    mkdir -p "$output/$label"
    python3 workloads/spark_fabric/manifest.py "$output/$label"
  fi
  local result=0
  python3 workloads/spark_fabric/run_e2.py --output "$output/$label" \
    --stages 4 --transport rc --expert-backend cublas --modes "$modes" \
    --batches "$batches" --samples 5 --case-timeout 90 \
    --budget-seconds "$budget" --interference "$placement" "${plan[@]}" || result=$?
  if [[ ${#plan[@]} == 0 ]]; then
    python3 - "$output" "$label" "$result" <<'PY'
import datetime,json,pathlib,sys
with (pathlib.Path(sys.argv[1])/'group-status.jsonl').open('a') as handle:
    handle.write(json.dumps(dict(label=sys.argv[2],returncode=int(sys.argv[3]),
                                utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
PY
  fi
  # Each runner retains and synchronizes failures; later independent groups still run.
}
run_group clean-disabled disabled clean b1,d 1,4,16,64 300
run_group isolated-disabled disabled isolated b1,d 1,4,16,64 360
run_group stress-disabled disabled stress b1,d 1,4,16 360
run_group clean-direct direct clean d 1,4,16,64 240
run_group clean-size-tiered size-tiered clean d 1,4,16,64 240
