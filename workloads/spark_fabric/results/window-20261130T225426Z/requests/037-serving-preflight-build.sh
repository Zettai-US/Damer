#!/usr/bin/env bash
set -euo pipefail
h=$(hostname -s)
repo="$HOME/damer-exp"
out="$repo/results/037-serving-preflight-build/$h"
mkdir -p "$out"
case "$h" in spark-9773|spark-d5fe) dc=(docker);;*)dc=(sudo -n docker);;esac
cd "$repo"
git diff --quiet
git diff --cached --quiet
git fetch origin main
git checkout --detach 889f412
nohup bash -s "$repo" "$out" "${dc[@]}" > "$out/driver.log" 2>&1 <<'INNER' &
repo=$1;out=$2;shift 2
while [[ ! -f "$repo/results/032-serving-image-stage/$(hostname -s)/image.status" ]]; do sleep 2;done
"$@" build --network host -t damer-serving-preflight:20261130 -f "$repo/workloads/spark_fabric/Dockerfile.serving-preflight" "$repo" > "$out/build.log" 2>&1
rc=$?
echo "$rc" > "$out/status"
INNER
printf '%s\n' "$!" > "$out/pid"
cat "$out/pid"
