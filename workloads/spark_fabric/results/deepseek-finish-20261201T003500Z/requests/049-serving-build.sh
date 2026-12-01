#!/usr/bin/env bash
set -euo pipefail
h=$(hostname -s)
repo="$HOME/damer-exp"
out="$repo/results/049-serving-build/$h"
mkdir -p "$out"
case "$h" in spark-9773|spark-d5fe)dc=(docker);;*)dc=(sudo -n docker);;esac
cd "$repo"
git diff --quiet
git diff --cached --quiet
git fetch origin main
git checkout --detach b10ceed
"${dc[@]}" build --network host -t damer-serving-finish:20261130 -f workloads/spark_fabric/Dockerfile.serving-finish . > "$out/finish-build.log" 2>&1
"${dc[@]}" build --network host -t damer-serving-preflight:20261130 -f workloads/spark_fabric/Dockerfile.serving-preflight . > "$out/probe-build.log" 2>&1
echo 0 > "$out/status"
cat "$out/status"
