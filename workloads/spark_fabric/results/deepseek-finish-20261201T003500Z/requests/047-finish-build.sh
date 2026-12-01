#!/usr/bin/env bash
set -euo pipefail
h=$(hostname -s)
repo="$HOME/damer-exp"
out="$repo/results/047-finish-build/$h"
mkdir -p "$out"
case "$h" in spark-9773|spark-d5fe)dc=(docker);;*)dc=(sudo -n docker);;esac
cd "$repo"
git diff --quiet
git diff --cached --quiet
git fetch origin main
git checkout --detach a095120
"${dc[@]}" build --network host -t damer-serving-finish:20261130 -f workloads/spark_fabric/Dockerfile.serving-finish . > "$out/build.log" 2>&1
rc=$?
echo "$rc" > "$out/status"
cat "$out/status"
