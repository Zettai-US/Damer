#!/usr/bin/env bash
set -euo pipefail
h=$(hostname -s)
case "${ARM:-}" in stock|gpu) ;;*)exit 2;;esac
case "${MODE:-}" in partial) cpus=10-19;;stress)cpus=0-19;;*)exit 2;;esac
repo="$HOME/damer-exp"
out="$repo/results/055-$ARM-$MODE/$h"
mkdir -p "$out"
case "$h" in spark-9773|spark-d5fe)dc=(docker);;*)dc=(sudo -n docker);;esac
"${dc[@]}" run -d --name damer-serving-stress --cpuset-cpus "$cpus" --memory 512m -e HOST="$h" -e ARM="$ARM" -e MODE="$MODE" -v "$out:/out" --entrypoint bash damer-exp:24.04 -c '
set +e
date -u +%FT%TZ > /out/start.txt
grep Cpus_allowed_list /proc/self/status > /out/affinity.txt
stress-ng --cpu 20 --cpu-method matrixprod --timeout 1200s --metrics-brief > /out/stress.log 2>&1
printf "%s\n" "$?" > /out/status
date -u +%FT%TZ > /out/end.txt
' > "$out/container-id.txt"
"${dc[@]}" inspect damer-serving-stress > "$out/container-start.json"
cat "$out/container-id.txt"
