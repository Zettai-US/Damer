#!/usr/bin/env bash
set -euo pipefail
host=$(hostname -s)
out="$HOME/damer-exp/results/032-serving-image-stage/$host"
mkdir -p "$out"
case "$host" in spark-9773|spark-d5fe) dc=(docker);; spark-d1d8|spark-44d7) dc=(sudo -n docker);; *) exit 2;; esac
image=ghcr.io/yunwei37/dgx-spark-4-ring-no-switch:sglang-cfe3cfb-production-20261030d@sha256:e3f8821c416ab965ea966109c5433a2279d3a2a2c15d5018e4c626327e16150c
if "${dc[@]}" image inspect "$image" > /dev/null 2>&1; then echo cached > "$out/image.status"; exit 0; fi
nohup bash -c '"$@"; rc=$?; printf "%s\n" "$rc" > "$0/image.status"' "$out" "${dc[@]}" pull "$image" > "$out/pull.log" 2>&1 < /dev/null &
printf '%s\n' "$!" > "$out/pull.pid"
cat "$out/pull.pid"
