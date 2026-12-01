#!/usr/bin/env bash
set -euo pipefail
h=$(hostname -s)
case "${ARM:-}" in stock|gpu) ;;*)exit 2;;esac
case "${MODE:-}" in partial|stress) ;;*)exit 2;;esac
out="$HOME/damer-exp/results/055-$ARM-$MODE/$h"
case "$h" in spark-9773|spark-d5fe)dc=(docker);;*)dc=(sudo -n docker);;esac
"${dc[@]}" exec damer-serving-stress python3 -c 'import os,pathlib,signal; pids=[int(p.name) for p in pathlib.Path("/proc").iterdir() if p.name.isdecimal() and (p/"comm").exists() and (p/"comm").read_text().strip()=="stress-ng"];os.kill(min(pids),signal.SIGTERM)'
"${dc[@]}" wait damer-serving-stress > "$out/docker-exit.status"
"${dc[@]}" inspect damer-serving-stress > "$out/container-end.json"
"${dc[@]}" rename damer-serving-stress "damer-serving-stress-$ARM-$MODE"
"${dc[@]}" ps --filter name=^/damer-serving-stress$ --format '{{.Names}}' > "$out/no-active-stress.txt"
date -u +%FT%TZ > "$out/stopped.txt"
cat "$out/status" "$out/docker-exit.status"
