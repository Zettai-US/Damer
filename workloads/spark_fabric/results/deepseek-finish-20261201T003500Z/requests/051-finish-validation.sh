#!/usr/bin/env bash
set -euo pipefail
h=$(hostname -s)
repo="$HOME/damer-exp"
out="$repo/results/051-finish-validation/$h"
mkdir -p "$out"
cd "$repo"
git diff --quiet
git diff --cached --quiet
git fetch origin main
git checkout --detach b10ceed
docker run -d --name damer-finish-check --runtime nvidia --gpus all --cpus 2 --memory 4g -e DAMER_GPU_FINISH=1 -v "$repo:/repo:ro" -v "$out:/out" --entrypoint bash damer-serving-finish:20261130 -c 'set +e;/opt/sglang/bin/python3 /repo/workloads/spark_fabric/validate_finish_control.py > /out/validation.json 2> /out/stderr.log;echo "$?" > /out/status' > "$out/container-id.txt"
cat "$out/container-id.txt"
