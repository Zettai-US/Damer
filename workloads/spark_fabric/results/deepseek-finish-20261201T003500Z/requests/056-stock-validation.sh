#!/usr/bin/env bash
set -euo pipefail
repo="$HOME/damer-exp"
test "$(cat "$repo/results/054-serving-stock/spark-9773/client-clean.status")" = 0
cd "$repo"
git diff --quiet
git diff --cached --quiet
git fetch origin main
git checkout --detach fef0459
docker exec -d damer-serving-probe bash -c 'set +e;/opt/sglang/bin/python3 /repo/workloads/spark_fabric/validate_serving_finish.py --output /out/validation-2 > /out/validation-2.log 2>&1;echo "$?" > /out/validation-2.status'
