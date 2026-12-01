#!/usr/bin/env bash
set -euo pipefail
case "${ARM:-}" in stock|gpu) ;;*)exit 2;;esac
case "${MODE:-}" in partial|stress) ;;*)exit 2;;esac
docker exec -d -e ARM="$ARM" -e MODE="$MODE" damer-serving-probe bash -c '
set +e
export LITELLM_API_KEY=$(cat /secret/api-key)
/opt/sglang/bin/python3 /repo/workloads/spark_fabric/bench_serving.py --url http://127.0.0.1:8001/v1/chat/completions --served-name damer-deepseek --prompt-file /out/prompt-target-1000.txt --input-tokens 1000 --concurrency 1,4,16,32 --requests 32 --output-tokens 256 --output "/out/client-$MODE" --warmup 1 --seed 0 --placement "$MODE" --backend "private-$ARM-sglang-tp4" > "/out/client-$MODE.log" 2>&1
printf "%s\n" "$?" > "/out/client-$MODE.status"
'
