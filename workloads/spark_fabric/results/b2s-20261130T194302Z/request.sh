#!/usr/bin/env bash
# hosts: spark-9773 spark-d5fe
# commit: 2253a0e
# timeout-min: 30
# purpose: Validate live-count static graphs and matched tensor-core device graphs, then measure bounded clean EP=2 cases.
# window: two
set -euo pipefail
commit=2253a0e
repo="$HOME/damer-exp"
test -d "$repo/.git"
cd "$repo"
git fetch origin main
git checkout --detach "$commit"
output="$repo/results/$REQ_ID/$HOST"
mkdir -p "$output"
name="damer-$REQ_ID"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
digest=$(docker image inspect damer-exp:24.04 --format '{{.Id}}')
docker run --rm --name "$name" --runtime nvidia --gpus all --network host --ipc host \
  --device /dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK --memory 100g --cpus 20 \
  -e HOST="$HOST" -e HOSTS="$HOSTS" -e RANK="$RANK" -e REQ_ID="$REQ_ID" -e SOURCE_COMMIT="$commit" -e IMAGE_DIGEST="$digest" \
  -v /usr/local/cuda-13.0:/usr/local/cuda:ro -v "$repo:/repo" -v "$output:/out" \
  damer-exp:24.04 bash -c '
set -euo pipefail
free -b > /out/memory-before.txt
OUTPUT_DIR=/out/e1-smoke bash workloads/spark_fabric/run_e1.sh --smoke-only --smoke-batches 1,4,17 --modes b2s,d --expert-backend wmma
OUTPUT_DIR=/out/e2-smoke bash workloads/spark_fabric/run_e2.sh --stages 2 --transport rc --modes b2s,d --expert-backend wmma --batches 1,4,17 --samples 2 --case-timeout 120 --budget-seconds 660
OUTPUT_DIR=/out/e1-clean bash workloads/spark_fabric/run_e1.sh --batches 1,2,4,8,16,32,64,128,256 --modes b2s,d --expert-backend wmma --case-timeout 90 --budget-seconds 720
'
