#!/usr/bin/env bash
# hosts: spark-9773 spark-d5fe
# commit: d1997b70ccbb59212365b5f075602cd86399cef5
# timeout-min: 20
# purpose: Rerun the two failed clean batches with the corrected reference, then measure matched stress with the pinned proxy core excluded from CPU load.
set -euo pipefail
commit=d1997b70ccbb59212365b5f075602cd86399cef5
repo="$HOME/damer-exp"
if [[ ! -d "$repo/.git" ]]; then git clone https://github.com/Zettai-US/Damer.git "$repo"; fi
cd "$repo"
git fetch origin main
git checkout --detach "$commit"
mkdir -p "results/$REQ_ID/$HOST"
output="$repo/results/$REQ_ID/$HOST"
name="damer-$REQ_ID"
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
digest=$(docker image inspect damer-exp:24.04 --format '{{.Id}}')
rc=0
docker run --rm --name "$name" --runtime nvidia --gpus all --network host --ipc host \
  --device /dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK --memory 100g --cpus 20 \
  -e HOST -e HOSTS -e RANK -e REQ_ID -e SOURCE_COMMIT="$commit" -e IMAGE_DIGEST="$digest" \
  -v /usr/local/cuda-13.0:/usr/local/cuda:ro -v "$repo:/repo" -v "$output:/out" \
  damer-exp:24.04 bash -c '
    rc=0
    OUTPUT_DIR=/out/clean bash workloads/spark_fabric/run_e1.sh --interference clean --batches 128,256 --case-timeout 120 --budget-seconds 360 || rc=1
    OUTPUT_DIR=/out/isolated bash workloads/spark_fabric/run_e1.sh --interference isolated --case-timeout 120 --budget-seconds 730 || rc=1
    exit "$rc"
  '

