#!/usr/bin/env bash
# hosts: spark-9773 spark-d5fe
# commit: a5063be
# timeout-min: 30
# purpose: Compare live-count static WMMA against default cuBLAS D under clean, isolated-core and shared-core CPU conditions; final two-host measurement request.
# window: two
set -euo pipefail
commit=a5063be
repo="$HOME/damer-exp"
test -d "$repo/.git"
cd "$repo"
exec 9>"$repo/.damer-build-run.lock"
flock 9
git fetch origin main
git checkout --detach "$commit"
output="$repo/results/$REQ_ID/$HOST"
mkdir -p "$output"
name="damer-$REQ_ID"
paused=false
cleanup() {
  docker rm -f "$name" >/dev/null 2>&1 || true
  if "$paused"; then docker unpause damer-weights > "$output/download-resume.log" 2>&1 || true; fi
}
trap cleanup EXIT
if [[ $(docker inspect damer-weights --format '{{.State.Status}}' 2>/dev/null || true) == running ]]; then
  docker pause damer-weights > "$output/download-pause.log" 2>&1
  paused=true
fi
digest=$(docker image inspect damer-exp:24.04 --format '{{.Id}}')
docker run --rm --name "$name" --runtime nvidia --gpus all --network host --ipc host \
  --device /dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK --memory 100g --cpus 20 \
  -e HOST="$HOST" -e HOSTS="$HOSTS" -e RANK="$RANK" -e REQ_ID="$REQ_ID" -e SOURCE_COMMIT="$commit" -e IMAGE_DIGEST="$digest" -e DAMER_POLICY_LABEL=disabled \
  -v /usr/local/cuda-13.0:/usr/local/cuda:ro -v "$repo:/repo" -v "$output:/out" \
  damer-exp:24.04 bash -c '
set -euo pipefail
unset DAMER_DESCRIPTOR_POLICY
free -b > /out/memory-before.txt
for placement in clean isolated; do
  OUTPUT_DIR="/out/$placement" bash workloads/spark_fabric/run_e1.sh --modes b2s,d --expert-backend auto --smoke-batches 1,4,17 --batches 1,2,4,8,16,32,64,128,256 --interference "$placement" --case-timeout 90 --budget-seconds 600
done
OUTPUT_DIR=/out/stress bash workloads/spark_fabric/run_e1.sh --modes b2s,d --expert-backend auto --batches 1,4,16 --interference stress --case-timeout 90 --budget-seconds 300
'
