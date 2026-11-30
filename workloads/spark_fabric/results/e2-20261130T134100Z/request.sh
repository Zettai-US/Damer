#!/usr/bin/env bash
# hosts: spark-9773 spark-d1d8 spark-44d7 spark-d5fe
# commit: bdc0242b27e9b99c479e951146865e47ac538965
# timeout-min: 10
# purpose: Validate host-driven same-RC B1 against D on the four-stage adjacent ring; bounded final request before release.
set -euo pipefail
commit=bdc0242b27e9b99c479e951146865e47ac538965
repo="$HOME/damer-exp"
if [[ ! -d "$repo/.git" ]]; then git clone https://github.com/Zettai-US/Damer.git "$repo"; fi
cd "$repo"
git fetch origin main
git checkout --detach "$commit"
mkdir -p "results/$REQ_ID/$HOST"
output="$repo/results/$REQ_ID/$HOST"
docker_command=(docker)
if ! docker info >/dev/null 2>&1; then docker_command=(sudo -n docker); fi
"${docker_command[@]}" info >"$output/docker-info.log" 2>&1
name="damer-$REQ_ID"
trap '"${docker_command[@]}" rm -f "$name" >/dev/null 2>&1 || true' EXIT
if ! "${docker_command[@]}" image inspect damer-exp:24.04 >/dev/null 2>&1; then
  "${docker_command[@]}" build -t damer-exp:24.04 -f workloads/spark_fabric/Dockerfile . >"$output/image-build.log" 2>&1
fi
digest=$("${docker_command[@]}" image inspect damer-exp:24.04 --format '{{.Id}}')
runtimes=$("${docker_command[@]}" info --format '{{range $key, $value := .Runtimes}}{{$key}} {{end}}')
if [[ "$runtimes" == *nvidia* ]]; then gpu_flags=(--runtime nvidia --gpus all); else gpu_flags=(--device nvidia.com/gpu=all); fi
"${docker_command[@]}" run --rm --name "$name" "${gpu_flags[@]}" --network host --ipc host \
  --device /dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK --memory 100g --cpus 20 \
  -e "HOST=$HOST" -e "HOSTS=$HOSTS" -e "RANK=$RANK" -e "REQ_ID=$REQ_ID" -e SOURCE_COMMIT="$commit" -e IMAGE_DIGEST="$digest" \
  -v /usr/local/cuda-13.0:/usr/local/cuda:ro -v "$repo:/repo" -v "$output:/out" \
  damer-exp:24.04 bash -c '
set -euo pipefail
OUTPUT_DIR=/out/same-rc bash workloads/spark_fabric/run_e2.sh --stages 4 --transport rc --modes b1,d --batches 1,2,4,8,16,32,64,128 --samples 5 --case-timeout 90 --budget-seconds 480
'
