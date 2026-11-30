#!/usr/bin/env bash
# hosts: spark-9773 spark-d1d8 spark-44d7 spark-d5fe
# commit: 426962aac3bf3c806e5bd072a3e59964e7015e7d
# timeout-min: 20
# purpose: Complete large D batches then validate B1/B2 over subnet-aware Mesh NCCL on adjacent physical links; preserve failures and pinned dependency hashes.
set -euo pipefail
commit=426962aac3bf3c806e5bd072a3e59964e7015e7d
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
set -uo pipefail
python3 workloads/spark_fabric/build_mesh.py > /out/mesh-build.log 2>&1 || exit $?
cp build/spark-fabric/mesh-dependency.json /out/
export LD_LIBRARY_PATH="/repo/build/spark-fabric:${LD_LIBRARY_PATH:-}"
export NCCL_NET_PLUGIN=mesh SPARK_NCCL_NET=Mesh NCCL_MESH_DEBUG=1 NCCL_MESH_GID_INDEX=3
rc=0
OUTPUT_DIR=/out/d-large bash workloads/spark_fabric/run_e2.sh --stages 4 --modes d --batches 32,64,128 --samples 5 --case-timeout 150 --budget-seconds 360 || rc=1
OUTPUT_DIR=/out/mesh bash workloads/spark_fabric/run_e2.sh --stages 4 --modes b1,b2 --batches 1,2,4,8,16,32,64,128 --samples 5 --case-timeout 60 --budget-seconds 620 || rc=1
exit "$rc"
'
