#!/usr/bin/env bash
# hosts: spark-9773 spark-d5fe
# commit: a5063be
# timeout-min: 30
# purpose: Build pinned bpftime in-container, measure descriptor interpreter costs, and validate whole-step policy ablations on EP=2 and a two-stage ring.
# window: two
set -euo pipefail
commit=a5063be
repo="$HOME/damer-exp"
test -d "$repo/.git"
cd "$repo"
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
  -e HOST="$HOST" -e HOSTS="$HOSTS" -e RANK="$RANK" -e REQ_ID="$REQ_ID" -e SOURCE_COMMIT="$commit" -e IMAGE_DIGEST="$digest" \
  -v /usr/local/cuda-13.0:/usr/local/cuda:ro -v "$repo:/repo" -v "$output:/out" \
  damer-exp:24.04 bash -c '
set -euo pipefail
apt-get update > /out/packages.log 2>&1
DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends clang llvm >> /out/packages.log 2>&1
python3 workloads/spark_fabric/prepare_bpftime.py > /out/runtime-sources.log 2>&1
cmake -S workloads/spark_fabric -B build/spark-fabric -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release -DDAMER_ENABLE_BPFTIME=ON > /out/configure.log 2>&1
cmake --build build/spark-fabric --target damer_policy policy_probe moe_decode pipeline_decode transport_probe --parallel 4 > /out/build.log 2>&1
bash workloads/spark_fabric/build_policy.sh direct > /out/policy-direct-build.log 2>&1
bash workloads/spark_fabric/build_policy.sh size-tiered > /out/policy-size-tiered-build.log 2>&1
mkdir -p /out/policy-manifests
cp build/spark-fabric/policies/*.plan.json build/spark-fabric/policies/*.sha256 /out/policy-manifests/
python3 workloads/spark_fabric/manifest.py /out
core=$(python3 -c "import os;print(min(os.sched_getaffinity(0)))")
for policy in direct size-tiered; do
  mkdir -p "/out/probe-$policy"
  DAMER_DESCRIPTOR_POLICY="build/spark-fabric/policies/$policy.bin" taskset -c "$core" build/spark-fabric/policy_probe > "/out/probe-$policy/raw.jsonl" 2> "/out/probe-$policy/stderr.log"
done
for policy in disabled direct size-tiered; do
  export DAMER_POLICY_LABEL="$policy"
  if [[ "$policy" == disabled ]]; then unset DAMER_DESCRIPTOR_POLICY; else export DAMER_DESCRIPTOR_POLICY="build/spark-fabric/policies/$policy.bin"; fi
  OUTPUT_DIR="/out/e1-$policy" bash workloads/spark_fabric/run_e1.sh --modes d --expert-backend cublas --batches 1,4,16,64 --case-timeout 90 --budget-seconds 360
  OUTPUT_DIR="/out/e2-two-$policy" bash workloads/spark_fabric/run_e2.sh --stages 2 --transport rc --modes d --expert-backend cublas --batches 1,4,16 --samples 2 --case-timeout 90 --budget-seconds 240
done
'
