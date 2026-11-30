#!/usr/bin/env bash
set -euo pipefail
output=${OUTPUT_DIR:-/out}
mkdir -p "$output"
python3 workloads/spark_fabric/prepare_bpftime.py > "$output/runtime-sources.log" 2>&1
cmake -S workloads/spark_fabric -B build/spark-fabric -G Ninja \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release \
  -DDAMER_ENABLE_BPFTIME=ON > "$output/configure.log" 2>&1
cmake --build build/spark-fabric --target damer_policy policy_probe pipeline_decode --parallel 4 > "$output/build.log" 2>&1
for policy in direct size-tiered; do
  bash workloads/spark_fabric/build_policy.sh "$policy" > "$output/policy-$policy-build.log" 2>&1
  mkdir -p "$output/probe-$policy"
  core=$(python3 -c 'import os;print(min(os.sched_getaffinity(0)))')
  DAMER_DESCRIPTOR_POLICY="build/spark-fabric/policies/$policy.bin" \
    taskset -c "$core" build/spark-fabric/policy_probe \
    > "$output/probe-$policy/raw.jsonl" 2> "$output/probe-$policy/stderr.log"
done
mkdir -p "$output/policy-manifests"
cp build/spark-fabric/policies/*.plan.json build/spark-fabric/policies/*.sha256 "$output/policy-manifests/"
sha256sum build/spark-fabric/pipeline_decode build/spark-fabric/libdamer_policy.so \
  build/spark-fabric/policy_probe build/spark-fabric/policies/*.bin > "$output/artifacts.sha256"
python3 workloads/spark_fabric/manifest.py "$output"
