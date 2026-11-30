#!/usr/bin/env bash
set -euo pipefail
output=${OUTPUT_DIR:-/out}
mkdir -p "$output"
python3 workloads/spark_fabric/manifest.py "$output"
cmake -S workloads/spark_fabric -B build/spark-fabric -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release
cmake --build build/spark-fabric --target pipeline_decode --parallel 8
python3 workloads/spark_fabric/run_e2.py --output "$output" "$@"
