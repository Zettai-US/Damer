#!/usr/bin/env bash
set -euo pipefail
python3 workloads/spark_fabric/manifest.py /out
cmake -S workloads/spark_fabric -B build/spark-fabric -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release
cmake --build build/spark-fabric --target damer_launch --parallel 8
set +e
cmake --build build/spark-fabric --target transport_probe moe_decode --parallel 8 > /out/future-build.log 2>&1
printf '%s\n' "$?" > /out/future-build-exit-code
set -e
python3 workloads/gpu_runtime/test_launch_paths.py build/spark-fabric/gpu_runtime/damer_launch > /out/contracts.log 2>&1
for mode in conditional tail; do
  for dag in static dynamic; do
    for check in memcheck synccheck; do
      compute-sanitizer --tool "$check" --error-exitcode 99 \
        build/spark-fabric/gpu_runtime/damer_launch --mode "$mode" --dag "$dag" --n 1025 --steps 17 --repeats 2 \
        > "/out/sanitizer-$mode-$dag-$check.log" 2>&1
    done
  done
done
python3 workloads/spark_fabric/run_e0.py --binary build/spark-fabric/gpu_runtime/damer_launch --output /out

python3 workloads/spark_fabric/plot_e0.py /out
