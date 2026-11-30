#!/usr/bin/env bash
set -euo pipefail
python3 workloads/spark_fabric/manifest.py /out
cmake -S workloads/spark_fabric -B build/spark-fabric -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release
cmake --build build/spark-fabric --target transport_probe moe_decode --parallel 8
export NCCL_DEBUG=INFO NCCL_ALGO=Ring NCCL_IB_GID_INDEX=3 NCCL_NET_GDR_LEVEL=0 NCCL_DMABUF_ENABLE=0
if [[ "$HOST" == spark-9773 ]]; then
  export NCCL_SOCKET_IFNAME=enp1s0f1np1 NCCL_IB_HCA=rocep1s0f1
else
  export NCCL_SOCKET_IFNAME=enp1s0f1np1 NCCL_IB_HCA=mlx5_1
fi
python3 workloads/spark_fabric/run_e1.py --output /out "$@"
