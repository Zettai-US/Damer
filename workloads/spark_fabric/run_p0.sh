#!/usr/bin/env bash
set -euo pipefail
python3 workloads/spark_fabric/manifest.py /out
cmake -S workloads/spark_fabric -B build/spark-fabric -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release
cmake --build build/spark-fabric --target p0_probe --parallel 8
ibv_devinfo > /out/ibv-devinfo.txt
rdma link > /out/rdma-link.txt
ip addr > /out/ip-addr.txt
if [[ "$HOST" == spark-9773 ]]; then
  local_ip=10.100.0.2; peer_ip=10.100.0.1; device=rocep1s0f1
else
  local_ip=10.100.0.1; peer_ip=10.100.0.2; device=mlx5_1
fi
set +e
timeout 120s build/spark-fabric/p0_probe "$RANK" "$local_ip" "$peer_ip" "$device" > /out/raw.jsonl 2> /out/probe.log
rc=$?
set -e
printf '%s\n' "$rc" > /out/probe-exit-code
exit "$rc"
