#!/usr/bin/env bash
set -euo pipefail
output=${OUTPUT_DIR:-/out}
mkdir -p "$output"
python3 workloads/spark_fabric/manifest.py "$output"
cmake -S workloads/spark_fabric -B build/spark-fabric -G Ninja -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc -DCMAKE_BUILD_TYPE=Release
cmake --build build/spark-fabric --target transport_probe moe_decode --parallel 8
export NCCL_DEBUG=INFO NCCL_ALGO=Ring NCCL_IB_GID_INDEX=3 NCCL_NET_GDR_LEVEL=0 NCCL_DMABUF_ENABLE=0
if [[ "$HOST" == spark-9773 ]]; then
  local_ip=10.100.0.2
  export NCCL_IB_HCA=rocep1s0f1
else
  local_ip=10.100.0.1
  export NCCL_IB_HCA=mlx5_1
fi
export LOCAL_IP="$local_ip"
NCCL_SOCKET_IFNAME=$(python3 -c 'import json,os,subprocess; rows=json.loads(subprocess.check_output(["ip","-j","addr"])); print(next(r["ifname"] for r in rows if any(a.get("local")==os.environ["LOCAL_IP"] for a in r["addr_info"])))')
export NCCL_SOCKET_IFNAME
python3 workloads/spark_fabric/run_e1.py --output "$output" "$@"
