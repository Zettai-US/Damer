#!/usr/bin/env bash
set -euo pipefail
h=$(hostname -s)
repo="$HOME/damer-exp"
out="$repo/results/038-nccl-ep/$h"
mkdir -p "$out"
test "$(cat "$repo/results/033-window-build/$h/nccl.status")" = 0
docker commit damer-window-build damer-nccl-ep:20261130 > "$out/image-id.txt"
docker run -d --name damer-nccl-ep --runtime nvidia --gpus all --network host --ipc host --device /dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK -e HOST="$h" -e NCCL_GIN_TYPE=2 -e NCCL_GIN_PLUGIN=none -e NCCL_DEBUG=INFO -e NCCL_SOCKET_IFNAME=tailscale0 -e NCCL_IB_HCA=rocep1s0f0 -e NCCL_IB_GID_INDEX=3 -e NCCL_DMABUF_ENABLE=0 -e NCCL_NET_GDR_LEVEL=0 -e NCCL_NVLS_ENABLE=0 -e LD_LIBRARY_PATH=/repo/build/spark-fabric/nccl/lib:/usr/local/cuda/lib64 -v "$repo:/repo" -v "$out:/out" -v /usr/local/cuda-13.0:/usr/local/cuda:ro -w /repo --entrypoint bash damer-nccl-ep:20261130 -c 'sleep 5400' > "$out/container-id.txt"
cat "$out/container-id.txt"
