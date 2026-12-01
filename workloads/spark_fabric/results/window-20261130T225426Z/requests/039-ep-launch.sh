#!/usr/bin/env bash
set -euo pipefail
h=$(hostname -s)
repo="$HOME/damer-exp"
out="$repo/results/038-nccl-ep/$h"
docker exec -d damer-nccl-ep bash -c '
set +e
while [[ ! -f /repo/results/040-e2-interference/$HOST/status ]]; do sleep 2;done
export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
date -u +%FT%TZ > /out/start.txt
timeout --signal=TERM --kill-after=10 240 mpirun --allow-run-as-root --host 100.75.68.65:1,100.65.79.47:1 --map-by ppr:1:node --bind-to none --mca oob_tcp_if_include tailscale0 --mca btl tcp,self --mca btl_tcp_if_include tailscale0 --mca plm_rsh_agent /repo/workloads/spark_fabric/mpi_remote.py -x LD_LIBRARY_PATH -x NCCL_GIN_TYPE -x NCCL_GIN_PLUGIN -x NCCL_DEBUG -x NCCL_SOCKET_IFNAME -x NCCL_IB_HCA -x NCCL_IB_GID_INDEX -x NCCL_DMABUF_ENABLE -x NCCL_NET_GDR_LEVEL -x NCCL_NVLS_ENABLE /repo/build/spark-fabric/nccl/test/nccl_ep/ep_test -a ll -t 50 -d 7168 > /out/test.log 2>&1
echo "$?" > /out/status
date -u +%FT%TZ > /out/end.txt
'
