#!/usr/bin/env bash
set -euo pipefail
h=$(hostname -s)
repo="$HOME/damer-exp"
out="$repo/results/038-nccl-ep/$h"
cat > "$out/ep-pair.sh" <<'INNER'
#!/usr/bin/env bash
set -eu
case "$HOST" in spark-9773) export NCCL_IB_HCA=rocep1s0f1;;spark-d5fe)export NCCL_IB_HCA=mlx5_1;;*)exit 2;;esac
export NCCL_NET=IB NCCL_DMABUF_ENABLE=1 NCCL_NET_GDR_LEVEL=SYS
export NCCL_GIN_TYPE=2 NCCL_GIN_PLUGIN=none
exec /repo/build/spark-fabric/nccl/test/nccl_ep/ep_test -a ll -t 50 -d 7168
INNER
if [[ "$h" == spark-9773 ]]; then
 docker exec -d damer-nccl-ep bash -c '
 set +e
 while [[ ! -f /repo/results/041-e2-interference/$HOST/status ]]; do sleep 2;done
 mkdir -p /out/pair-2
 export OMPI_ALLOW_RUN_AS_ROOT=1 OMPI_ALLOW_RUN_AS_ROOT_CONFIRM=1
 date -u +%FT%TZ > /out/pair-2/start.txt
 timeout --signal=TERM --kill-after=10 240 mpirun --allow-run-as-root --host 100.75.68.65:1,100.65.79.47:1 --map-by ppr:1:node --bind-to none --mca oob_tcp_if_include tailscale0 --mca btl tcp,self --mca btl_tcp_if_include tailscale0 --mca plm_rsh_agent /repo/workloads/spark_fabric/mpi_remote.py -x LD_LIBRARY_PATH -x NCCL_DEBUG -x NCCL_SOCKET_IFNAME -x NCCL_IB_GID_INDEX -x NCCL_NVLS_ENABLE bash /out/ep-pair.sh > /out/pair-2/test.log 2>&1
 echo "$?" > /out/pair-2/status
 date -u +%FT%TZ > /out/pair-2/end.txt
 '
fi
