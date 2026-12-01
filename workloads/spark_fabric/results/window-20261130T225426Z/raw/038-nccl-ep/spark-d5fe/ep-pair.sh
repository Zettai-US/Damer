#!/usr/bin/env bash
set -eu
case "$HOST" in spark-9773) export NCCL_IB_HCA=rocep1s0f1;;spark-d5fe)export NCCL_IB_HCA=mlx5_1;;*)exit 2;;esac
export NCCL_NET=IB NCCL_DMABUF_ENABLE=1 NCCL_NET_GDR_LEVEL=SYS
export NCCL_GIN_TYPE=2 NCCL_GIN_PLUGIN=none
exec /repo/build/spark-fabric/nccl/test/nccl_ep/ep_test -a ll -t 50 -d 7168
