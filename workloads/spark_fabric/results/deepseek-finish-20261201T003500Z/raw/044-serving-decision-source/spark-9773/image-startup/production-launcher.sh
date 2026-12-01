#!/usr/bin/env bash
# DeepSeek-V4.1-Flash TP4 rank launcher for the four-Spark switchless ring.
# Ranks follow the physical cycle 9773 - d1d8 - 44d7 - d5fe - 9773 so every
# NCCL ring hop is a direct ConnectX link. The transport is selected by the
# owning manifest; the native-IB candidate is a bounded performance test.
# Native SGLang comparison: docs/configuration-decisions/2026-10-28-deepseek41-flash-1017.md.
set -euo pipefail
case "${HOST_NODE_NAME}" in
  spark-9773) NODE_RANK=0 ;;
  spark-d1d8) NODE_RANK=1 ;;
  spark-44d7) NODE_RANK=2 ;;
  spark-d5fe) NODE_RANK=3 ;;
  *) printf 'unsupported node: %s\n' "${HOST_NODE_NAME}" >&2; exit 2 ;;
esac
export NODE_RANK
export DIST_INIT_ADDR="${MASTER_ADDR}:29541"
set -a
. /opt/dsv41/production.env
set +a
export API_KEY="${VLLM_API_KEY}"
export SGLANG_NCCL_SO_PATH=/opt/nccl-mesh/lib/libnccl.so.2
export LD_LIBRARY_PATH="/opt/nccl-mesh/lib:${LD_LIBRARY_PATH:-}"
export EXTRA_SGLANG_ARGS="${EXTRA_SGLANG_ARGS} $*"
ulimit -l unlimited || true
exec python3 -u /opt/dsv41/boot.py run

