#!/usr/bin/env bash
set -euo pipefail
h=$(hostname -s)
repo="$HOME/damer-exp"
out="$repo/results/066-serving-stock-exact/$h"
secret="$HOME/.cache/damer-serving-20261130"
mkdir -p "$out/runtime" "$secret"
chmod 700 "$secret"
case "$h" in spark-9773) rank=0;dc=(docker);gpu=(--runtime nvidia --gpus all);;spark-d1d8) rank=1;dc=(sudo -n docker);gpu=(--device nvidia.com/gpu=all);;spark-44d7) rank=2;dc=(sudo -n docker);gpu=(--device nvidia.com/gpu=all);;spark-d5fe)rank=3;dc=(docker);gpu=(--runtime nvidia --gpus all);;*)exit 2;;esac
cd "$repo"
git diff --quiet
git diff --cached --quiet
git fetch origin main
git checkout --detach 5c274c4
test "$(cat "$repo/results/037-serving-preflight-build/$h/status")" = 0
"${dc[@]}" run --rm --cpus 2 --memory 4g -v "$repo/results/031-serving-runtime/$h:/archive:ro" -v "$out/runtime:/runtime" -v "$secret:/secret" --entrypoint bash ghcr.io/yunwei37/dgx-spark-4-ring-no-switch:sglang-cfe3cfb-production-20261030d@sha256:e3f8821c416ab965ea966109c5433a2279d3a2a2c15d5018e4c626327e16150c -c 'set -eu;tar xf /archive/nccl-mesh-runtime.tar -C /runtime;umask 077;/opt/sglang/bin/python3 -c "import secrets,pathlib;pathlib.Path(\"/secret/api-key\").write_text(secrets.token_urlsafe(32))"'
"${dc[@]}" run -d --name damer-serving-probe "${gpu[@]}" --network host --ipc host --device /dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK -e HOST="$h" -e RANK="$rank" -e GLOO_SOCKET_IFNAME=tailscale0 -e SGLANG_DSPARK_FOLDED_SAMPLING=2 -e NCCL_ALGO=Ring -e NCCL_RUNTIME_CONNECT=1 -e NCCL_IB_PRESERVE_PCI_DOMAIN=1 -e NCCL_SWITCHLESS_RING_ONLY=1 -e NCCL_SOCKET_IFNAME=tailscale0 -e NCCL_NVLS_ENABLE=0 -e NCCL_NET=IB -e NCCL_MAX_NCHANNELS=4 -e NCCL_IB_EXTENDED_IPV4_GIDS=1 -e NCCL_IB_SUBNET_AWARE_ROUTING=1 -e NCCL_IGNORE_CPU_AFFINITY=1 -e NCCL_CUMEM_ENABLE=1 -e LD_LIBRARY_PATH=/opt/nccl-mesh/lib:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/local/cuda/lib64 -v "$out/runtime:/opt/nccl-mesh:ro" -v "$out/runtime/lib:/opt/sglang/lib/python3.12/site-packages/nvidia/nccl/lib:ro" -v /var/tmp/models/DeepSeek-V4.1-Flash-1017-pqhaz-12d58ad:/models/DeepSeek-V4.1-Flash:ro -v /var/tmp/dsv41-vllm-cache:/cache:ro -v "$repo:/repo:ro" -v "$out:/out" -v "$secret:/secret:ro" --entrypoint bash ghcr.io/yunwei37/dgx-spark-4-ring-no-switch:sglang-cfe3cfb-production-20261030d@sha256:e3f8821c416ab965ea966109c5433a2279d3a2a2c15d5018e4c626327e16150c -c '
set +e
set -a
source /opt/dsv41/production.env
set +a
export DSV41_FAST_LOAD_INFLIGHT_GB=2
export DSV41_SOURCE=/models/DeepSeek-V4.1-Flash
export SGLANG_NCCL_SO_PATH=/opt/nccl-mesh/lib/libnccl.so.2
mkdir -p /out/cache/xdg/torch/kernels /out/cache/torch-extensions
cp -a /cache/sglang-native /cache/triton /cache/tilelang /out/cache/
export STATE_PATH=/out/cache/sglang-native
export B12X_COMPILE_CACHE_DIR=/out/cache/sglang-native/b12x-compile
export TRITON_CACHE_DIR=/out/cache/triton
export TILELANG_CACHE_DIR=/out/cache/tilelang
export XDG_CACHE_HOME=/out/cache/xdg
export TORCH_EXTENSIONS_DIR=/out/cache/torch-extensions
date -u +%FT%TZ > /out/start.txt
/opt/sglang/bin/python3 -m sglang.launch_server --model-path /models/DeepSeek-V4.1-Flash --served-model-name damer-deepseek --trust-remote-code --load-format safetensors --tp 4 --ep-size 1 --attention-backend dsv4 --moe-runner-backend flashinfer_mxfp4 --mem-fraction-static .82 --chunked-prefill-size 8192 --context-length 1048576 --max-running-requests 16 --cuda-graph-max-bs-decode 16 --random-seed 0 --enable-decoder-swa-bounded-replay --tool-call-parser deepseekv41 --reasoning-parser deepseek-v41 --host 127.0.0.1 --port 8001 --speculative-algorithm DSPARK --speculative-dspark-block-size 5 --nnodes 4 --node-rank "$RANK" --dist-init-addr 100.75.68.65:29542 --max-total-tokens 97280 --watchdog-timeout 1800 --min-free-slots-delay 1 --enable-deepseek-v4-fp4-indexer --enable-cache-report --sleep-on-idle --swa-prefix-tails 128 --prefill-decode-interval 2 --enable-metrics --fp8-gemm-backend flashinfer_cutlass --api-key="$(cat /secret/api-key)" > /out/server.log 2>&1
rc=$?
echo "$rc" > /out/status
date -u +%FT%TZ > /out/end.txt
' > "$out/container-id.txt"
cat "$out/container-id.txt"
