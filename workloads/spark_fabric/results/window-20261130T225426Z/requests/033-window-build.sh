#!/usr/bin/env bash
set -euo pipefail
host=$(hostname -s)
repo="$HOME/damer-exp"
out="$repo/results/033-window-build/$host"
mkdir -p "$out"
case "$host" in spark-9773|spark-d5fe) dc=(docker);gpu=(--runtime nvidia --gpus all);;spark-d1d8|spark-44d7) dc=(sudo -n docker);gpu=(--device nvidia.com/gpu=all);;*)exit 2;;esac
cd "$repo"
git diff --quiet
git diff --cached --quiet
git fetch origin main
git checkout --detach 1adbc12
"${dc[@]}" ps --format '{{.Names}} {{.Image}}' > "$out/other-containers.txt"
"${dc[@]}" run -d --name damer-window-build "${gpu[@]}" --network host --ipc host --device /dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK --memory 12g --cpus 6 -e HOST="$host" -e SOURCE_COMMIT=1adbc12 -v "$repo:/repo" -v "$out:/out" -v /usr/local/cuda-13.0:/usr/local/cuda:ro -w /repo --entrypoint bash damer-exp:24.04 -c '
set +e
exec 9>/repo/.damer-build-run.lock
flock 9
date -u +%FT%TZ > /out/start.txt
OUTPUT_DIR=/out/e2 bash workloads/spark_fabric/prepare_e2_phase2.sh > /out/prepare.log 2>&1
prep=$?
printf "%s\n" "$prep" > /out/e2.status
if [[ "$HOST" == spark-9773 || "$HOST" == spark-d5fe ]]; then
 apt-get update > /out/packages.log 2>&1 && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends openmpi-bin libopenmpi-dev >> /out/packages.log 2>&1
 packages=$?
 if [[ "$packages" == 0 ]]; then OUTPUT_DIR=/out/nccl bash workloads/spark_fabric/build_nccl_ep.sh > /out/nccl-driver.log 2>&1; code=$?; else code=$packages; fi
 printf "%s\n" "$code" > /out/nccl.status
fi
date -u +%FT%TZ > /out/end.txt
printf "%s\n" "$prep" > /out/worker.status
' > "$out/container-id.txt"
cat "$out/container-id.txt"
