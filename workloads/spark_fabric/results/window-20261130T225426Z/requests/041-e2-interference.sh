#!/usr/bin/env bash
set -euo pipefail
host=$(hostname -s)
repo="$HOME/damer-exp"
out="$repo/results/041-e2-interference/$host"
mkdir -p "$out"
case "$host" in spark-9773|spark-d5fe) dc=(docker);gpu=(--runtime nvidia --gpus all);;*)dc=(sudo -n docker);gpu=(--device nvidia.com/gpu=all);;esac
digest=$("${dc[@]}" image inspect damer-exp:24.04 --format '{{.Id}}')
test "$(cat "$repo/results/035-policy-ready/$host/status")" = 0
"${dc[@]}" ps --format '{{.Names}} {{.Status}}' > "$out/other-containers.txt"
"${dc[@]}" run -d --name damer-e2-measured "${gpu[@]}" --network host --ipc host --device /dev/infiniband --ulimit memlock=-1 --cap-add IPC_LOCK --memory 100g --cpus 20 -e HOST="$host" -e 'HOSTS=spark-9773 spark-d1d8 spark-44d7 spark-d5fe' -e REQ_ID=041-e2-interference -e SOURCE_COMMIT=889f412 -e IMAGE_DIGEST="$digest" -v "$repo:/repo" -v "$out:/out" -v /usr/local/cuda-13.0:/usr/local/cuda:ro -w /repo --entrypoint bash damer-exp:24.04 -c '
set +e
exec 9>/repo/.damer-build-run.lock
flock 9
date -u +%FT%TZ > /out/start.txt
OUTPUT_DIR=/out bash workloads/spark_fabric/run_e2_phase2.sh > /out/driver.log 2>&1
rc=$?
printf "%s\n" "$rc" > /out/status
date -u +%FT%TZ > /out/end.txt
' > "$out/container-id.txt"
cat "$out/container-id.txt"
