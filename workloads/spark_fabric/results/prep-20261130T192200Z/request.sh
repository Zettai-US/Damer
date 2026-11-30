#!/usr/bin/env bash
# hosts: spark-9773 spark-d1d8 spark-44d7 spark-d5fe
# commit: 523e53f
# timeout-min: 5
# purpose: Inventory serving containers and start pinned weight downloads without GPU access.
# window: none
set -euo pipefail
commit=523e53f
repo="$HOME/damer-exp"
test -d "$repo/.git"
cd "$repo"
git fetch origin main
git checkout --detach "$commit"
output="$repo/results/$REQ_ID/$HOST"
mkdir -p "$output" "$repo/models"
case "$HOST" in
  spark-9773|spark-d5fe) docker_command=(docker); small=(--include-small);;
  spark-d1d8|spark-44d7) docker_command=(sudo -n docker); small=();;
  *) exit 2;;
esac
"${docker_command[@]}" ps --format '{{.Names}} {{.Image}} {{.Status}}' > "$output/containers.txt"
"${docker_command[@]}" image ls --format '{{.Repository}}:{{.Tag}} {{.ID}} {{.Size}}' > "$output/images.txt"
free -b > "$output/memory.txt"
df -B1 "$repo/models" > "$output/disk.txt"
"${docker_command[@]}" image inspect damer-exp:24.04 --format '{{.Id}}' > "$output/image.txt"
name=damer-weights
if "${docker_command[@]}" container inspect "$name" >/dev/null 2>&1; then
  "${docker_command[@]}" inspect "$name" --format '{{.State.Status}}' > "$output/existing-download.txt"
  exit 0
fi
"${docker_command[@]}" run -d --rm --name "$name" --memory 4g --cpus 2 \
  -e HOST="$HOST" -e HOSTS="$HOSTS" -e RANK="$RANK" -e REQ_ID="$REQ_ID" -e SOURCE_COMMIT="$commit" \
  -v /usr/local/cuda-13.0:/usr/local/cuda:ro -v "$repo:/repo" -v "$repo/models:/models" -v "$output:/out" \
  damer-exp:24.04 bash -c '
python3 workloads/spark_fabric/download_weights.py --root /models --output /out "$@" > /out/worker.log 2>&1
rc=$?
printf "%s\n" "$rc" > /out/worker.status
exit "$rc"
' _ "${small[@]}" > "$output/container-id.txt"
