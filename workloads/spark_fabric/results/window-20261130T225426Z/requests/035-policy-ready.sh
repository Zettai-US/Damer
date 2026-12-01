#!/usr/bin/env bash
set -euo pipefail
host=$(hostname -s)
repo="$HOME/damer-exp"
out="$repo/results/035-policy-ready/$host"
mkdir -p "$out"
case "$host" in spark-9773|spark-d5fe) dc=(docker);;*) dc=(sudo -n docker);;esac
"${dc[@]}" run -d --name damer-policy-ready --memory 8g --cpus 4 -v "$repo:/repo" -v "$out:/out" -w /repo --entrypoint bash damer-exp:24.04 -c '
set -eu
apt-get update > /out/packages.log 2>&1
apt-get install -y --no-install-recommends clang llvm >> /out/packages.log 2>&1
exec 9>/repo/.damer-build-run.lock
flock 9
export OUTPUT_DIR=/out
for policy in direct size-tiered; do
 bash workloads/spark_fabric/build_policy.sh "$policy" > "/out/policy-$policy-build.log" 2>&1
 mkdir -p "/out/probe-$policy"
 DAMER_DESCRIPTOR_POLICY="build/spark-fabric/policies/$policy.bin" taskset -c 0 build/spark-fabric/policy_probe > "/out/probe-$policy/raw.jsonl" 2> "/out/probe-$policy/stderr.log"
done
sha256sum build/spark-fabric/pipeline_decode build/spark-fabric/libdamer_policy.so build/spark-fabric/policies/*.bin > /out/artifacts.sha256
echo 0 > /out/status
' > "$out/container-id.txt"
cat "$out/container-id.txt"
