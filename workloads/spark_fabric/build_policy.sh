#!/usr/bin/env bash
set -euo pipefail
policy=${1:-size-tiered}
case "$policy" in size-tiered|direct) ;; *) exit 2;; esac
output=build/spark-fabric/policies
mkdir -p "$output"
python3 tools/damer_compile.py workloads/spark_fabric/policies/descriptor.event.json \
  --descriptor-policy "workloads/spark_fabric/policies/$policy.json" --emit bpf-c > "$output/$policy.bpf.c"
clang -target bpf -O2 -g -Iinclude -DDAMER_HELPER_ID_EMIT_EDGE=1 -DDAMER_HELPER_ID_SUBMIT_DECISION=2 \
  -c "$output/$policy.bpf.c" -o "$output/$policy.bpf.o"
llvm-objcopy --dump-section "damer/switchlet/descriptor_route=$output/$policy.bin" "$output/$policy.bpf.o"
python3 tools/damer_compile.py workloads/spark_fabric/policies/descriptor.event.json \
  --descriptor-policy "workloads/spark_fabric/policies/$policy.json" --emit plan > "$output/$policy.plan.json"
sha256sum "$output/$policy.bpf.c" "$output/$policy.bpf.o" "$output/$policy.bin" "$output/$policy.plan.json" > "$output/$policy.sha256"
