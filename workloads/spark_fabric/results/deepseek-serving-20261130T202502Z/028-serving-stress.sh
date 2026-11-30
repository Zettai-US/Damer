#!/usr/bin/env bash
set -euo pipefail
host=$(hostname -s)
placement=${3:?Use partial or stress}
case "$placement" in partial) cpus=10-19;; stress) cpus=0-19;; *) exit 2;; esac
out="$HOME/damer-exp/results/028-serving-stress/$host/$placement"
mkdir -p "$out"
case "$host" in
 spark-9773|spark-d5fe) dc=(docker);;
 spark-d1d8|spark-44d7) dc=(sudo -n docker);;
 *) exit 2;;
esac
name=damer-stress-tier1-$placement
case "${1:-}" in
 start)
  if [[ "$placement" == stress ]]; then
   saved="$HOME/damer-exp/results/031-serving-runtime/$host"
   mkdir -p "$saved"
   cid=$(sudo -n k3s crictl ps --name sglang -q | head -1)
   source=$(sudo -n k3s crictl inspect "$cid" | "${dc[@]}" run --rm -i --network none --cpus 1 --memory 64m --entrypoint python3 damer-exp:24.04 -B -c 'import json,sys;d=json.load(sys.stdin);print(next(m["source"] for m in d["info"]["runtimeSpec"]["mounts"] if m["destination"]=="/opt/nccl-mesh"))')
   case "$source" in /var/lib/kubelet/pods/*/volumes/kubernetes.io~empty-dir/nccl-mesh-runtime) ;; *) exit 2;; esac
   "${dc[@]}" run --rm --network none --cpus 1 --memory 256m --read-only -v "$source:/source:ro" -v "$saved:/save" --entrypoint sh damer-exp:24.04 -c 'set -eu; if [ ! -s /save/nccl-mesh-runtime.tar.sha256 ]; then tar cf /save/nccl-mesh-runtime.tar -C /source .; cd /save; sha256sum nccl-mesh-runtime.tar > nccl-mesh-runtime.tar.sha256; fi; cd /save; sha256sum -c nccl-mesh-runtime.tar.sha256; tar tf nccl-mesh-runtime.tar > files.txt; cd /source; find . -type f -exec sha256sum {} + > /save/library-files.sha256'
   cp "$saved/nccl-mesh-runtime.tar.sha256" "$saved/library-files.sha256" "$out/"
   printf '%s\n' "$source" > "$out/preserved-runtime-source.txt"
  fi
  deadline=${2:?Pass the coordinator window deadline}
  seconds=$(( $(date -u -d "$deadline" +%s) - $(date -u +%s) ))
  (( seconds > 0 ))
  printf "%s\n" "$deadline" > "$out/window-deadline.txt"
  date -u +%FT%TZ > "$out/start-utc.txt"
  if "${dc[@]}" ps -a --format '{{.Names}}' | grep -Fxq "$name"; then printf 'Existing stress container requires inspection\n' >&2; exit 2; fi
  "${dc[@]}" run -d --name "$name" --network none --read-only --workdir /tmp --tmpfs /tmp:size=32m --memory 512m --cpuset-cpus "$cpus" --pids-limit 128 --entrypoint stress-ng damer-exp:24.04 --cpu 20 --cpu-method matrixprod --timeout "${seconds}s" --metrics-brief > "$out/container-id.txt"
  "${dc[@]}" inspect "$name" --format '{{.Id}} {{.Image}} {{.HostConfig.CpusetCpus}} {{.HostConfig.Memory}} {{json .Config.Entrypoint}} {{json .Config.Cmd}}' > "$out/placement.txt"
  sleep 3
  "${dc[@]}" top "$name" -eo pid,comm,psr > "$out/workers.txt"
  "${dc[@]}" stats --no-stream --format '{{.CPUPerc}} {{.MemUsage}} {{.PIDs}}' "$name" > "$out/engagement.txt"
  cat "$out/placement.txt" "$out/engagement.txt"
 ;;
 stop)
  if "${dc[@]}" ps -a --format '{{.Names}}' | grep -Fxq "$name"; then
   "${dc[@]}" stop -t 15 "$name" > "$out/stop.txt"
   "${dc[@]}" logs "$name" > "$out/stress.log" 2>&1
   "${dc[@]}" inspect "$name" --format '{{.State.Status}} {{.State.ExitCode}} {{.State.FinishedAt}}' > "$out/exit.txt"
   "${dc[@]}" rm "$name" >> "$out/stop.txt"
  fi
  "${dc[@]}" ps -a --format '{{.Names}}' | grep '^damer-stress' > "$out/remaining.txt" || true
  test ! -s "$out/remaining.txt"
  date -u +%FT%TZ > "$out/stop-utc.txt"
  cat "$out/stop-utc.txt"
 ;;
 *) printf 'Use start or stop\n' >&2; exit 2;;
esac
