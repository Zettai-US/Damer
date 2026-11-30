#!/usr/bin/env bash
# hosts: spark-9773 spark-d1d8 spark-44d7 spark-d5fe
# commit: b81bdb2
# timeout-min: 8
# purpose: Resolve serving-engine identity from the current overlay or live deployment, read its scheduling/routing code and live affinity/configuration; no GPU access or deployment mutation.
# window: none
set -euo pipefail
commit=b81bdb2
repo="$HOME/damer-exp"
test -d "$repo/.git"
cd "$repo"
git fetch origin main
git cat-file -e "$commit^{commit}"
output="$repo/results/$REQ_ID/$HOST"
mkdir -p "$output"
case "$HOST" in
  spark-9773|spark-d5fe) docker_command=(docker);;
  spark-d1d8|spark-44d7) docker_command=(sudo -n docker);;
  *) exit 2;;
esac
"${docker_command[@]}" ps --format '{{.Names}}\t{{.Image}}' > "$output/containers.txt"
free -b > "$output/memory.txt"
source="$repo/results/023-nccl-build/$HOST"
if [[ -d "$source" ]]; then
  mkdir -p "$output/023-nccl-build"
  find "$source" -maxdepth 1 -type f -exec cp -t "$output/023-nccl-build" -- {} +
fi
container=$(awk 'tolower($0) ~ /deepseek|dsv|sglang/ && $1 !~ /^damer-/ {print $1;exit}' "$output/containers.txt")
name="damer-$REQ_ID"
trap '"${docker_command[@]}" rm -f "$name" >/dev/null 2>&1 || true' EXIT
if [[ -n "$container" ]]; then
  printf '%s\n' "$container" > "$output/serving-container.txt"
  "${docker_command[@]}" inspect "$container" --format '{{.Image}} {{.HostConfig.CpusetCpus}} {{.HostConfig.Memory}}' > "$output/serving-identity.txt"
  "${docker_command[@]}" top "$container" -eo pid,comm,psr > "$output/processes.txt"
  while read -r pid rest; do
    if [[ "$pid" =~ ^[0-9]+$ && -r "/proc/$pid/status" ]]; then
      printf 'PID %s\n' "$pid"
      sed -n '/^Name:/p;/^Pid:/p;/^Cpus_allowed_list:/p;/^Mems_allowed_list:/p' "/proc/$pid/status"
    fi
  done < "$output/processes.txt" > "$output/cpu-affinities.txt"
  invocation=("${docker_command[@]}" exec -i -e HOST="$HOST" -e REQ_ID="$REQ_ID" "$container" python3 -B -)
else
  "${docker_command[@]}" image ls --format '{{.Repository}}:{{.Tag}}' > "$output/images.txt"
  image=$(awk '$0 == "vllm-dsv41:overlay5" {print;exit}' "$output/images.txt")
  if [[ -z "$image" ]]; then printf 'No installed serving image matched.\n' > "$output/not-ready.txt"; exit 0; fi
  printf '%s\n' "$image" > "$output/inspected-image.txt"
  "${docker_command[@]}" image inspect "$image" --format '{{.Id}}' > "$output/serving-identity.txt"
  invocation=("${docker_command[@]}" run --rm -i --name "$name" --memory 512m --cpus 1 --read-only --tmpfs /tmp:size=64m --entrypoint python3 -e HOST="$HOST" -e REQ_ID="$REQ_ID" "$image" -B -)
fi
"${invocation[@]}" > "$output/sglang-inspection.json" <<'PY'
import importlib.util,importlib.metadata,json,pathlib,re,os,urllib.request
result={'host':os.environ['HOST'],'request':os.environ['REQ_ID'],'packages':{},'sources':[],'processes':[],'server_info':[]}
for name in ['sglang','vllm','torch','triton','flashinfer-python','transformers']:
 try:result['packages'][name]=importlib.metadata.version(name)
 except importlib.metadata.PackageNotFoundError:result['packages'][name]=None
engine='sglang' if importlib.util.find_spec('sglang') else 'vllm'
result['engine']=engine
spec=importlib.util.find_spec(engine)
if spec:
 root=pathlib.Path(spec.origin).parent
 result['root']=str(root)
 patterns=['srt/managers/scheduler.py','srt/managers/scheduler_output_processor_mixin.py','srt/managers/scheduler_pp_mixin.py','srt/managers/tp_worker.py','srt/model_executor/model_runner.py','srt/model_executor/cuda_graph_runner.py','srt/layers/moe/topk.py','srt/layers/moe/router.py','srt/layers/moe/ep_moe/layer.py','srt/distributed/parallel_state.py','srt/entrypoints/http_server.py','srt/server_args.py']
 if engine=='vllm':patterns=['v1/core/sched/scheduler.py','v1/worker/gpu_model_runner.py','v1/worker/gpu_input_batch.py','v1/executor/multiproc_executor.py','distributed/parallel_state.py','model_executor/models/deepseek_v4*.py','model_executor/layers/fused_moe/router/*.py','model_executor/layers/fused_moe/all2all_utils.py','distributed/device_communicators/all2all.py','config/parallel.py','engine/arg_utils.py']
 terms=re.compile(r'def .*decode|def .*batch|def .*forward|def .*schedule|def .*run|def .*sample|def .*process|cuda.graph|cuda_graph|tp_size|tp_rank|max_total_num_tokens|return.*route|router.*trace|expert.*trace|topk_ids|all.to.all|all_to_all|alltoall|disaggreg|cpu_affinity',re.I)
 import hashlib
 for pattern in patterns:
  for p in root.glob(pattern):
   lines=p.read_text().splitlines();selected=set()
   for i,line in enumerate(lines):
    if terms.search(line):selected.update(range(max(0,i-3),min(len(lines),i+18)))
   result['sources'].append({'path':str(p.relative_to(root)),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'line_count':len(lines),'lines':[{'line':i+1,'text':lines[i]} for i in sorted(selected)]})
ports={30000,8000,8080}
for d in pathlib.Path('/proc').iterdir():
 if not d.name.isdecimal():continue
 try:
  cmd=(d/'cmdline').read_bytes().decode(errors='replace').split('\0')
  if not any('sglang' in s or 'deepseek' in s.lower() for s in cmd):continue
  for i,arg in enumerate(cmd[:-1]):
   if arg=='--port':ports.add(int(cmd[i+1]))
  status=(d/'status').read_text()
  result['processes'].append({'pid':int(d.name),'name':next((l for l in status.splitlines() if l.startswith('Name:')),None),'cpus_allowed':next((l for l in status.splitlines() if l.startswith('Cpus_allowed_list:')),None)})
 except (OSError,ValueError):pass
for port in sorted(ports):
 for endpoint in ('/get_server_info','/server_info','/version'):
  try:
   with urllib.request.urlopen(f'http://127.0.0.1:{port}{endpoint}',timeout=3) as response:
    info=json.load(response)
   # Preserve serving configuration while omitting authentication material.
   def clean(v):
    if isinstance(v,dict):return {k:clean(x) for k,x in v.items() if not any(s in k.lower() for s in ['api_key','api-key','password','secret','access_token'])}
    if isinstance(v,list):return [clean(x) for x in v]
    return v
   result['server_info'].append({'port':port,'endpoint':endpoint,'data':clean(info)})
  except Exception as e:result['server_info'].append({'port':port,'endpoint':endpoint,'error':str(e)})
print(json.dumps(result,indent=2))
PY
