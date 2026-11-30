#!/usr/bin/env bash
set -euo pipefail
host=$(hostname -s)
out="$HOME/damer-exp/results/029-serving-after/$host"
mkdir -p "$out"
cid=$(sudo -n k3s crictl ps --name sglang -q | head -1)
sudo -n k3s crictl ps --name sglang > "$out/containers.txt"
sudo -n k3s crictl exec -i "$cid" /opt/sglang/bin/python3 -B - > "$out/production-after.json" <<'PY'
import datetime,hashlib,importlib.util,json,pathlib,re,urllib.request
proc=pathlib.Path('/proc');pid=next(d.name for d in proc.iterdir() if d.name.isdecimal() and b'python3\x00-m\x00sglang.launch_server' in (d/'cmdline').read_bytes())
argv=(proc/pid/'cmdline').read_bytes().decode().strip('\0').split('\0');key=argv[argv.index('--api-key')+1]
safe=argv.copy();safe[safe.index('--api-key')+1]='REDACTED'
root=pathlib.Path(importlib.util.find_spec('sglang').origin).parent
result=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),argv=safe,sources=[],affinities=[],server_info=[],cgroup={})
for name in ('cpu.max','cpuset.cpus.effective','memory.max'):
 p=pathlib.Path('/sys/fs/cgroup')/name
 if p.exists():result['cgroup'][name]=p.read_text().strip()
for pattern in ['srt/managers/scheduler*.py','srt/managers/schedule_batch.py','srt/managers/tp_worker.py','srt/model_executor/model_runner.py','srt/server_args.py','srt/models/deepseek_v4*.py']:
 for p in root.glob(pattern):result['sources'].append(dict(path=str(p.relative_to(root)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
for d in proc.iterdir():
 if not d.name.isdecimal():continue
 try:
  command=(d/'cmdline').read_bytes()
  if not(command.startswith(b'sglang::') or b'python3\x00-m\x00sglang.launch_server' in command):continue
  for thread in (d/'task').iterdir():
   status=(thread/'status').read_text().splitlines()
   result['affinities'].append(dict(pid=int(d.name),tid=int(thread.name),cpus=next(x.split(':',1)[1].strip() for x in status if x.startswith('Cpus_allowed_list:'))))
 except OSError:pass

def clean(value):
 if isinstance(value,dict):return {k:clean(v) for k,v in value.items() if not any(s in k.lower() for s in ('api_key','api-key','password','secret','access_token'))}
 if isinstance(value,list):return [clean(v) for v in value]
 return value
for endpoint in ('/get_server_info','/get_model_info','/metrics'):
 try:
  request=urllib.request.Request('http://127.0.0.1:8000'+endpoint,headers={'Authorization':'Bearer '+key})
  with urllib.request.urlopen(request,timeout=10) as response:text=response.read().decode()
  if endpoint=='/metrics':
   data={}
   for line in text.splitlines():
    match=re.match(r'(sglang:[a-zA-Z0-9_]+)(?:\{[^}]*\})?\s+(\S+)',line)
    if not match:continue
    name,value=match.groups()
    if name.endswith('_total') or any(k in name for k in ('num_running','num_queue','token_usage','gen_throughput')):
     try:data[name]=data.get(name,0)+float(value)
     except ValueError:pass
  else:data=json.loads(text)
  result['server_info'].append(dict(endpoint=endpoint,data=clean(data)))
 except Exception as error:result['server_info'].append(dict(endpoint=endpoint,error=str(error)))
print(json.dumps(result,indent=2))
PY
printf '%s after snapshot retained\n' "$host"
