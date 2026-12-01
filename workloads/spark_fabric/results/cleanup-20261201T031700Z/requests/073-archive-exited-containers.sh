set -euo pipefail
umask 077
h=$(hostname -s)
case "$h" in spark-9773|spark-d5fe)dc=(docker);;spark-d1d8|spark-44d7)dc=(sudo -n docker);;*)exit 2;;esac
out="$HOME/damer-exp/results/073-exited-container-archive/$h"
mkdir -p "$out/raw" "$out/logs"
"${dc[@]}" ps -a --format '{{.ID}} {{.Names}} {{.State}}' | sed -n '/ damer-/p' > "$out/inventory.txt"
: > "$out/containers.txt"
while read -r short name state;do
 [[ "$name" == damer-* && "$state" == exited ]] || continue
 meta=$("${dc[@]}" inspect --format '{{.Id}} {{.Name}} {{.State.Status}} {{.State.ExitCode}} {{.Image}}' "$short")
 read -r id actual status exitcode image <<< "$meta"
 [[ "$actual" == "/$name" && "$status" == exited ]] || exit 3
 "${dc[@]}" logs --timestamps "$id" > "$out/raw/$id.log" 2>&1
 printf '%s\n' "$meta" >> "$out/containers.txt"
done < "$out/inventory.txt"
"${dc[@]}" run --rm -i --cpus 1 --memory 1g -v "$out:/out" -v "$HOME/.cache/damer-serving-20261130:/secret:ro" --entrypoint /opt/sglang/bin/python3 damer-serving-finish:20261130 - <<'PY'
import pathlib,re,hashlib,json,datetime
r=pathlib.Path('/out');secret=pathlib.Path('/secret/api-key');key=secret.read_text().strip() if secret.exists() else ''
records=[]
for line in (r/'containers.txt').read_text().splitlines():
 ident,name,status,exitcode,image=line.split();source=r/'raw'/f'{ident}.log';target=r/'logs'/f'{ident}.log'
 rawhash=hashlib.sha256();safehash=hashlib.sha256();rawbytes=safebytes=0
 with source.open('rb') as inp,target.open('wb') as out:
  for raw in inp:
   rawhash.update(raw);rawbytes+=len(raw);s=raw.decode(errors='replace')
   if key:s=s.replace(key,'REDACTED')
   s=re.sub(r'''(?i)(api[_-]?key\s*(?:=|:)\s*)(\[[^\]]*\]|'[^']*'|"[^"]*"|[^,\s)]+)''',r'\1REDACTED',s)
   s=re.sub(r'''(?i)(--api-key(?:=|\s+))('[^']*'|"[^"]*"|\S+)''',r'\1REDACTED',s)
   s=re.sub(r'(?i)(authorization[\s"\x27:=]+(?:bearer\s+)?)[A-Za-z0-9_.~+/=-]{16,}',r'\1REDACTED',s)
   data=s.encode();out.write(data);safehash.update(data);safebytes+=len(data)
 records.append(dict(id=ident,name=name.lstrip('/'),state=status,exit_code=int(exitcode),image=image,raw_bytes=rawbytes,raw_sha256=rawhash.hexdigest(),log_path=f'logs/{ident}.log',log_bytes=safebytes,log_sha256=safehash.hexdigest()))
(r/'manifest.json').write_text(json.dumps(dict(captured_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),containers=records),indent=2)+'\n')
print('Archived exited logs',len(records),'sanitized bytes',sum(x['log_bytes'] for x in records))
PY
