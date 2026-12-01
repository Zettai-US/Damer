#!/usr/bin/env bash
set -euo pipefail
h=$(hostname -s)
case "${ARM:-}" in stock|stock-exact|gpu) ;;*)exit 2;;esac
repo="$HOME/damer-exp"
out="$repo/results/062-$ARM-redaction/$h"
mkdir -p "$out"
case "$h" in spark-9773|spark-d5fe)dc=(docker);;*)dc=(sudo -n docker);;esac
"${dc[@]}" run --rm -i --cpus 1 --memory 1g -e HOST="$h" -e ARM="$ARM" -v "$repo/results:/results" -v "$out:/out" -v "$HOME/.cache/damer-serving-20261130:/secret:ro" --entrypoint /opt/sglang/bin/python3 damer-serving-finish:20261130 - <<'PY'
import hashlib,json,os,pathlib,re
key=pathlib.Path('/secret/api-key').read_text().strip()
roots={'stock':['043-serving-probe','045-serving-probe','050-serving-stock','054-serving-stock'],'gpu':['059-serving-gpu-finish'],'stock-exact':['066-serving-stock-exact']}[os.environ['ARM']]
records=[]
for run in roots:
 root=pathlib.Path('/results')/run/os.environ['HOST']
 for p in sorted(root.glob('*server.log')):
  raw=p.read_bytes();s=raw.decode(errors='replace').replace(key,'REDACTED')
  s=re.sub(r'''(?i)(api[_-]?key\s*(?:=|:)\s*)(\[[^\]]*\]|'[^']*'|"[^"]*"|[^,\s)]+)''',r'\1REDACTED',s)
  s=re.sub(r'''(--api-key(?:=|\s+))('[^']*'|"[^"]*"|\S+)''',r'\1REDACTED',s)
  target=p.with_name(p.stem+'.sanitized.log');target.write_text(s)
  p.chmod(0o600)
  records.append(dict(raw_path=str(p.relative_to('/results')),raw_sha256=hashlib.sha256(raw).hexdigest(),sanitized_path=str(target.relative_to('/results')),sanitized_sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
pathlib.Path('/out/files.json').write_text(json.dumps(records,indent=2)+'\n')
print('sanitized logs',len(records))
PY
