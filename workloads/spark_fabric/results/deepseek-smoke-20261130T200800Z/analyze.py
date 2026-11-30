#!/usr/bin/env python3
"""Retain the production-alias failure without treating it as a latency sample."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
rows=[json.loads(line) for line in (root/'raw.jsonl').read_text().splitlines()]
assert len(rows)==1 and rows[0]['valid'] is False
assert rows[0]['http_status']==200
assert rows[0]['ttft_ns'] is None and rows[0]['tpot_ns'] is None
assert any(e['data'].get('error',{}).get('code')=='500' for e in rows[0]['events'])
files=['bench-manifest.json','raw.jsonl','summary.json','warmup.jsonl']
(root/'evidence-manifest.json').write_text(json.dumps(dict(
    source='Workspace client, changes committed with this result',
    files=[dict(path=f,sha256=hashlib.sha256((root/f).read_bytes()).hexdigest()) for f in files]),indent=2)+'\n')
print('1 failed request, 0 successful serving observations')
