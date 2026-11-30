#!/usr/bin/env python3
"""Summarize serving package identity and a retained download snapshot."""
import json
from pathlib import Path
root=Path(__file__).resolve().parent
rows=[]
for host in sorted(root.glob('spark-*')):
    info=json.loads((host/'serving-support.json').read_text())
    events=[json.loads(line) for line in (host/'download-status/download.jsonl').read_text().splitlines()]
    verified={}
    for event in events:
        if event.get('status')=='verified':
            verified[event['repository'],event['file']]=event['bytes']
    rows.append(dict(host=host.name,platform=info['platform'],packages=info['packages'],
        retained_weight_bytes=sum(p['bytes'] for p in info['weights']),verified_bytes=sum(verified.values()),
        complete_repositories=sorted({e['repository'] for e in events if e.get('status')=='complete'}),
        image=(host/'serving-image.txt').read_text().strip(),sources=info['sources']))
print(json.dumps(rows,indent=2))
