#!/usr/bin/env python3
"""Summarize only the retained download-launch snapshot."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parent
summary=[]
for host in sorted(root.glob('spark-*')):
    events=[json.loads(line) for line in (host/'download.jsonl').read_text().splitlines()]
    verified={}
    for event in events:
        if event.get('status')=='verified':
            verified[event['repository'],event['file']]=event['bytes']
    summary.append(dict(host=host.name,events=len(events),verified_files=len(verified),
                        verified_bytes=sum(verified.values()),
                        complete_repositories=sorted({e['repository'] for e in events if e.get('status')=='complete'}),
                        error_events=[e for e in events if e.get('status')=='error'],
                        scope='Launch-time snapshot; later progress and completion are unavailable here'))
print(json.dumps(summary,indent=2))
