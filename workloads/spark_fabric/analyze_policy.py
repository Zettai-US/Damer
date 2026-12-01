"""Summarize bracketed compiled-policy probes from their retained records."""
import argparse
import collections
import json
from pathlib import Path
import statistics

p=argparse.ArgumentParser()
p.add_argument('directory',type=Path)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args()
groups=collections.defaultdict(list)
for path in sorted(a.directory.glob('*/probe-*/raw.jsonl')):
    host=path.parent.parent.name
    policy=path.parent.name.removeprefix('probe-')
    for line in path.read_text().splitlines():
        row=json.loads(line)
        if row['experiment']!='descriptor-policy' or row['calls']<=0:
            raise ValueError(f'Unexpected policy probe: {path}')
        if row['direct']+row['chunked']!=row['calls']:
            raise ValueError(f'Lost descriptor decisions: {path}')
        groups[host,policy,row['bytes']].append(row)
summary=[]
for (host,policy,size),rows in sorted(groups.items()):
    if len({r['trial'] for r in rows})!=len(rows):
        raise ValueError('Duplicate policy trial')
    values=[r['runtime_ns']/r['calls'] for r in rows]
    loop=[r['loop_ns']/r['calls'] for r in rows]
    summary.append(dict(host=host,policy=policy,bytes=size,trials=len(rows),
        calls=sum(r['calls'] for r in rows),runtime_ns_per_call_median=statistics.median(values),
        runtime_ns_per_call_min=min(values),runtime_ns_per_call_max=max(values),
        loop_ns_per_call_median=statistics.median(loop),
        direct=sum(r['direct'] for r in rows),chunked=sum(r['chunked'] for r in rows),
        priorities=sorted({r['priority'] for r in rows}),paths=sorted({r['path'] for r in rows}),
        chunk_bytes=sorted({r['chunk_bytes'] for r in rows})))
report=dict(groups=summary,observations=sum(len(x) for x in groups.values()),
    definition='runtime_ns is the recorded bracket around descriptor-policy calls; loop_ns also includes probe-loop bookkeeping',
    priority_scope='Recorded decision values; one outstanding descriptor per forwarding core')
a.output.parent.mkdir(parents=True,exist_ok=True)
a.output.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
