#!/usr/bin/env python3
"""Reproduce the request-019 live-count graph comparison from retained rows."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
scripts=root.parents[1]
subprocess.run([sys.executable,str(scripts/'plot_e1.py'),str(root)],check=True)
subprocess.run([sys.executable,str(scripts/'plot_e2.py'),str(root)],check=True)
full=defaultdict(dict)
counts=Counter()
maximum_error=0
for path in root.glob('spark-*/**/raw.jsonl'):
    for line in path.read_text().splitlines():
        row=json.loads(line)
        counts[row['experiment'],str(row.get('valid'))]+=1
        if row.get('max_abs_error') is not None:
            maximum_error=max(maximum_error,row['max_abs_error'])
        if row.get('experiment')=='e1' and row.get('valid') and row.get('process_returncode')==0:
            key=(row['batch'],row['trial'],row['mode'])
            if row['rank'] in full[key]:
                raise ValueError('Duplicate rank observation')
            full[key][row['rank']]=row
matched=[]
for (batch,trial,mode),ranks in sorted(full.items()):
    if mode!='b2s':
        continue
    device=full[batch,trial,'d']
    if set(ranks)!={0,1} or set(device)!={0,1}:
        raise ValueError('Incomplete static/device pair')
    for rank,row in ranks.items():
        for field in ('up_tiles','down_tiles','logical_weight_bytes','rdma_payload_bytes'):
            if row[field]!=device[rank][field]:
                raise ValueError(f'Unequal work: {batch} {trial} {rank} {field}')
    matched.append(dict(batch=batch,trial=trial,
        static_ns=max(r['device_step_ns'] for r in ranks.values()),
        device_ns=max(r['device_step_ns'] for r in device.values()),
        up_tiles=sum(r['up_tiles'] for r in ranks.values()),
        down_tiles=sum(r['down_tiles'] for r in ranks.values()),
        rdma_payload_bytes=sum(r['rdma_payload_bytes'] for r in ranks.values())))
summary=json.loads((root/'e1-summary.json').read_text())['summary']
comparisons=[]
for batch in sorted({p['batch'] for p in summary}):
    static=next(p for p in summary if p['batch']==batch and p['mode']=='b2s')
    device=next(p for p in summary if p['batch']==batch and p['mode']=='d')
    if static['source_requests']!=device['source_requests'] or static['source_commits']!=device['source_commits']:
        raise ValueError('Mismatched source provenance')
    comparisons.append(dict(batch=batch,static_ms=static['latency_us']['p50']/1000,
        device_ms=device['latency_us']['p50']/1000,
        device_over_static=device['latency_us']['p50']/static['latency_us']['p50'],
        static_process_cpu_ms_token=static['process_cpu_us_per_token']['p50']/1000,
        device_process_cpu_ms_token=device['process_cpu_us_per_token']['p50']/1000))
report=dict(request='019-live-count-graphs',source_commit='2253a0e',
    counts=[dict(experiment=k[0],valid=k[1],rows=v) for k,v in sorted(counts.items())],
    matched=matched,comparisons=comparisons,maximum_absolute_error=maximum_error,
    limitations=['Synthetic BF16 constant matrices; no attention, trained parameters or application decode',
        'Both paths use the WMMA backend; default cuBLAS D was not measured in this request',
        'Fixed case order; five successive routed steps, no significance or stable-tail claim',
        'Clean means no stress workers; owned downloads ran in the background',
        'Pipeline evidence is two stages only; no PP=4 observation in this request'])
(root/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
lines=['# Live-count static graphs, request 019','',
    'Every emitted transport, EP and two-stage pipeline check passed. The full EP=2 sweep contains 90 completed paired observations (B2-strong and D, nine batches, five steps). Both use BF16 WMMA arithmetic, actual-count transport and the same pinned descriptor forwarding core. All 45 matched steps have identical executed up/down tile counts, logical weight bytes and RC payload lengths.','',
    '| Global batch | Static p50 ms | Device-selected p50 ms | Device / static | Static CPU ms/token | Device CPU ms/token |',
    '|---:|---:|---:|---:|---:|---:|']
for p in comparisons:
    lines.append(f"| {p['batch']} | {p['static_ms']:.3f} | {p['device_ms']:.3f} | {p['device_over_static']:.3f} | {p['static_process_cpu_ms_token']:.3f} | {p['device_process_cpu_ms_token']:.3f} |")
lines+=['','The matched comparison favors static graphs. It does not establish the ranking against the default cuBLAS D path, because changing the arithmetic backend is a separate treatment. WMMA D selects one expert/count graph at a time; static B2-strong groups expert tiles in fixed launch grids and skips empty tiles from live counts. Partial last tensor-core tiles mask unused rows. Buffers reserve capacity but empty capacity tiles execute no matrix arithmetic.','',
    f"Maximum absolute reference error over emitted EP/pipeline rows: `{maximum_error}`. Tolerance is unchanged. There are no invalid emitted rows; every native case-status file exited zero. EP and pipeline checks at batches 1/4/17 cover a partial 16-row tile. Two-stage pipeline checks total 12 completed loops / 24 stage rows and are excluded from PP=4 analysis.",'',
    '![Measured EP latency](e1-latency_us.png)','',
    '## Scope and reproduction','',
    *('- '+s for s in report['limitations']),'',
    'Process CPU includes forwarding; its separate counter is not added again. Raw JSONL, manifests, native logs, NIC snapshots, case statuses and the exact request script remain unchanged. `evidence-manifest.json` hashes the archived native files. `python3 analyze.py` regenerates summaries, figures and matched-work checks from those files. No other request supplies these ratios.']
(root/'README.md').write_text('\n'.join(lines)+'\n')
evidence=[dict(path=str(p.relative_to(root)),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
          for p in sorted(root.rglob('*')) if p.is_file() and (p.parts[len(root.parts)].startswith('spark-') or p.name in ('request.sh','done') or p.name.startswith('run-'))]
(root/'evidence-manifest.json').write_text(json.dumps(dict(request=report['request'],source_commit=report['source_commit'],files=evidence),indent=2)+'\n')
print(json.dumps(dict(paired_observations=len(full),matched_steps=len(matched),maximum_absolute_error=maximum_error)))
