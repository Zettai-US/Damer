#!/usr/bin/env python3
"""Reproduce native descriptor costs and same-request policy comparisons."""
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics

root=Path(__file__).resolve().parent
groups=defaultdict(dict)
probe=defaultdict(list)
errors=[]
for path in root.glob('spark-*/**/raw.jsonl'):
    for line in path.read_text().splitlines():
        row=json.loads(line)
        if row['experiment']=='descriptor-policy':
            host=path.relative_to(root).parts[0];policy=path.parent.name.removeprefix('probe-')
            expected=int(policy=='size-tiered' and row['bytes']>8192)
            assert row['path']==expected and row['calls']==100000
            assert row['priority']==(10 if row['bytes']<=8192 else 2)
            assert row['direct']+row['chunked']==row['calls']
            probe[host,policy,row['bytes']].append(row)
            continue
        if row.get('experiment') not in ('e1','e2-smoke'):
            continue
        if not row.get('valid') or row.get('process_returncode')!=0:
            errors.append(row)
            continue
        experiment=row['experiment'];policy=row['policy_label']
        batch=row.get('batch',row.get('batch_per_microbatch'))
        rank=row.get('rank',row.get('stage'))
        key=(experiment,policy,batch,row['trial'])
        if rank in groups[key]:
            raise ValueError('Duplicate rank/stage observation')
        groups[key][rank]=row
        if policy=='disabled':
            assert row['policy_calls']==0 and row['policy_ns']==0
        else:
            assert row['policy_calls']==row['proxy_descriptors']
            assert row['policy_direct']+row['policy_chunked']==row['policy_calls']
        if policy=='direct':
            assert row['policy_chunked']==0 and row['verbs_writes']==row['proxy_descriptors']
        if policy=='size-tiered' and experiment=='e1':
            assert row['verbs_writes']==row['policy_direct']+2*row['policy_chunked']
samples=[]
for (experiment,policy,batch,trial),ranks in sorted(groups.items()):
    if set(ranks)!={0,1}:
        raise ValueError('Incomplete EP=2 or two-stage loop')
    baseline=groups[experiment,'disabled',batch,trial]
    for rank,row in ranks.items():
        assert row['rdma_payload_bytes']==baseline[rank]['rdma_payload_bytes']
        assert row['logical_weight_bytes']==baseline[rank]['logical_weight_bytes']
        if policy=='size-tiered':
            assert row['policy_priority_sum']==groups[experiment,'direct',batch,trial][rank]['policy_priority_sum']
    ns=max(r['device_step_ns'] for r in ranks.values()) if experiment=='e1' else ranks[0]['stage0_loop_ns']
    samples.append(dict(experiment=experiment,policy=policy,batch=batch,trial=trial,latency_ms=ns/1e6,
        process_cpu_seconds=sum(r['process_cpu_seconds'] for r in ranks.values()),
        proxy_cpu_seconds=sum(r['proxy_cpu_seconds'] for r in ranks.values()),
        calls=sum(r['policy_calls'] for r in ranks.values()),runtime_ns=sum(r['policy_ns'] for r in ranks.values()),
        writes=sum(r['verbs_writes'] for r in ranks.values()),payload_bytes=sum(r['rdma_payload_bytes'] for r in ranks.values())))
summary=[]
for experiment,policy,batch in sorted({(r['experiment'],r['policy'],r['batch']) for r in samples}):
    selected=[r for r in samples if (r['experiment'],r['policy'],r['batch'])==(experiment,policy,batch)]
    baseline=[r for r in samples if (r['experiment'],r['policy'],r['batch'])==(experiment,'disabled',batch)]
    median=statistics.median(r['latency_ms'] for r in selected)
    summary.append(dict(experiment=experiment,policy=policy,batch=batch,samples=len(selected),median_ms=median,
        over_disabled=median/statistics.median(r['latency_ms'] for r in baseline),
        total_calls=sum(r['calls'] for r in selected),total_writes=sum(r['writes'] for r in selected)))
costs=[]
for (host,policy,size),rows in sorted(probe.items()):
    assert len(rows)==5
    costs.append(dict(host=host,policy=policy,bytes=size,blocks=5,calls_per_block=100000,
        runtime_ns_per_call_median=statistics.median(r['runtime_ns']/r['calls'] for r in rows),
        loop_ns_per_call_median=statistics.median(r['loop_ns']/r['calls'] for r in rows)))
report=dict(request='021-descriptor-policies',source_commit='a5063be',probe=costs,samples=samples,summary=summary,excluded=errors,
    scope='EP=2 full-layer timings and two-stage pipeline only; no four-stage or complete application result',
    timing='Clock-bracketed interpreter calls; loop totals additionally include timing/counter overhead. Blocks average 100000 calls; not a per-call latency distribution.',
    limits='Five successive steps, fixed disabled/direct/size-tiered order. Returned priorities are recorded; the single-outstanding descriptor protocol does not reorder queued traffic.')
(root/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
with (root/'summary.csv').open('w',newline='') as handle:
    writer=csv.DictWriter(handle,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(7,2.4))
for policy,marker in [('direct','o'),('size-tiered','s')]:
    points=[r for r in summary if r['experiment']=='e1' and r['policy']==policy]
    axes[0].plot([r['batch'] for r in points],[r['over_disabled'] for r in points],marker=marker,label=policy)
axes[0].axhline(1,color='grey',linestyle=':');axes[0].set(xscale='log',xlabel='Global EP=2 tokens',ylabel='Median / disabled',title='Full 60-layer steps');axes[0].legend(fontsize=8)
for host in sorted({r['host'] for r in costs}):
    for policy in ('direct','size-tiered'):
        points=[r for r in costs if r['host']==host and r['policy']==policy]
        axes[1].plot([r['bytes'] for r in points],[r['runtime_ns_per_call_median'] for r in points],marker='.',label=f'{host[-4:]} {policy}')
axes[1].set(xscale='log',xlabel='Descriptor bytes',ylabel='Clock-bracketed ns/call',title='Median block average');axes[1].legend(fontsize=7)
fig.tight_layout();fig.savefig(root/'policy-effect.pdf',metadata={'CreationDate':None,'ModDate':None});fig.savefig(root/'policy-effect.png',dpi=200);plt.close(fig)
lines=['# Compiled descriptor policy, request 021','',
    'The pinned bpftime runtime built natively on both Sparks. Every emitted EP and two-stage pipeline sample passed the unchanged reference. Per-descriptor probes execute the compiled BPF through the userspace interpreter, not a native replacement. Five blocks average 100,000 calls per descriptor size and policy; warmup is separate. Clock-bracketed interpreter intervals and whole-loop costs remain separate.','',
    '| Host | Policy | Bytes | Interpreter ns/call | Whole loop ns/call |','|---|---|---:|---:|---:|']
for r in costs:
    lines.append(f"| {r['host']} | {r['policy']} | {r['bytes']} | {r['runtime_ns_per_call_median']:.1f} | {r['loop_ns_per_call_median']:.1f} |")
lines+=['','## Whole-step EP=2 effects','','| Global batch | Disabled ms | Direct policy ms | Size-tiered ms | Direct / disabled | Tiered / disabled |','|---:|---:|---:|---:|---:|---:|']
for batch in sorted({r['batch'] for r in summary if r['experiment']=='e1'}):
    points={r['policy']:r for r in summary if r['experiment']=='e1' and r['batch']==batch}
    lines.append(f"| {batch} | {points['disabled']['median_ms']:.3f} | {points['direct']['median_ms']:.3f} | {points['size-tiered']['median_ms']:.3f} | {points['direct']['over_disabled']:.4f} | {points['size-tiered']['over_disabled']:.4f} |")
lines+=['','![Measured policy effects](policy-effect.png)','',
    'Direct and size-tiered execute the same policy structure and priorities. Size-tiered selects direct RC through 8192 bytes and 8192-byte chunks above it; direct selects one write for every payload. The compiled path change changes actual verbs-write counts. Every timed policy call corresponds to one descriptor; matched policy variants have equal logical matrix work, RC payload bytes and returned-priority sums. E1 chunked descriptors use two writes; arrival flags stay ordered after completed payload chunks.','',
    'Returned priority is recorded, but one descriptor is outstanding at a time, so this is not evidence of hot-fetch/cold-eviction queue ordering. The demonstration classifies descriptor lengths. Process CPU includes the forwarding thread. Owned downloads were paused during these measurements and resumed by cleanup; pause/resume logs are retained. Modes run in fixed disabled/direct/size-tiered order, with five steps; small median differences do not establish statistical significance.','',
    'The two-stage pipeline has 18 completed loops / 36 stage records over three batches and three policies, two steps each. Its timings and counters are retained in comparison.json and summary.csv as `e2-smoke`; they supply no PP=4 performance claim. Full four-stage policy effects and interference remain unmeasured here. No attention, trained weights, full parameter residency or complete serving run is measured.','',
    '`python3 analyze.py` regenerates figures, CSV and matched-work/path checks. Raw JSONL, source/build logs, policy plans and object hashes, manifests, case outcomes and exact request script stay unchanged. evidence-manifest.json hashes the archived native files.']
(root/'README.md').write_text('\n'.join(lines)+'\n')
files=[dict(path=str(p.relative_to(root)),sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(root.rglob('*')) if p.is_file() and (p.parts[len(root.parts)].startswith('spark-') or p.name in ('done','request.sh') or p.name.startswith('run-'))]
(root/'evidence-manifest.json').write_text(json.dumps(dict(request=report['request'],source_commit=report['source_commit'],files=files),indent=2)+'\n')
print(json.dumps(dict(paired_steps=len(samples),probe_blocks=sum(len(v) for v in probe.values()),excluded=len(errors))))
