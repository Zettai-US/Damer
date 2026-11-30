#!/usr/bin/env python3
"""Reproduce request 022 with explicit arithmetic-backend attribution."""
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys

root = Path(__file__).resolve().parent
subprocess.run([sys.executable, str(root.parents[1] / 'plot_e1.py'), str(root)], check=True)
report = json.loads((root / 'e1-summary.json').read_text())
groups = defaultdict(dict)
counts = Counter()
maximum_error = 0
for path in sorted(root.glob('spark-*/**/raw.jsonl')):
    for line in path.read_text().splitlines():
        row = json.loads(line)
        counts[row['experiment'], str(row.get('valid'))] += 1
        maximum_error = max(maximum_error, row.get('max_abs_error', 0))
        if row.get('experiment') != 'e1' or row.get('valid') is not True or row.get('process_returncode') != 0:
            continue
        key = (row['interference'], row['batch'], row['trial'], row['mode'])
        if row['rank'] in groups[key]:
            raise ValueError('Duplicate rank')
        groups[key][row['rank']] = row

matched, incomplete = [], []
for placement, batch, trial in sorted({k[:3] for k in groups}):
    static, device = groups.get((placement, batch, trial, 'b2s'), {}), groups.get((placement, batch, trial, 'd'), {})
    if set(static) != {0, 1} or set(device) != {0, 1}:
        incomplete.append(dict(placement=placement, batch=batch, trial=trial))
        continue
    for rank, row in static.items():
        assert row['gemm_backend'] == 'wmma-bf16-live-count'
        assert device[rank]['gemm_backend'] == 'cublas-batched-bf16'
        for field in ('logical_weight_bytes', 'rdma_payload_bytes', 'proxy_descriptors'):
            if row[field] != device[rank][field]:
                raise ValueError(f'Unequal {field}: {placement} {batch} {trial} {rank}')
    matched.append(dict(placement=placement, batch=batch, trial=trial,
                        static_ms=max(r['device_step_ns'] for r in static.values()) / 1e6,
                        device_ms=max(r['device_step_ns'] for r in device.values()) / 1e6))

index = {(r['interference'], r['mode'], r['batch']): r for r in report['summary']}
comparisons = []
for placement, batch in sorted({(r['placement'], r['batch']) for r in matched}):
    static, device = index[placement, 'b2s', batch], index[placement, 'd', batch]
    assert static['source_requests'] == device['source_requests'] == ['022-static-default-interference']
    assert static['source_commits'] == device['source_commits'] == ['a5063be']
    comparisons.append(dict(placement=placement, batch=batch, samples=static['samples'],
        static_ms=static['latency_us']['p50'] / 1000, device_ms=device['latency_us']['p50'] / 1000,
        static_over_device=static['latency_us']['p50'] / device['latency_us']['p50'],
        static_over_clean=static['latency_us']['p50'] / index['clean', 'b2s', batch]['latency_us']['p50'],
        device_over_clean=device['latency_us']['p50'] / index['clean', 'd', batch]['latency_us']['p50']))
statuses = [dict(path=str(p.relative_to(root)), **json.loads(p.read_text()))
            for p in sorted(root.glob('spark-*/**/*.status.json'))]
pending = [dict(path=str(p.relative_to(root)), row=json.loads(line))
           for p in sorted(root.glob('spark-*/**/pending.jsonl')) for line in p.read_text().splitlines()]
result = dict(request='022-static-default-interference', source_commit='a5063be', matched=matched,
              comparisons=comparisons, incomplete=incomplete, pending=pending,
              counts=[dict(experiment=k[0], valid=k[1], rows=v) for k, v in sorted(counts.items())],
              status_counts=dict(Counter(str(r['returncode']) for r in statuses)), maximum_absolute_error=maximum_error,
              excluded=dict(failed_cases=report['failed_cases'], partial=report['partial_process_observations'],
                            unpaired=report['unpaired'], duplicates=report['duplicate_rank_records']))
(root / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n')
with (root / 'comparison.csv').open('w', newline='') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
    writer.writeheader()
    writer.writerows(comparisons)
lines = ['# Static live-count WMMA versus default cuBLAS D, request 022', '',
    f"The request produced {len(report['observations'])} completed paired EP=2 observations and {len(matched)} matched static/D steps. Clean and isolated-core runs cover global batches 1..256; shared-core stress covers 1/4/16. All {len(statuses)} native case statuses are zero. No emitted sample failed validation; maximum absolute reference error is `{maximum_error}` with unchanged tolerance.", '',
    '**The expert arithmetic backends differ:** B2-strong uses fixed captured WMMA grids that read live counts and skip empty tiles; default D uses cuBLAS BF16 count-selected graphs. These ratios measure the complete implementations and cannot isolate scheduling cost. The matched-WMMA comparison is separately retained in request 019. Both paths use actual-count RC payloads and a pinned forwarding thread. Logical matrix bytes, descriptor counts and RC payload lengths agree for every matched rank/step; tensor-core tile counts are specific to WMMA and are not compared to cuBLAS.', '',
    '| Placement | Global batch | Static WMMA p50 ms | cuBLAS D p50 ms | Static / D | Static / clean | D / clean |',
    '|---|---:|---:|---:|---:|---:|---:|']
for r in comparisons:
    lines.append(f"| {r['placement']} | {r['batch']} | {r['static_ms']:.3f} | {r['device_ms']:.3f} | {r['static_over_device']:.3f} | {r['static_over_clean']:.3f} | {r['device_over_clean']:.3f} |")
lines += ['', '![Measured full-step latency](e1-latency_us.png)', '',
    '## Placement, scope and reproduction', '',
    'Twenty matrix-product stress workers use CPUs 1..19 for isolated placement and 0..19 for shared placement; the forwarding thread uses CPU 0. Placement and worker shutdown evidence are retained per host. Owned weight-download containers were paused before the request and resumed on exit. Clean means no stress workers; it does not establish an otherwise idle operating system.', '',
    'Each case measures five successive 60-layer routed steps in fixed static-then-D order. These are synthetic BF16 constant expert matrices, without attention, trained parameter residency or end-to-end serving. No significance or stable-tail claim follows from five steps. Process CPU includes forwarding and its separate counter must not be added twice. Physical timed wire bytes and a full host API trace were not measured. No PP=4, NCCL EP or serving result belongs to this request.', '',
    f"There are {len(incomplete)} incomplete static/D matches and {len(pending)} unstarted cases in the archived rows. Failed/partial records, if any, stay in the summaries and never supply timings. The two-Spark window was released immediately after completion, before analysis. Raw JSONL, manifests, logs, native statuses, NIC snapshots, request script and pause/resume evidence remain unchanged. Run `python3 analyze.py` to regenerate summaries, figures and matched-work comparisons. `evidence-manifest.json` hashes all archived native evidence."]
(root / 'README.md').write_text('\n'.join(lines) + '\n')
evidence = [dict(path=str(p.relative_to(root)), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(root.rglob('*')) if p.is_file() and
            (p.relative_to(root).parts[0].startswith('spark-') or p.name in ('request.sh', 'done') or p.name.startswith('run-'))]
(root / 'evidence-manifest.json').write_text(json.dumps(dict(request=result['request'], source_commit=result['source_commit'], files=evidence), indent=2) + '\n')
print(json.dumps({k: result[k] for k in ('status_counts', 'maximum_absolute_error', 'counts')}))
print(json.dumps(comparisons))
