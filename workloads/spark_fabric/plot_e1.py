#!/usr/bin/env python3
"""Pair both EP ranks and plot only validated, observed full-layer runs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics


def percentile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    lo = int(index)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('directory', type=Path)
    args = ap.parse_args()
    pairs = defaultdict(dict)
    failed, duplicates = [], []
    ambiguous = set()
    for path in args.directory.rglob('raw.jsonl'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get('experiment') == 'e1-case-status' or (row.get('experiment') == 'e1' and row.get('valid') is not True):
                failed.append(row)
            if row.get('experiment') != 'e1' or row.get('valid') is not True:
                continue
            request = row.get('request') or path.parent.parent.name
            key = (request, row.get('label'), row['mode'], row['batch'], row['trial'])
            if row['rank'] in pairs[key]:
                duplicates.append(dict(key=key, rank=row['rank'], source=str(path)))
                ambiguous.add(key)
            pairs[key][row['rank']] = row
    observations, partial, unpaired = [], [], []
    for key, ranks in sorted(pairs.items()):
        if key in ambiguous:
            continue
        if set(ranks) != {0, 1}:
            unpaired.append(dict(key=key, ranks=list(ranks)))
            continue
        request, label, mode, batch, trial = key
        latency_us = max(r['device_step_ns'] for r in ranks.values()) / 1000
        record = dict(request=request, label=label, mode=mode, batch=batch, trial=trial,
                                 interference=label.split('-')[0],
                                 latency_us=latency_us, tokens_per_second=batch * 1e6 / latency_us,
                                 process_cpu_us_per_token=sum(r['process_cpu_seconds'] for r in ranks.values()) * 1e6 / batch,
                                 proxy_cpu_us_per_token=sum(r['proxy_cpu_seconds'] for r in ranks.values()) * 1e6 / batch,
                                 host_calls_per_token=sum(r['host_submission_calls'] for r in ranks.values()) / batch,
                                 route_readbacks_per_token=sum(r['host_route_readbacks'] for r in ranks.values()) / batch,
                                 nccl_send_recv_calls_per_token=sum(r['nccl_send_recv_calls'] for r in ranks.values()) / batch,
                                 both_processes_completed=all(r.get('process_returncode') == 0 for r in ranks.values()))
        (observations if record['both_processes_completed'] else partial).append(record)
    groups = defaultdict(list)
    for row in observations:
        groups[row['interference'], row['mode'], row['batch']].append(row)
    summary = []
    for (interference, mode, batch), rows in sorted(groups.items()):
        result = dict(interference=interference, mode=mode, batch=batch, samples=len(rows))
        for metric in ('latency_us', 'tokens_per_second', 'process_cpu_us_per_token',
                       'proxy_cpu_us_per_token', 'host_calls_per_token',
                       'route_readbacks_per_token', 'nccl_send_recv_calls_per_token'):
            values = [r[metric] for r in rows]
            result[metric] = dict(p50=statistics.median(values), p99=percentile(values, .99))
        summary.append(result)
    index = {(r['interference'], r['mode'], r['batch']): r for r in summary}
    for row in summary:
        clean = index.get(('clean', row['mode'], row['batch']))
        if row['interference'] == 'stress' and clean:
            row['interference_latency_ratio'] = row['latency_us']['p50'] / clean['latency_us']['p50']
    report = dict(observations=observations, partial_process_observations=partial, summary=summary, failed_cases=failed, unpaired=unpaired, duplicate_rank_records=duplicates,
                  host_calls_definition='Kernel and graph submissions; route readbacks and timed NCCL send/recv API calls listed separately',
                  latency_definition='Maximum of the two observed per-rank GPU globaltimer durations; no cross-host timestamp subtraction',
                  cpu_definition='Sum of measured rank CPU time divided by global batch; proxy CPU also listed separately',
                  wire_bytes=None)
    (args.directory / 'e1-summary.json').write_text(json.dumps(report, indent=2) + '\n')
    if not summary:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for metric, label in (('latency_us', 'Decode duration (us)'),
                          ('process_cpu_us_per_token', 'Process CPU (us/token)'),
                          ('proxy_cpu_us_per_token', 'Proxy CPU (us/token)'),
                          ('tokens_per_second', 'Tokens/s')):
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5), squeeze=False)
        for ax, interference in zip(axes[0], ('clean', 'stress')):
            for mode in ('b1', 'b2', 'd'):
                rows = sorted((r for r in summary if r['mode'] == mode and r['interference'] == interference),
                              key=lambda r: r['batch'])
                if rows:
                    ax.plot([r['batch'] for r in rows], [r[metric]['p50'] for r in rows], marker='o', label=mode)
            ax.set(xscale='log', xlabel='Global batch (tokens)', ylabel=label, title=interference)
            ax.grid(alpha=.2)
            if ax.lines:
                ax.legend()
        fig.tight_layout()
        fig.savefig(args.directory / f'e1-{metric}.svg')
        fig.savefig(args.directory / f'e1-{metric}.png', dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    main()
