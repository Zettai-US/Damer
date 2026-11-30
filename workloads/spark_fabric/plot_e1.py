#!/usr/bin/env python3
"""Pair both EP ranks and plot only validated, observed full-layer runs."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
from analysis_common import measured_transport, paired_provenance, provenance, source_sets


def percentile(values, q):
    values = sorted(values)
    index = (len(values) - 1) * q
    lo = int(index)
    hi = min(lo + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (index - lo)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('directory', type=Path)
    ap.add_argument('--include', type=Path, action='append', default=[])
    args = ap.parse_args()
    pairs = defaultdict(dict)
    failed, duplicates = [], []
    ambiguous = set()
    sources = list(dict.fromkeys([args.directory, *args.include]))
    paths = sorted({p.resolve() for source in sources for p in source.rglob('raw.jsonl')})
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get('experiment') == 'e1-case-status' or (row.get('experiment') == 'e1' and row.get('valid') is not True):
                failed.append(row)
            if row.get('experiment') != 'e1' or row.get('valid') is not True:
                continue
            row.update(provenance(path, row))
            request = row.get('request') or path.parent.parent.name
            key = (request, row.get('label'), row['mode'], row['batch'], row['trial'])
            if row['rank'] in pairs[key]:
                duplicates.append(dict(key=key, rank=row['rank'], source=str(path)))
                ambiguous.add(key)
            pairs[key][row['rank']] = row
    policy_labels = {r.get('policy_label', 'disabled') for ranks in pairs.values() for r in ranks.values()}
    if len(policy_labels) > 1:
        raise ValueError('Use separate E1 reports for distinct descriptor policies')
    observations, partial, unpaired = [], [], []
    for key, ranks in sorted(pairs.items()):
        if key in ambiguous:
            continue
        if set(ranks) != {0, 1}:
            unpaired.append(dict(key=key, ranks=list(ranks)))
            continue
        request, label, mode, batch, trial = key
        if any(r['layers'] != 60 for r in ranks.values()):
            raise ValueError('Full E1 observations require 60 layers')
        for field in ('gemm_backend', 'interference'):
            if len({r.get(field) for r in ranks.values()}) != 1:
                raise ValueError(f'Paired ranks disagree on {field}')
        latency_us = max(r['device_step_ns'] for r in ranks.values()) / 1000
        record = dict(request=request, label=label, mode=mode, batch=batch, trial=trial,
                                 interference=ranks[0].get('interference', label.split('-')[0]),
                                 gemm_backend=ranks[0].get('gemm_backend', 'hand-written'),
                                 latency_us=latency_us, tokens_per_second=batch * 1e6 / latency_us,
                                 process_cpu_us_per_token=sum(r['process_cpu_seconds'] for r in ranks.values()) * 1e6 / batch,
                                 proxy_cpu_us_per_token=sum(r['proxy_cpu_seconds'] for r in ranks.values()) * 1e6 / batch,
                                 host_calls_per_token=sum(r['host_submission_calls'] for r in ranks.values()) / batch,
                                 route_readbacks_per_token=sum(r['host_route_readbacks'] for r in ranks.values()) / batch,
                                 nccl_send_recv_calls_per_token=sum(r['nccl_send_recv_calls'] for r in ranks.values()) / batch,
                                 both_processes_completed=all(r.get('process_returncode') == 0 for r in ranks.values()))
        record.update(paired_provenance(list(ranks.values())))
        record.update(measured_transport(list(ranks.values()), batch))
        record['maximum_absolute_error'] = max(r['max_abs_error'] for r in ranks.values())
        if all('logical_weight_bytes' in r for r in ranks.values()):
            record['aggregate_logical_weight_bytes'] = sum(r['logical_weight_bytes'] for r in ranks.values())
        if all('effective_weight_gbs' in r for r in ranks.values()):
            record['effective_weight_gbs_min_rank'] = min(r['effective_weight_gbs'] for r in ranks.values())
        if all('cublas_host_calls' in r for r in ranks.values()):
            record['cublas_host_calls_per_token'] = sum(r['cublas_host_calls'] for r in ranks.values()) / batch
        (observations if record['both_processes_completed'] else partial).append(record)
    groups = defaultdict(list)
    for row in observations:
        groups[row['gemm_backend'], row['interference'], row['mode'], row['batch']].append(row)
    summary = []
    for (backend, interference, mode, batch), rows in sorted(groups.items()):
        result = dict(gemm_backend=backend, interference=interference, mode=mode, batch=batch, samples=len(rows))
        result.update(source_sets(rows))
        for metric in ('latency_us', 'tokens_per_second', 'process_cpu_us_per_token',
                       'proxy_cpu_us_per_token', 'host_calls_per_token',
                       'route_readbacks_per_token', 'nccl_send_recv_calls_per_token',
                       'effective_weight_gbs_min_rank', 'cublas_host_calls_per_token',
                       'rdma_payload_bytes_per_token', 'proxy_descriptors_per_token'):
            if not all(metric in r for r in rows):
                continue
            values = [r[metric] for r in rows]
            result[metric] = dict(p50=statistics.median(values), p99=percentile(values, .99))
        summary.append(result)
    index = {(r['gemm_backend'], r['interference'], r['mode'], r['batch']): r for r in summary}
    for row in summary:
        clean = index.get((row['gemm_backend'], 'clean', row['mode'], row['batch']))
        if row['interference'] != 'clean' and clean:
            row['interference_latency_ratio'] = row['latency_us']['p50'] / clean['latency_us']['p50']
    report = dict(source_directories=[str(p) for p in sources], observations=observations, partial_process_observations=partial, summary=summary, failed_cases=failed, unpaired=unpaired, duplicate_rank_records=duplicates,
                  host_calls_definition='Explicit work kernel/graph submissions only; cuBLAS calls, route readback operations, NCCL send/recv and proxy posts listed separately. Not a full runtime API trace; synchronization, event, allocation and library-internal calls are excluded',
                  latency_definition='Maximum of the two observed per-rank GPU globaltimer durations; no cross-host timestamp subtraction',
                  cpu_definition='Sum of measured rank CPU time divided by global batch; proxy CPU also listed separately',
                  payload_definition='Recorded RDMA write lengths including arrival flags; no Ethernet/IP/RDMA overhead, unavailable for NCCL paths',
                  wire_bytes=None)
    (args.directory / 'e1-summary.json').write_text(json.dumps(report, indent=2) + '\n')
    dimensions = ['gemm_backend', 'interference', 'mode', 'batch', 'samples']
    metrics = sorted({key for r in summary for key, value in r.items() if isinstance(value, dict)})
    columns = dimensions + [f'{metric}_{quantile}' for metric in metrics for quantile in ('p50', 'p99')]
    columns += ['source_requests', 'source_commits']
    with (args.directory / 'e1-summary.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for r in summary:
            flat = {key: r[key] for key in dimensions}
            flat.update({f'{metric}_{q}': r[metric][q] for metric in metrics if metric in r for q in ('p50', 'p99')})
            flat.update({key: ';'.join(r[key]) for key in ('source_requests', 'source_commits')})
            writer.writerow(flat)
    if not summary:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.hashsalt'] = 'damer-spark-20261130'
    for metric, label in (('latency_us', 'Decode duration (us)'),
                          ('process_cpu_us_per_token', 'Process CPU (us/token)'),
                          ('proxy_cpu_us_per_token', 'Proxy CPU (us/token)'),
                          ('tokens_per_second', 'Tokens/s'),
                          ('effective_weight_gbs_min_rank', 'Logical weight GB/s (min rank)')):
        if not any(metric in r for r in summary):
            continue
        interferences = [k for k in ('clean', 'isolated', 'stress') if any(r['interference']==k for r in summary)]
        fig, axes = plt.subplots(1, len(interferences), figsize=(4.5*len(interferences), 3.5), squeeze=False)
        for ax, interference in zip(axes[0], interferences):
            for backend in sorted({r['gemm_backend'] for r in summary}):
                for mode in ('b1', 'b2', 'b2s', 'd'):
                    rows = sorted((r for r in summary if r['gemm_backend'] == backend and r['mode'] == mode
                                   and r['interference'] == interference and metric in r), key=lambda r: r['batch'])
                    if rows:
                        ax.plot([r['batch'] for r in rows], [r[metric]['p50'] for r in rows], marker='o', label=f'{"static graph, capacity-padded" if mode == "b2" else "static graph, live count" if mode == "b2s" else mode} ({backend})')
            ax.set(xscale='log', xlabel='Global batch (tokens)', ylabel=label, title=interference)
            ax.grid(alpha=.2)
            if ax.lines:
                ax.legend()
        fig.tight_layout()
        fig.savefig(args.directory / f'e1-{metric}.svg', metadata={'Date': None})
        fig.savefig(args.directory / f'e1-{metric}.png', dpi=180)
        plt.close(fig)
        if metric in ('latency_us', 'process_cpu_us_per_token', 'tokens_per_second'):
            fig, axes = plt.subplots(1, len(interferences), figsize=(4.5*len(interferences), 3.5), squeeze=False)
            for ax, interference in zip(axes[0], interferences):
                for backend in sorted({r['gemm_backend'] for r in summary}):
                    for mode in ('b1', 'd'):
                        rows = sorted((r for r in summary if r['gemm_backend'] == backend and r['mode'] == mode
                                       and r['interference'] == interference), key=lambda r: r['batch'])
                        if rows:
                            ax.plot([r['batch'] for r in rows], [r[metric]['p50'] for r in rows], marker='o', label=f'{mode} ({backend})')
                ax.set(xscale='log', xlabel='Global batch (tokens)', ylabel=label, title=interference)
                ax.grid(alpha=.2)
                if ax.lines:
                    ax.legend()
            fig.tight_layout()
            fig.savefig(args.directory / f'e1-primary-{metric}.svg', metadata={'Date': None})
            fig.savefig(args.directory / f'e1-primary-{metric}.png', dpi=180)
            plt.close(fig)


if __name__ == '__main__':
    main()
