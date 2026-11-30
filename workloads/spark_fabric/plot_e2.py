#!/usr/bin/env python3
"""Summarize validated pipeline rounds using only stage zero's loop timer."""
import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
from plot_e1 import percentile
from analysis_common import measured_transport, paired_provenance, provenance, same_sources, source_sets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('directory', type=Path)
    ap.add_argument('--include', type=Path, action='append', default=[])
    args = ap.parse_args()
    grouped = defaultdict(dict)
    failed, duplicate, unpaired, partial, observations, smoke = [], [], [], [], [], []
    ambiguous = set()
    sources = list(dict.fromkeys([args.directory, *args.include]))
    paths = sorted({p.resolve() for source in sources for p in source.rglob('raw.jsonl')})
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            experiment = row.get('experiment')
            if experiment == 'e2-case-status' or (experiment in ('e2', 'e2-smoke') and row.get('valid') is not True):
                failed.append(row)
            if experiment not in ('e2', 'e2-smoke') or row.get('valid') is not True:
                continue
            row.update(provenance(path, row))
            key = (row['request'], row['label'], row['mode'], row['batch_per_microbatch'], row['trial'], row['stages'])
            if row['stage'] in grouped[key]:
                duplicate.append(dict(key=key, stage=row['stage'], source=str(path)))
                ambiguous.add(key)
            grouped[key][row['stage']] = row
    policy_labels = {r.get('policy_label', 'disabled') for ranks in grouped.values() for r in ranks.values()}
    if len(policy_labels) > 1:
        raise ValueError('Use separate E2 reports for distinct descriptor policies')
    backends = {r.get('gemm_backend', 'cublas-batched-bf16') for ranks in grouped.values() for r in ranks.values()}
    if len(backends) > 1:
        raise ValueError('Use separate E2 reports for distinct expert backends')
    for key, ranks in sorted(grouped.items()):
        if key in ambiguous:
            continue
        request, label, mode, batch, trial, stages = key
        if set(ranks) != set(range(stages)):
            unpaired.append(dict(key=key, stages=list(ranks)))
            continue
        stage0 = ranks[0]
        if not stage0.get('stage0_loop_ns') or any(r['microbatches'] != 4 or r['layers_per_stage'] != 15 for r in ranks.values()):
            raise ValueError('Invalid pipeline dimensions or missing stage-zero timer')
        latency = stage0['stage0_loop_ns'] / 1000
        tokens = 4 * batch
        interference = stage0.get('interference', label.split('-')[0])
        if any(r.get('interference', r['label'].split('-')[0]) != interference for r in ranks.values()):
            raise ValueError('Mismatched stage interference placement')
        transport = stage0.get('transport', 'rc' if mode == 'd' else 'nccl')
        if any(r.get('transport', 'rc' if mode == 'd' else 'nccl') != transport for r in ranks.values()):
            raise ValueError('Mismatched stage transport')
        observation = dict(request=request, label=label, mode=mode, transport=transport, stages=stages, interference=interference,
                           batch_per_microbatch=batch, microbatches=4, trial=trial,
                           latency_us=latency, tokens_per_second=tokens * 1e6 / latency,
                           process_cpu_us_per_token=sum(r['process_cpu_seconds'] for r in ranks.values()) * 1e6 / tokens,
                           proxy_cpu_us_per_token=sum(r['proxy_cpu_seconds'] for r in ranks.values()) * 1e6 / tokens,
                           host_submissions_per_token=sum(r['host_submission_calls'] for r in ranks.values()) / tokens,
                           route_readbacks_per_token=sum(r['host_route_readbacks'] for r in ranks.values()) / tokens,
                           aggregate_logical_weight_gbs=sum(r['logical_weight_bytes'] for r in ranks.values()) / stage0['stage0_loop_ns'],
                           aggregate_logical_weight_bytes=sum(r['logical_weight_bytes'] for r in ranks.values()),
                           maximum_absolute_error=max(r['max_abs_error'] for r in ranks.values()),
                           completed=all(r.get('process_returncode') == 0 for r in ranks.values()))
        observation.update(paired_provenance(list(ranks.values())))
        observation.update(measured_transport(list(ranks.values()), tokens))
        if not observation['completed']:
            partial.append(observation)
        elif stages == 2:
            smoke.append(observation)
        else:
            observations.append(observation)
    groups = defaultdict(list)
    for row in observations:
        groups[row['interference'], row['mode'], row['transport'], row['batch_per_microbatch']].append(row)
    summary = []
    for (interference, mode, transport, batch), rows in sorted(groups.items()):
        record = dict(interference=interference, mode=mode, transport=transport, batch_per_microbatch=batch, microbatches=4, samples=len(rows))
        record.update(source_sets(rows))
        for metric in ('latency_us', 'tokens_per_second', 'process_cpu_us_per_token', 'proxy_cpu_us_per_token',
                       'host_submissions_per_token', 'route_readbacks_per_token', 'aggregate_logical_weight_gbs'):
            values = [r[metric] for r in rows]
            record[metric] = dict(p50=statistics.median(values), p99=percentile(values, .99))
        for metric in ('rdma_payload_bytes_per_token', 'proxy_descriptors_per_token', 'host_rdma_writes_per_token'):
            if all(metric in r for r in rows):
                values = [r[metric] for r in rows]
                record[metric] = dict(p50=statistics.median(values), p99=percentile(values, .99))
        summary.append(record)
    clean = {(r['mode'], r['transport'], r['batch_per_microbatch']): r for r in summary if r['interference'] == 'clean'}
    for row in summary:
        baseline = clean.get((row['mode'], row['transport'], row['batch_per_microbatch']))
        if baseline and row['interference'] != 'clean':
            row['latency_degradation_p50'] = row['latency_us']['p50'] / baseline['latency_us']['p50']
    index = {(r['interference'], r['mode'], r['transport'], r['batch_per_microbatch']): r for r in summary}
    comparisons = []
    comparison_exclusions = []
    for row in summary:
        if row['mode'] != 'd':
            continue
        baseline = index.get((row['interference'], 'b1', row['transport'], row['batch_per_microbatch']))
        if baseline:
            if not same_sources(baseline, row):
                comparison_exclusions.append(dict(interference=row['interference'], transport=row['transport'],
                    batch_per_microbatch=row['batch_per_microbatch'], reason='B1/D source requests or commits differ'))
                continue
            comparisons.append(dict(
                interference=row['interference'], transport=row['transport'], batch_per_microbatch=row['batch_per_microbatch'],
                source_requests=row['source_requests'], source_commits=row['source_commits'],
                b1_samples=baseline['samples'], d_samples=row['samples'],
                b1_latency_us_p50=baseline['latency_us']['p50'], d_latency_us_p50=row['latency_us']['p50'],
                b1_over_d_latency_p50=baseline['latency_us']['p50'] / row['latency_us']['p50']))
    report = dict(source_directories=[str(p) for p in sources], observations=observations, summary=summary,
                  primary_comparisons=comparisons,
                  comparison_exclusions=comparison_exclusions,
                  two_stage_checks=smoke, failed=failed, partial=partial, unpaired=unpaired, duplicate=duplicate,
                  latency_definition='Stage-zero GPU globaltimer from before four submissions until every returned microbatch completes; no cross-host clock subtraction',
                  tokens_definition='Four times batch_per_microbatch per completed loop',
                  cpu_definition='Sum of measured process clocks across stages, proxy included and also reported separately',
                  host_calls_definition='Explicit stage-work kernel/graph submissions; route readbacks, cuBLAS, NCCL and direct/proxy RC posts are separate counters. Timing kernels, events, synchronization and other runtime calls are not counted; no complete API trace was collected',
                  weight_definition='Sum of logical BF16 matrix bytes across stages divided by stage-zero loop duration; not hardware DRAM traffic', wire_bytes=None)
    (args.directory / 'e2-summary.json').write_text(json.dumps(report, indent=2) + '\n')
    columns = ['interference', 'mode', 'transport', 'batch_per_microbatch', 'microbatches', 'samples']
    metrics = ('latency_us', 'tokens_per_second', 'process_cpu_us_per_token', 'proxy_cpu_us_per_token',
               'host_submissions_per_token', 'route_readbacks_per_token', 'aggregate_logical_weight_gbs',
               'rdma_payload_bytes_per_token', 'proxy_descriptors_per_token', 'host_rdma_writes_per_token')
    columns += [f'{metric}_{quantile}' for metric in metrics for quantile in ('p50', 'p99')]
    columns += ['source_requests', 'source_commits']
    with (args.directory / 'e2-summary.csv').open('w', newline='') as output:
        writer = csv.DictWriter(output, fieldnames=columns)
        writer.writeheader()
        for row in summary:
            flat = {column: row[column] for column in columns[:6]}
            flat.update({f'{metric}_{quantile}': row[metric][quantile]
                         for metric in metrics if metric in row for quantile in ('p50', 'p99')})
            flat.update({key: ';'.join(row[key]) for key in ('source_requests', 'source_commits')})
            writer.writerow(flat)
    if not summary:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.hashsalt'] = 'damer-spark-20261130'
    for metric, title in [('latency_us', 'Pipeline loop duration (us)'), ('tokens_per_second', 'Tokens/s'),
                          ('process_cpu_us_per_token', 'Process CPU (us/token)'), ('proxy_cpu_us_per_token', 'Proxy CPU (us/token)'),
                          ('host_submissions_per_token', 'Host submissions/token'),
                          ('aggregate_logical_weight_gbs', 'Aggregate logical weight GB/s')]:
        for interference in sorted({r['interference'] for r in summary}):
            for comparison, modes in [('primary', ('b1', 'd')), ('all', ('b1', 'b2', 'b2s', 'd'))]:
                fig, ax = plt.subplots(figsize=(5.2, 3.5))
                for mode in modes:
                    for transport in sorted({r['transport'] for r in summary if r['mode'] == mode}):
                        rows = sorted((r for r in summary if r['mode'] == mode and r['transport'] == transport
                                       and r['interference'] == interference), key=lambda r: r['batch_per_microbatch'])
                        if rows:
                            label = ('Static graph, capacity-padded' if mode == 'b2' else
                                     'Static graph, live count' if mode == 'b2s' else
                                     'Host-driven, same transport' if mode == 'b1' and transport == 'rc' else mode)
                            ax.plot([r['batch_per_microbatch'] for r in rows], [r[metric]['p50'] for r in rows],
                                    marker='o', label=f'{label} ({transport})')
                ax.set(xscale='log', xlabel='Tokens per microbatch (four in flight)', ylabel=title, title=interference)
                ax.grid(alpha=.2)
                if ax.lines:
                    ax.legend()
                fig.tight_layout()
                suffix = '' if interference == 'clean' else f'-{interference}'
                fig.savefig(args.directory / f'e2-{comparison}-{metric}{suffix}.svg', metadata={'Date': None})
                fig.savefig(args.directory / f'e2-{comparison}-{metric}{suffix}.png', dpi=180)
                plt.close(fig)


if __name__ == '__main__':
    main()
