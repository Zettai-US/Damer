"""Validate hardware campaigns; export aggregates and paper figures.

Every platform label in a figure is read from the run's recorded hardware
detection. A profile name never appears in a figure.
"""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'fabric_nic')]
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from analyze import COLORS, MARKERS, POLICIES, TASKS, TITLES, interval  # fabric_nic
from campaign import GPU_TASKS, build_cases
import hardware

# Same policy keys as the simulator campaigns; the names say where work runs here.
LABELS = ('Bulk + consumer', 'Compute at tier', 'Tier result cache', 'Consumer result cache')
CELL = ('client_host', 'source', 'endpoint', 'suite', 'task', 'size', 'workers', 'reuse')
METRICS = ('pipeline_ns', 'retrieval_ns', 'publication_ns', 'pipeline_bytes', 'retrieval_bytes',
           'payload_bytes', 'read_ns', 'kernel_ns', 'h2d_ns', 'device_kernel_ns', 'readback_ns')
DEVICE = ('h2d_ns', 'device_kernel_ns', 'readback_ns')
KINDS = {'cxl': ('CXL expander', 'CXL'), 'dram': ('DRAM', 'DRAM'), 'cpuless': ('CPU-less memory', 'CPU-less'),
         'simulator': ('CXLMemSim', 'Simulator')}


def load(directory, remote):
    metadata = json.loads((directory / 'metadata.json').read_text())
    raw = hardware.records(directory)
    assert hashlib.sha256(raw).hexdigest() == metadata['campaigns_sha256']
    rows = [json.loads(line) for line in raw.splitlines()]
    repetitions = metadata['repetitions']
    if remote:
        configs = [[name, 'host'] for name in metadata['sources']]
        expected = len(configs) * 10 * 4 * repetitions * len(metadata['clients'])
    else:
        configs = metadata['configs']
        cases = build_cases(False)
        expected = sum(4 * repetitions * sum(1 for c in cases if endpoint == 'host' or c[0] in GPU_TASKS)
                       for _, endpoint in configs)
    assert len(rows) == expected, (len(rows), expected)
    for name, source in metadata['sources'].items():
        if source['kind'] != 'simulator':  # The label must describe where the bytes were.
            report = source['placement']
            pages = report['capacity'] // report['page_size']
            assert report['pages_by_node'] == {str(source['node']): pages}, name
    seen = set()
    paired = defaultdict(list)
    for row in rows:
        row.setdefault('client_host', 'local')
        key = tuple(row[k] for k in (*CELL, 'repetition'))
        assert (*key, row['policy']) not in seen
        seen.add((*key, row['policy']))
        assert [row['source'], row['endpoint']] in configs
        assert row['result_valid'] and len(row['requests']) == row['reuse'] * row['workers']
        assert row['pipeline_ns'] >= row['retrieval_ns'] > 0
        assert row['pipeline_ns'] >= row['publication_ns'] > 0
        assert row['publication_wire_bytes'] == row['workers'] * (row['size'] + 186)
        for r in row['requests']:
            for metric in DEVICE:
                r.setdefault(metric, 0)
            hit = row['policy'] == 'host_cache' and r['request'] > 0
            assert r['tx_bytes'] == (0 if hit else 105)
            assert r['rx_bytes'] == (0 if hit else 81 + r['output_bytes'])
            assert r['cache_hit'] == int(row['policy'] == 'nic_cache' and r['request'] > 0)
            assert r['host_cache_hit'] == int(hit)
            assert r['epoch'] == (0 if hit else row['epoch'])
            if row['endpoint'] == 'gpu':
                # Each result was read back from the device; a copy happened unless it was retained there.
                assert r['readback_ns'] > 0 and (r['h2d_ns'] > 0) == (not hit)
            else:
                assert not any(r[metric] for metric in DEVICE)
        row['retrieval_bytes'] = sum(r['rx_bytes'] + r['tx_bytes'] for r in row['requests'])
        row['pipeline_bytes'] = row['publication_wire_bytes'] + row['retrieval_bytes']
        row['payload_bytes'] = sum(r['output_bytes'] for r in row['requests'])
        for metric in ('read_ns', 'kernel_ns', *DEVICE):
            row[metric] = sum(r[metric] for r in row['requests'])
        paired[key].append(row)
    inputs = defaultdict(set)
    for key, group in paired.items():
        assert sorted(r['policy'] for r in group) == sorted(POLICIES)
        assert len({tuple(r['input_sha256']) for r in group}) == 1
        assert len({r['plan_sha256'] for r in group}) == 1
        for w in range(group[0]['workers']):
            assert len({r['requests'][w * r['reuse']]['validated_sha256'] for r in group}) == 1
        inputs[key[3:]].add(tuple(group[0]['input_sha256']))
    # Sources, endpoints, and clients saw identical payloads, so they can be compared within a block.
    assert all(len(v) == 1 for v in inputs.values())
    positions = defaultdict(Counter)
    for row in rows:
        positions[tuple(row[k] for k in (*CELL, 'policy'))][row['randomized_order']] += 1
    for counts in positions.values():
        assert counts == Counter({i: repetitions // 4 for i in range(4)})
    return metadata, rows


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in (*CELL, 'policy'))].append(row)
    for group in groups.values():
        group.sort(key=lambda r: r['repetition'])
    index = {}
    for key, group in groups.items():
        record = dict(zip((*CELL, 'policy'), key))
        record['n'] = len(group)
        for metric in METRICS:
            record[metric] = interval([r[metric] for r in group])
        baseline = groups[(*key[:8], 'host')]
        record['paired_speedup'] = interval([a['pipeline_ns'] / b['pipeline_ns']
                                             for a, b in zip(baseline, group)])
        record['paired_byte_ratio'] = interval([b['pipeline_bytes'] / a['pipeline_bytes']
                                                for a, b in zip(baseline, group)])
        index[key] = record
    return index


def describe(metadata):
    """Human labels derived only from what the run detected."""
    machine = metadata['machine']
    gpu = sorted({g['name'].replace('NVIDIA ', '').replace('GeForce ', '') for g in machine['gpus']})
    long = {name: KINDS[s['kind']][0] + ('' if s['node'] is None else f" (node {s['node']})")
            for name, s in metadata['sources'].items()}
    return {'gpu': ' + '.join(gpu) or 'no GPU', 'cpu': machine['cpu_model'], 'sources': long,
            'short': {name: KINDS[s['kind']][1] for name, s in metadata['sources'].items()}}


def hardware_sources(metadata):
    """Tier sources, memory without CPUs first and local DRAM as its control."""
    names = [n for n, s in metadata['sources'].items() if s['kind'] != 'simulator']
    return sorted(names, key=lambda n: metadata['sources'][n]['kind'] == 'dram')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', type=Path, required=True)
    parser.add_argument('--remote', type=Path)
    parser.add_argument('--earlier-runs', type=Path, nargs='*', default=[],
                        help='Earlier runs of the local campaign: run directories or summary.json files')
    parser.add_argument('--probe', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    metadata, rows = load(args.local, False)
    names = describe(metadata)
    remote_metadata = None
    if args.remote:
        remote_metadata, remote_rows = load(args.remote, True)
        rows = rows + remote_rows
    fields = (*CELL, 'policy', 'repetition', *METRICS)
    with (args.output / 'campaign_summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row[k] for k in fields} for row in rows)
    index = summarize(rows)
    (args.output / 'summary.json').write_text(json.dumps(list(index.values()), indent=2) + '\n')

    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5, 'axes.titlesize': 9,
                         'axes.labelsize': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.pad_inches': .035})
    figures = []

    def save(fig, name):
        for suffix, options in (('.pdf', {}), ('.svg', {}), ('.png', {'dpi': 220})):
            fig.savefig(args.output / (name + suffix), bbox_inches='tight', **options)
        plt.close(fig)
        figures.append(name)

    def log_axis(ax, ticks):
        ax.set_yscale('log')
        ax.set_yticks(ticks, [f'{t:g}' for t in ticks])
        ax.minorticks_off()

    def policies(axes, cells, titles, ticks):
        """One panel per cell: E2E time of the four policies over the five 1 MiB tasks."""
        for ax, cell, title, panel in zip(axes, cells, titles, 'abcd'):
            for j, policy in enumerate(POLICIES):
                values = np.asarray([index[(*cell, t, 1048576, 1, 4, policy)]['pipeline_ns']
                                     for t in TASKS]) / 1e6
                ax.errorbar(np.arange(5) + (j - 1.5) * .17, values[:, 0],
                            yerr=[values[:, 0] - values[:, 1], values[:, 2] - values[:, 0]],
                            fmt=MARKERS[j], color=COLORS[j], markersize=4, capsize=2, linewidth=.85,
                            label=LABELS[j])
            ax.set_xticks(range(5), TITLES, rotation=22, ha='right')
            ax.set_title(f'({panel}) {title}')
            log_axis(ax, ticks)
            ax.set_ylim(ticks[0] * .8, ticks[-1] * 1.25)
            ax.grid(axis='y', alpha=.2, linewidth=.5)
        axes[0].set_ylabel('E2E transaction time (ms)')
        fig = axes[0].figure
        fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False,
                   columnspacing=1.0, handletextpad=.4, fontsize=8)
        fig.subplots_adjust(top=.78, bottom=.25, left=.09, right=.99, wspace=.09)

    tiers = hardware_sources(metadata)
    gpu_tiers = [n for n in tiers if [n, 'gpu'] in metadata['configs']]
    if gpu_tiers:
        fig, axes = plt.subplots(1, len(gpu_tiers), figsize=(7.0, 2.65), sharey=True, squeeze=False)
        policies(axes[0], [('local', n, 'gpu', 'size') for n in gpu_tiers],
                 [f"{names['sources'][n]} to {names['gpu']}" for n in gpu_tiers], (.5, 1, 2, 5, 10, 20, 50, 100))
        save(fig, 'hw_gpu_e2e')
    clients = []
    if remote_metadata:
        clients = [c['host'] for c in remote_metadata['client_metadata']]
        remote_names = describe(remote_metadata)
        remote_tier = hardware_sources(remote_metadata)[0]
        fig, axes = plt.subplots(1, len(clients), figsize=(7.0, 2.65), sharey=True, squeeze=False)
        policies(axes[0], [(c, remote_tier, 'host', 'remote') for c in clients],
                 [f"{remote_names['sources'][remote_tier]} to client {c}" for c in clients],
                 (10, 20, 50, 100, 200))
        save(fig, 'hw_remote_e2e')
        if gpu_tiers:  # Compact four-panel form of the two figures above, on one shared axis.
            fig, axes = plt.subplots(1, len(clients) + len(gpu_tiers), figsize=(7.0, 2.25), sharey=True,
                                     squeeze=False)
            policies(axes[0], [(c, remote_tier, 'host', 'remote') for c in clients] +
                     [('local', n, 'gpu', 'size') for n in gpu_tiers],
                     [f"{remote_names['short'][remote_tier]} to {c}" for c in clients] +
                     [f"{names['short'][n]} to {names['gpu']}" for n in gpu_tiers],
                     (.5, 1, 2, 5, 10, 20, 50, 100, 200))
            for ax in axes[0]:
                ax.set_xticks(range(5), ('Fetch', 'Sum', 'Filter', 'Low ent.', 'High ent.'), rotation=30,
                              ha='right', fontsize=7.5)
            fig.subplots_adjust(top=.76, bottom=.3, left=.075, right=.995, wspace=.06)
            save(fig, 'hw_e2e')

    # Does the simulator's conclusion survive on real memory? Same payloads, same blocks.
    tier = tiers[0]
    panels = [('(a) Loopback', [('local', n, e) for n, e in (('simulator', 'host'), (tier, 'host'), (tier, 'gpu'))
                                if [n, e] in metadata['configs']], 'size')]
    if remote_metadata:
        panels.append(('(b) Remote clients', [(c, n, 'host') for c in clients for n in ('simulator', remote_tier)
                                              if n in remote_metadata['sources']], 'remote'))
    shades = ('#999999', '#0072B2', '#D55E00', '#CC79A7')
    fig, axes = plt.subplots(1, len(panels), figsize=(7.0, 2.3), sharey=True, squeeze=False)
    for ax, (title, platforms, suite) in zip(axes[0], panels):
        for j, (client, source, endpoint) in enumerate(platforms):
            values = np.asarray([index[(client, source, endpoint, suite, t, 1048576, 1, 4, 'compute')]
                                 ['paired_speedup'] for t in TASKS])
            consumer = names['gpu'] if endpoint == 'gpu' else ('CPU' if client == 'local' else client)
            ax.errorbar(np.arange(5) + (j - (len(platforms) - 1) / 2) * .18, values[:, 0],
                        yerr=[values[:, 0] - values[:, 1], values[:, 2] - values[:, 0]],
                        fmt=MARKERS[j], color=shades[j], markersize=4, capsize=2, linewidth=.85,
                        label=f"{KINDS[(remote_metadata or metadata)['sources'].get(source, metadata['sources'].get(source))['kind']][1]} source, {consumer}")
        ax.axhline(1, color='#777777', linestyle='--', linewidth=.8)
        log_axis(ax, (.1, .25, .5, 1, 2, 4))
        ax.set_ylim(.02, 6)
        ax.set_xticks(range(5), TITLES, rotation=22, ha='right')
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=7, loc='lower left', handletextpad=.3, borderaxespad=.2)
        ax.grid(axis='y', alpha=.2, linewidth=.5)
    axes[0][0].set_ylabel('Paired E2E speedup of\ncompute at tier over bulk')
    fig.subplots_adjust(top=.89, bottom=.29, left=.11, right=.99, wspace=.07)
    save(fig, 'hw_replication')

    # Artifact-only plot keeps the reuse sweep instead of selecting wins.
    endpoint = 'gpu' if gpu_tiers else 'host'
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7))
    for ax, task in zip(axes, ('sum', 'compressible')):
        for j, policy in enumerate(POLICIES):
            points = [index[('local', tier, endpoint, 'size' if reuse == 4 else 'reuse', task, 1048576, 1,
                             reuse, policy)]['pipeline_ns'][0] / 1e6 for reuse in (1, 4, 16)]
            ax.plot((1, 4, 16), points, marker=MARKERS[j], color=COLORS[j], label=LABELS[j],
                    markersize=4, linewidth=1)
        ax.set_xscale('log', base=2)
        ax.set_xticks((1, 4, 16), ('1', '4', '16'))
        ax.set_title(task.replace('compressible', 'Low entropy compression'))
        ax.set_xlabel('Reads per published version')
        ax.set_ylabel('E2E time (ms)')
        ax.grid(alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(top=.78, bottom=.22, left=.09, right=.99, wspace=.35)
    save(fig, 'hw_reuse')

    # Within-run intervals do not describe a shared machine on another occasion; show other runs.
    runs = {str(args.local): index}
    for path in args.earlier_runs:
        if path.is_dir():
            runs[str(path)] = summarize(load(path, False)[1])
        else:
            runs[str(path)] = {tuple(r.get(k, 'local') for k in (*CELL, 'policy')): r
                               for r in json.loads(path.read_text())}
    between = []
    for source, endpoint in metadata['configs']:
        for task in TASKS:
            for policy in POLICIES[1:]:
                key = ('local', source, endpoint, 'size', task, 1048576, 1, 4, policy)
                between.append({'source': source, 'endpoint': endpoint, 'task': task, 'policy': policy,
                                'paired_speedup_by_run': {name: run[key]['paired_speedup'] for name, run
                                                          in runs.items() if key in run}})
    (args.output / 'run_to_run.json').write_text(json.dumps(between, indent=2) + '\n')

    if args.probe:
        probe = json.loads(args.probe.read_text())
        # A complete tabular: \\input between booktabs rules is not expandable.
        lines = ['\\begin{tabular}{@{}llrrr@{}}', '\\toprule',
                 'Object & Tier & Cold read & Warm read & Cold write \\\\', '\\midrule']
        for size, label in (('65536', '64\\,KiB'), ('1048576', '1\\,MiB'), ('8388608', '8\\,MiB')):
            for row, tier_info in zip(probe['probe']['sizes'][size], probe['tiers']):
                cells = [f"{row[m][0] / 1e3:.1f}" for m in ('cold_read_ns', 'warm_read_ns', 'cold_write_ns')]
                lines.append(f"{label} & {KINDS[tier_info['kind']][0]} & " + ' & '.join(cells) + ' \\\\')
        lines += ['\\bottomrule', '\\end{tabular}']
        (args.output / 'tier_probe_table.tex').write_text('\n'.join(lines) + '\n')

    def measured_on(m):
        machine = m['machine']
        return {'cpu': machine['cpu_model'], 'machine': machine['machine'],
                'gpus': [f"{g['name']} (compute capability {g['compute_capability']})" for g in machine['gpus']],
                'sources': describe(m)['sources']}

    report = {
        'status': 'validated', 'campaigns': len(rows),
        'requests': sum(len(r['requests']) for r in rows),
        'local': {'campaigns': sum(1 for r in rows if r['client_host'] == 'local'),
                  'requests': sum(len(r['requests']) for r in rows if r['client_host'] == 'local'),
                  'measured_on': {**measured_on(metadata), 'profile': metadata['profile']['name']},
                  'input_sha256': metadata['campaigns_sha256'],
                  'ambient': {k: metadata.get(k) for k in ('load_average_start', 'load_average_end',
                                                           'other_gpu_tenants_start', 'other_gpu_tenants_end')}},
        'randomized_blocks_per_cell': metadata['repetitions'], 'outliers_excluded': 0,
        'ci': '95% percentile bootstrap of campaign medians; 10,000 resamples, seed 427',
        'speedup': 'median paired ratio within randomized repetition; publication and validation included',
        'figures': figures,
        'limitations': [
            'No NIC offload, DPU, or RDMA: tier kernels run on host CPU cores beside the memory',
            'The GPU consumer is on the tier host and reached over loopback TCP',
            'Objects were just published and are cache-resident at the executor; tier_probe reports cold access',
            'Synthetic data, not captured KV tensors or token-serving requests',
            'CPUs and the GPU were shared with other tenants; see run_to_run.json for other runs',
            'Not a GB200 measurement: see measured_on'],
        'analysis_source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    if remote_metadata:
        report['remote'] = {'campaigns': len(remote_rows),
                            'requests': sum(len(r['requests']) for r in remote_rows),
                            'measured_on': measured_on(remote_metadata), 'clients': clients,
                            'input_sha256': remote_metadata['campaigns_sha256']}
    (args.output / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
