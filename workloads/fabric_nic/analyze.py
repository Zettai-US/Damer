"""Validate paired campaigns; export inspectable aggregates and vector paper figures."""
import argparse
import csv
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

POLICIES = ('host', 'compute', 'nic_cache', 'host_cache')
LABELS = ('Bulk + host', 'Compute NIC', 'NIC result cache', 'Host result cache')
COLORS = ('#555555', '#0072B2', '#D55E00', '#009E73')
MARKERS = ('o', 's', '^', 'D')
TASKS = ('fetch', 'sum', 'filter', 'compressible', 'incompressible')
TITLES = ('Fetch', 'Sum', 'Filter', 'Low entropy', 'High entropy')


def interval(values):
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(427)
    medians = np.median(rng.choice(values, (10000, len(values))), axis=1)
    return [float(np.median(values)), *map(float, np.quantile(medians, [.025, .975]))]


def load(directory, local):
    metadata = json.loads((directory / 'metadata.json').read_text())
    raw = (directory / 'campaigns.jsonl').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == metadata['campaigns_sha256']
    rows = [json.loads(line) for line in raw.splitlines()]
    expected = (120 if local else 80) * metadata['repetitions']
    assert len(rows) == expected, (directory, len(rows), expected)
    seen = set()
    paired = defaultdict(list)
    for row in rows:
        row['client_host'] = 'loopback' if local else row['client_host']
        key = tuple(row[k] for k in ('client_host', 'suite', 'task', 'size', 'workers',
                                    'reuse', 'repetition'))
        identity = (*key, row['policy'])
        assert identity not in seen, identity
        seen.add(identity)
        assert row['result_valid'] and len(row['requests']) == row['reuse'] * row['workers']
        assert row['pipeline_ns'] >= row['retrieval_ns'] > 0
        assert row['pipeline_ns'] >= row['publication_ns'] > 0
        assert row['publication_wire_bytes'] == row['workers'] * (row['size'] + 186)
        for r in row['requests']:
            hit = row['policy'] == 'host_cache' and r['request'] > 0
            assert r['tx_bytes'] == (0 if hit else 105)
            assert r['rx_bytes'] == (0 if hit else 81 + r['output_bytes'])
            assert r['cache_hit'] == int(row['policy'] == 'nic_cache' and r['request'] > 0)
            assert r['host_cache_hit'] == int(hit)
            assert r['epoch'] == (0 if hit else row['epoch'])
        row['retrieval_bytes'] = sum(r['rx_bytes'] + r['tx_bytes'] for r in row['requests'])
        row['pipeline_bytes'] = row['publication_wire_bytes'] + row['retrieval_bytes']
        row['payload_bytes'] = sum(r['output_bytes'] for r in row['requests'])
        row['read_ns'] = sum(r['read_ns'] for r in row['requests'])
        row['kernel_ns'] = sum(r['kernel_ns'] for r in row['requests'])
        paired[key].append(row)
    for group in paired.values():
        assert sorted(r['policy'] for r in group) == sorted(POLICIES)
        assert len({tuple(r['input_sha256']) for r in group}) == 1
        assert len({r['plan_sha256'] for r in group}) == 1
        for w in range(group[0]['workers']):
            assert len({r['requests'][w * r['reuse']]['validated_sha256'] for r in group}) == 1
    positions = defaultdict(Counter)
    for row in rows:
        key = tuple(row[k] for k in ('client_host', 'suite', 'task', 'size', 'workers', 'reuse', 'policy'))
        positions[key][row['randomized_order']] += 1
    if 'Williams' in metadata.get('order', ''):
        for counts in positions.values():
            assert counts == Counter({i: metadata['repetitions'] // 4 for i in range(4)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--local', type=Path, required=True)
    parser.add_argument('--remote', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rows = load(args.local, True) + load(args.remote, False)
    fields = ('client_host', 'suite', 'task', 'size', 'workers', 'reuse', 'policy',
              'repetition', 'pipeline_ns', 'retrieval_ns', 'publication_ns',
              'pipeline_bytes', 'retrieval_bytes', 'payload_bytes', 'read_ns', 'kernel_ns')
    with (args.output / 'campaign_summary.csv').open('w') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: row[k] for k in fields} for row in rows)
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in fields[:7])
        groups[key].append(row)
    summaries = []
    index = {}
    for key, group in groups.items():
        group.sort(key=lambda r: r['repetition'])
        record = dict(zip(fields[:7], key))
        record['n'] = len(group)
        for metric in fields[8:]:
            record[metric] = interval([r[metric] for r in group])
        baseline = sorted(groups[(*key[:6], 'host')], key=lambda r: r['repetition'])
        record['paired_speedup'] = interval([a['pipeline_ns'] / b['pipeline_ns']
                                              for a, b in zip(baseline, group)])
        record['paired_byte_ratio'] = interval([b['pipeline_bytes'] / a['pipeline_bytes']
                                                for a, b in zip(baseline, group)])
        summaries.append(record)
        index[key] = record
    (args.output / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8.5,
                         'axes.titlesize': 9, 'axes.labelsize': 9,
                         'pdf.fonttype': 42, 'ps.fonttype': 42,
                         'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.pad_inches': .035})

    def save(fig, name):
        fig.savefig(args.output / (name + '.pdf'), bbox_inches='tight')
        fig.savefig(args.output / (name + '.svg'), bbox_inches='tight')
        fig.savefig(args.output / (name + '.png'), dpi=220, bbox_inches='tight')
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65), sharey=True)
    for ax, host, panel in zip(axes, ('banana', 'gpu01'), ('(a)', '(b)')):
        for j, policy in enumerate(POLICIES):
            records = [index[(host, 'remote', t, 1048576, 1, 4, policy)] for t in TASKS]
            values = np.asarray([r['pipeline_ns'] for r in records]) / 1e6
            ax.errorbar(np.arange(5) + (j - 1.5) * .17, values[:, 0],
                        yerr=[values[:, 0] - values[:, 1], values[:, 2] - values[:, 0]],
                        fmt=MARKERS[j], color=COLORS[j], markersize=4, capsize=2,
                        linewidth=.85, label=LABELS[j])
        ax.set_xticks(range(5), TITLES, rotation=22, ha='right')
        ax.set_title(f'{panel} Client: {host}')
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', alpha=.2, linewidth=.5)
    axes[0].set_ylabel('E2E transaction time (ms)')
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4,
               frameon=False, columnspacing=1.0, handletextpad=.4, fontsize=8)
    fig.subplots_adjust(top=.78, bottom=.25, left=.09, right=.99, wspace=.09)
    save(fig, 'nic_remote_e2e')

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.65))
    for j, policy in enumerate(POLICIES):
        records = [index[('banana', 'remote', t, 1048576, 1, 4, policy)] for t in TASKS]
        axes[0].bar(np.arange(5) + (j - 1.5) * .19,
                    [r['paired_byte_ratio'][0] for r in records], width=.18,
                    color=COLORS[j], label=LABELS[j], edgecolor='white', linewidth=.3,
                    hatch=('', '///', '..', '\\\\')[j])
    axes[0].set_xticks(range(5), TITLES, rotation=22, ha='right')
    axes[0].set_ylabel('Normalized TCP application bytes')
    axes[0].set_ylim(0, 1.12)
    axes[0].set_title('(a) Upload + four reads')
    for j, policy in enumerate(POLICIES[1:], 1):
        vals = [index[('loopback', 'size', t, 1048576, 1, 4, policy)]['paired_speedup']
                for t in TASKS]
        values = np.asarray(vals)
        axes[1].errorbar(np.arange(5) + (j - 2) * .20, values[:, 0],
                         yerr=[values[:, 0] - values[:, 1], values[:, 2] - values[:, 0]],
                         fmt=MARKERS[j], color=COLORS[j], markersize=4, capsize=2,
                         linewidth=.85)
    axes[1].axhline(1, color='#777777', linestyle='--', linewidth=.8)
    axes[1].set_ylabel('Paired E2E speedup')
    axes[1].set_xticks(range(5), TITLES, rotation=22, ha='right')
    axes[1].set_title('(b) Loopback execution')
    axes[1].set_ylim(bottom=0)
    for ax in axes:
        ax.grid(axis='y', alpha=.2, linewidth=.5)
        ax.set_axisbelow(True)
    combined = [(Patch(facecolor=COLORS[j], edgecolor='white', hatch=('', '///', '..', '\\\\')[j]),
                 Line2D([], [], marker=MARKERS[j], color=COLORS[j], linestyle='None', markersize=4))
                for j in range(4)]
    fig.legend(combined, LABELS, handler_map={tuple: HandlerTuple(ndivide=None, pad=.1)},
               loc='upper center', ncol=4, frameon=False, columnspacing=1.0,
               handletextpad=.4, handlelength=2.2, fontsize=8)
    fig.subplots_adjust(top=.78, bottom=.25, left=.09, right=.99, wspace=.42)
    save(fig, 'nic_bytes_loopback')

    # Artifact-only plots retain the other sweeps instead of selecting only wins.
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7))
    for ax, task in zip(axes, ('sum', 'compressible')):
        for j, policy in enumerate(POLICIES):
            points = []
            for reuse in (1, 4, 16):
                suite = 'size' if reuse == 4 else 'reuse'
                points.append(index[('loopback', suite, task, 1048576, 1, reuse, policy)]
                              ['pipeline_ns'][0] / 1e6)
            ax.plot((1, 4, 16), points, marker=MARKERS[j], color=COLORS[j],
                    label=LABELS[j], markersize=4, linewidth=1)
        ax.set_xscale('log', base=2)
        ax.set_xticks((1, 4, 16), ('1', '4', '16'))
        ax.set_title(task.replace('compressible', 'Low entropy compression'))
        ax.set_xlabel('Reads per published version')
        ax.set_ylabel('E2E time (ms)')
        ax.grid(alpha=.15)
    fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=4, frameon=False, fontsize=8)
    fig.subplots_adjust(top=.78, bottom=.22, left=.09, right=.99, wspace=.35)
    save(fig, 'nic_reuse')
    report = {'status': 'validated', 'campaigns': len(rows),
              'requests': sum(len(r['requests']) for r in rows),
              'randomized_blocks_per_cell': len(next(iter(groups.values()))), 'outliers_excluded': 0,
              'ci': '95% percentile bootstrap of campaign medians; 10,000 resamples, seed 427',
              'speedup': 'median paired ratio within randomized repetition; publication and validation included',
              'bytes': 'application protocol headers and payload; excludes TCP/IP framing and retransmissions',
              'limitations': ['Functional CPU/TCP execution, not measured hardware CXL NIC throughput',
                              'Synthetic data, not captured KV tensors or token-serving requests',
                              'Source/result caches use host RAM; no SSD or HBM pressure experiment',
                              'Remote clients run together; their results are not pooled across hosts']}
    report['analysis_source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    report['input_sha256'] = {str(p / 'campaigns.jsonl'): hashlib.sha256((p / 'campaigns.jsonl').read_bytes()).hexdigest()
                              for p in (args.local, args.remote)}
    (args.output / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
