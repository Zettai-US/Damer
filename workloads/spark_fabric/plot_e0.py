#!/usr/bin/env python3
"""Plot medians and observed trial ranges from successful E0 JSONL only."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import statistics


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('directory', type=Path)
    args = ap.parse_args()
    rows, failed = [], []
    for path in args.directory.rglob('raw.jsonl'):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row.get('experiment') != 'e0':
                continue
            (rows if row.get('valid') else failed).append(row)
    summary = []
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['dag'], row['n'], row['tasks_per_submission'], row['mode']].append(row)
    for (dag, n, tasks, mode), points in sorted(grouped.items()):
        denom = lambda p: p['tasks_per_submission'] * p['repeats']
        item = dict(dag=dag, n=n, tasks_per_submission=tasks, mode=mode, trials=len(points))
        for metric in ('gpu_ms', 'process_cpu_ms', 'device_task_ns'):
            scale = .001 if metric == 'device_task_ns' else 1000
            values = [p[metric] * scale / denom(p) for p in points]
            item[metric] = dict(median=statistics.median(values), minimum=min(values), maximum=max(values))
        summary.append(item)
    (args.directory / 'e0-summary.json').write_text(json.dumps(dict(units={metric: 'us/task' for metric in ('gpu_ms', 'process_cpu_ms', 'device_task_ns')}, points=summary, failed=failed), indent=2) + '\n')
    if not rows:
        return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    sizes = sorted({r['n'] for r in rows})
    for metric, label in (('gpu_ms', 'CUDA event time'), ('process_cpu_ms', 'Process CPU time'),
                          ('device_task_ns', 'GPU global timer')):
        fig, axes = plt.subplots(2, len(sizes), figsize=(4 * len(sizes), 6), squeeze=False)
        for i, dag in enumerate(('static', 'dynamic')):
            for j, n in enumerate(sizes):
                ax = axes[i, j]
                for mode in ('host', 'graph', 'conditional', 'tail', 'persistent'):
                    points = sorted((p for p in summary if p['dag'] == dag and p['n'] == n and p['mode'] == mode),
                                    key=lambda p: p['tasks_per_submission'])
                    if not points:
                        continue
                    x = [p['tasks_per_submission'] for p in points]
                    y = [p[metric]['median'] for p in points]
                    ax.plot(x, y, marker='o', label=mode)
                    ax.fill_between(x, [p[metric]['minimum'] for p in points],
                                    [p[metric]['maximum'] for p in points], alpha=.12)
                ax.set(xscale='log', yscale='log', title=f'{dag}, {n:,} elements',
                       xlabel='Tasks per submission', ylabel=f'{label} (us/task)')
                ax.grid(alpha=.2)
        axes[0, 0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(args.directory / f'e0-{metric}.svg')
        fig.savefig(args.directory / f'e0-{metric}.png', dpi=180)
        plt.close(fig)


if __name__ == '__main__':
    main()
