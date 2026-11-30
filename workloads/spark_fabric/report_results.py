#!/usr/bin/env python3
"""Collect measured launch, expert-parallel and pipeline results for review."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import os
from pathlib import Path
import statistics


def load(directory, filename):
    return json.loads((directory / filename).read_text())


def ratio(left, right, metric):
    return left[metric]['p50'] / right[metric]['p50']


def comparisons(summary, batch_field, **filters):
    index = {(r['interference'], r['mode'], r[batch_field]): r for r in summary
             if all(r.get(k) == v for k, v in filters.items())}
    result = []
    for (placement, mode, batch), device in sorted(index.items()):
        host = index.get((placement, 'b1', batch))
        if mode != 'd' or not host:
            continue
        if host['source_requests'] != device['source_requests'] or host['source_commits'] != device['source_commits']:
            raise ValueError('B1/D comparison requires matching source requests and commits')
        result.append(dict(interference=placement, batch=batch, b1_samples=host['samples'], d_samples=device['samples'],
                           latency_ratio=ratio(host, device, 'latency_us'),
                           process_cpu_ratio=ratio(host, device, 'process_cpu_us_per_token'),
                           b1=host, d=device))
    return result


def source_inventory(directories):
    paths = set()
    for directory in directories:
        for name in ('raw.jsonl', 'manifest.json', '*.status.json', 'pending.jsonl', 'stress-placement.json',
                     'stress-status.json', 'done', 'rejected', '*rejected*', 'request.sh', 'run-*.log', 'coordinator-*.md'):
            paths.update(directory.rglob(name))
    return [dict(path=str(path), bytes=path.stat().st_size,
                 sha256=hashlib.sha256(path.read_bytes()).hexdigest()) for path in sorted(paths)]


def matched_steps(observations, batch_field):
    index = {}
    for row in observations:
        key = (row['request'], row['source_commit'], row['interference'], row['mode'], row[batch_field], row['trial'])
        if key in index:
            raise ValueError('Ambiguous matched-step observation')
        index[key] = row
    comparisons = []
    for key, device in sorted(index.items()):
        request, commit, placement, mode, batch, trial = key
        host = index.get((request, commit, placement, 'b1', batch, trial))
        if mode != 'd' or not host:
            continue
        comparisons.append(dict(request=request, source_commit=commit, interference=placement, batch=batch, trial=trial,
            b1_latency_us=host['latency_us'], d_latency_us=device['latency_us'],
            b1_over_d_latency=host['latency_us']/device['latency_us'],
            equal_logical_weight_bytes=host['aggregate_logical_weight_bytes']==device['aggregate_logical_weight_bytes'],
            b1_logical_weight_bytes=host['aggregate_logical_weight_bytes'],
            d_logical_weight_bytes=device['aggregate_logical_weight_bytes']))
    return comparisons


def plot_ranges(output, e1, e2, pyplot):
    fig, axes = pyplot.subplots(2, 4, figsize=(15, 6.8))
    panels = [(e1, 'batch', p, f'EP=2, {p}') for p in ('clean', 'isolated', 'stress')]
    panels.append((e2, 'batch_per_microbatch', 'clean', 'PP=4, same RC'))
    for column, (observations, batch_field, placement, title) in enumerate(panels):
        for row_index, (metric, ylabel) in enumerate((('latency_us', 'Latency (ms)'),
                                                     ('process_cpu_us_per_token', 'Process CPU (ms/token)'))):
            ax = axes[row_index, column]
            for mode, color in (('b1', 'tab:blue'), ('d', 'tab:orange')):
                groups = defaultdict(list)
                for point in observations:
                    if point['mode'] == mode and point['interference'] == placement:
                        groups[point[batch_field]].append(point[metric]/1000)
                batches = sorted(groups)
                medians = [statistics.median(groups[b]) for b in batches]
                errors = [[m-min(groups[b]) for b, m in zip(batches, medians)],
                          [max(groups[b])-m for b, m in zip(batches, medians)]]
                ax.errorbar(batches, medians, yerr=errors, color=color, label=mode.upper(),
                            marker='o', markersize=3, capsize=3, linewidth=1)
                for b in batches:
                    ax.scatter([b]*len(groups[b]), groups[b], color=color, s=9, alpha=.5)
            ax.set(xscale='log', yscale='log', title=title, ylabel=ylabel,
                   xlabel='Global tokens' if column < 3 else 'Tokens/microbatch (four in flight)')
            ax.grid(alpha=.2)
            ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / 'observed-ranges.svg', metadata={'Date': None})
    fig.savefig(output / 'observed-ranges.png', dpi=200)
    pyplot.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--e0', type=Path, required=True)
    ap.add_argument('--e1', type=Path, required=True, help='Combined cuBLAS clean/interference summary')
    ap.add_argument('--e2', type=Path, required=True, help='Final same-RC request only')
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    e0, e1, e2 = (load(args.e0, 'e0-summary.json'), load(args.e1, 'e1-summary.json'), load(args.e2, 'e2-summary.json'))
    ep = comparisons(e1['summary'], 'batch', gemm_backend='cublas-batched-bf16')
    pp = comparisons(e2['summary'], 'batch_per_microbatch', transport='rc')
    ep_observations = [r for r in e1['observations'] if r['gemm_backend'] == 'cublas-batched-bf16']
    pp_observations = [r for r in e2['observations'] if r['transport'] == 'rc']
    ep_steps = matched_steps(ep_observations, 'batch')
    pp_steps = matched_steps(pp_observations, 'batch_per_microbatch')
    directories = sorted(p for p in args.e0.parent.iterdir() if p.is_dir() and
                         any(p.name.startswith(prefix) for prefix in ('p0-', 'e0-', 'e1-', 'e1b-', 'e2-')))
    analysis_paths = [Path(__file__), *[Path(__file__).with_name(name) for name in
                     ('analysis_common.py', 'plot_e0.py', 'plot_e1.py', 'plot_e2.py')]]
    report = dict(e0_directory=str(args.e0), e1_directory=str(args.e1), e2_directory=str(args.e2),
                  e0_configurations=len(e0['points']), e0_trials=sum(r['trials'] for r in e0['points']),
                  e1_completed_pairs=len(e1['observations']), e1_partial_pairs=len(e1['partial_process_observations']),
                  e1_unpaired_records=len(e1['unpaired']), e2_complete_loops=len(e2['observations']),
                  e1_maximum_absolute_error=max(r['maximum_absolute_error'] for r in e1['observations']),
                  e2_maximum_absolute_error=max(r['maximum_absolute_error'] for r in e2['observations']),
                  e1_comparisons=ep, e2_comparisons=pp, evidence=source_inventory(directories),
                  e1_matched_steps=ep_steps, e2_matched_steps=pp_steps,
                  analysis_sources=[dict(path=str(Path('workloads/spark_fabric') / p.name),
                                         sha256=hashlib.sha256(p.read_bytes()).hexdigest()) for p in analysis_paths],
                  ratio_definition='Ratio of observed B1 p50 to D p50; above one means the D quantity is lower',
                  cpu_definition='Sum of per-process CPU clock intervals around local timed work; proxy included and also listed separately',
                  physical_wire_bytes=None)
    (args.output / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    with (args.output / 'matched-steps.csv').open('w', newline='') as output:
        columns = ['experiment', *ep_steps[0].keys()]
        writer = csv.DictWriter(output, fieldnames=columns, lineterminator='\n')
        writer.writeheader()
        for experiment, rows in (('e1', ep_steps), ('e2', pp_steps)):
            for row in rows:
                writer.writerow(dict(experiment=experiment, **row))
    text = ['# Measured Spark results, 2026-11-30', '',
            'P0 ended with host resets. E0 passed its launch contracts and sanitizer checks. E1/E1b established the synthetic expert-parallel paths, including host interference and retained failures. E2 completed a same-RC comparison after NCCL and Mesh baseline attempts failed. These results measure synthetic MoE work and control paths; they exclude attention, trained weights, full parameter residency and complete application decode.', '',
            f"Native evidence: [P0 observation]({os.path.relpath(args.e0.parent / 'p0-20261130T110938Z/coordinator-observation.md', args.output)}), [E0]({os.path.relpath(args.e0 / 'README.md', args.output)}), [E1/E1b]({os.path.relpath(args.e1 / 'README.md', args.output)}), [E2 same RC]({os.path.relpath(args.e2 / 'README.md', args.output)}).", '',
            '![Measured median latency and CPU ratios](primary-ratios.png)', '',
            'Ratios divide B1’s observed median by D’s observed median. Values above one mean D uses less time or CPU. Only completed valid cases enter the figure; lines connect measured batches.', '',
            '## Evidence and scope', '',
            '| Experiment | Completed measured coverage | Missing or failed coverage |',
            '|---|---|---|',
            '| P0 | No usable direct path; both hosts reset in request 003 | No successful CQ/payload result; exact reset instruction not isolated |',
            f"| E0 | {report['e0_trials']} trials / {report['e0_configurations']} configurations; static/dynamic, five paths | One-block integer tasks only |",
            '| E1 clean | B1/B2/D, global batches 1..256, five trials, 60 layers | Earlier reference failures retained; corrected large batches rerun |',
            '| E1b isolated proxy core | B1/B2/D, global batches 1..256, five trials | Twenty workers share CPUs 1..19; proxy uses CPU 0 |',
            '| E1b shared proxy core | B1 1..8; D 1..16; B2 1..32, five trials | B1 16/32 timed out; D32 not started; larger batches not requested |',
            '| E2 same RC | B1/D, per-microbatch batches 1..128, five trials; 80 complete loops / 320 valid stage records | No complete NCCL/Mesh/B2 baseline; no E2 interference result |', '',
            'All full E1 samples are paired within one request and must come from completed valid processes. E2 requires all four valid completed stages in the same request and uses only stage zero’s loop timer. Failed and partial runs remain in their original evidence directories. B2 is a static graph, capacity-padded baseline and is separated from the primary B1/D comparisons. B3, count-skipping static graphs and compiled descriptor-policy execution remain unmeasured.', '',
            '## E0: local launch control', '',
            'The following point uses a dynamic DAG, 256 elements and 256 tasks per submission. Units are microseconds per task. Graph replay uses generic kernels that read the device branch; conditional and tail launch choose explicit branch bodies. This does not isolate identical control overhead or reproduce expert arithmetic.', '',
            '| Path | CUDA event p50 (us/task) | Process CPU p50 (us/task) |',
            '|---|---:|---:|']
    for r in e0['points']:
        if (r['dag'], r['n'], r['tasks_per_submission']) == ('dynamic', 256, 256):
            text.append(f"| {r['mode']} | {r['gpu_ms']['median']:.6f} | {r['process_cpu_ms']['median']:.6f} |")
    text += ['', 'At this point graph replay is faster than conditional and tail launch. The measured result supplies no general speed advantage for those new paths.', '',
             '## E1: clean cuBLAS comparison', '',
             'Batch is global tokens per EP=2 step. B1 uses host-controlled NCCL; D uses GPU control and RC writes through a pinned descriptor proxy. Transport, allocation attributes and expert submission organization differ. The latency gap therefore cannot be attributed entirely to GPU scheduling.', '',
             '| Global batch | B1 p50 (ms) | D p50 (ms) | B1 / D latency | B1 process CPU (ms/token) | D process CPU (ms/token) | D proxy CPU (ms/token) |',
             '|---:|---:|---:|---:|---:|---:|---:|']
    for r in ep:
        if r['interference'] == 'clean':
            h, d = r['b1'], r['d']
            text.append(f"| {r['batch']} | {h['latency_us']['p50']/1000:.3f} | {d['latency_us']['p50']/1000:.3f} | {r['latency_ratio']:.3f} | {h['process_cpu_us_per_token']['p50']/1000:.3f} | {d['process_cpu_us_per_token']['p50']/1000:.3f} | {d['proxy_cpu_us_per_token']['p50']/1000:.3f} |")
    text += ['', 'D is faster at the smaller clean batches and slower at 128/256. Its descriptor proxy consumes substantial CPU throughout the timed interval; this is not CPU-free execution. Logical weight GB/s is executed BF16 matrix bytes divided by full-step time, not measured DRAM traffic. Submission counters cover selected explicit work kernel/graph calls; cuBLAS, route readbacks and communication counters are separate. No complete host API trace was collected. Timing, event, synchronization and library-internal calls are excluded from those submission counters.', '',
             '## E1b: interference', '',
             'Values below divide each interference p50 by that mode’s measured clean p50. Isolated placement excludes proxy CPU 0 from the twenty stress workers; shared placement uses all CPUs 0..19. Worker CPU is outside the measured decode process CPU. Missing values stay unavailable, including samples from timed-out processes.', '',
             '| Placement | Global batch | B1 / clean latency | D / clean latency | B1 / D latency |',
             '|---|---:|---:|---:|---:|']
    for r in ep:
        if r['interference'] != 'clean':
            h, d = r['b1'], r['d']
            text.append(f"| {r['interference']} | {r['batch']} | {h['interference_latency_ratio']:.3f} | {d['interference_latency_ratio']:.3f} | {r['latency_ratio']:.3f} |")
    text += ['', 'D16 under shared-core stress completed without a completed B1 counterpart and remains visible in the full E1 summary. B2 is also retained there. Shared-core B1 batch 1 records longer wall time and less process CPU than D; a smaller process CPU value alone does not imply faster service. No scheduler trace was collected to attribute that off-CPU interval. Five trials do not establish stable latency tails.', '',
             '## E2: physical-ring same-RC comparison', '',
             'The physical order is 9773 → d1d8 → 44d7 → d5fe → 9773. Each stage executes 15 MoE layers with four microbatches in flight. One loop completes four times the per-microbatch batch. Stage zero’s GPU globaltimer spans all four returns without cross-host clock subtraction. Feedback is normalized to RMS 1/256 from the second round, identically in every mode and reference.', '',
             'B1 is **host-driven, same transport**: four workers poll arrivals, launch actual-count work, synchronize and post RC writes. D uses device tail graphs, GPU-polled arrivals and one pinned descriptor proxy per host. Both use the same registered pinned-memory payload and RC post implementation. Expert submission organization also differs. CPU sums each stage’s local timed interval and includes arrival spinning; it excludes setup and reference validation.', '',
             '| Batch per microbatch | B1 loop p50 (ms) | D loop p50 (ms) | B1 / D latency | B1 process CPU (ms/token) | D process CPU (ms/token) | D proxy CPU (ms/token) |',
             '|---:|---:|---:|---:|---:|---:|---:|']
    for r in pp:
        h, d = r['b1'], r['d']
        text.append(f"| {r['batch']} | {h['latency_us']['p50']/1000:.3f} | {d['latency_us']['p50']/1000:.3f} | {r['latency_ratio']:.3f} | {h['process_cpu_us_per_token']['p50']/1000:.3f} | {d['process_cpu_us_per_token']['p50']/1000:.3f} | {d['proxy_cpu_us_per_token']['p50']/1000:.3f} |")
    text += ['', f"All 320 stage records passed the unchanged numerical reference tolerance; maximum absolute error was `{report['e2_maximum_absolute_error']:.12g}` and state errors were zero. Passing tolerance does not imply bitwise identity. The same-transport result shows modest latency gains and a larger reduction in measured process CPU. Both modes record the same RDMA payload lengths. Payload lengths include arrival flags and exclude protocol overhead. NIC snapshots include initialization and warmup; timed physical wire bytes remain unmeasured.", '',
             'Original host-driven NCCL B1 attempts failed before any complete four-stage comparison. The Mesh retry also supplied no complete validated baseline. Those failures remain separate evidence and cannot be treated as slow timings. Only request 017 supplies the B1/D ratios above; older D-only requests are not pooled into them.', '',
             '## Observed steps and variation', '',
             'Each full case records five successive steps with newly drawn routes, rather than five repetitions of an identical route. In E2 the first measured round uses the original input; later rounds use normalized feedback. Matching the trial index compares the same synthetic route/input sequence across modes. E1 and E2 run the modes in fixed B1, B2 when requested, D order within each batch; they do not randomize treatment order. No inference about statistical significance or thermal-order effects follows from these five steps.', '',
             '![Observed step ranges](observed-ranges.png)', '',
             'Dots show every completed step; lines show medians; bars show the observed minimum and maximum. Missing and timed-out cases contribute no points. The CSV retains the individual matched-step durations and request/commit provenance.', '',
             '| E2 batch/microbatch | Minimum matched B1/D latency | Maximum matched B1/D latency | Steps with lower D latency |',
             '|---:|---:|---:|---:|']
    for batch in sorted({r['batch'] for r in pp_steps}):
        values = [r['b1_over_d_latency'] for r in pp_steps if r['batch'] == batch]
        text.append(f'| {batch} | {min(values):.3f} | {max(values):.3f} | {sum(v>1 for v in values)}/{len(values)} |')
    text += ['', 'Some E2 matched-step ratios cross one despite the lower D median. The small median gaps should be read together with this variation. Every matched step has equal logical expert weight bytes between B1 and D; this count measures executed work, not physical memory traffic.', '',
             '## Provenance and reproduction', '',
             f"E0 source: `{args.e0}`. Combined E1 source: `{args.e1}`. E2 source: `{args.e2}`. `report.json` lists request and commit provenance for every comparison and SHA256 hashes of raw JSONL, manifests, case statuses, pending cases and stress placement/shutdown evidence. Raw files are never rewritten by this script.", '',
             f"The combined E1 summary includes {report['e1_completed_pairs']} completed paired observations, {report['e1_partial_pairs']} excluded partial pairs and {report['e1_unpaired_records']} unpaired records. Final E2 has {report['e2_complete_loops']} completed loops and no exclusions. See each result directory’s README for its source-specific failures and native manifests.", '',
             'The four-Spark window was released after request 017, before 13:47 UTC. No later Spark execution is part of this result. P0 is closed; no further GPU-visible NIC MMIO probe is run. E3 is excluded. The paper is unchanged.', '',
             '```sh',
             f'python3 workloads/spark_fabric/report_results.py --e0 {args.e0} --e1 {args.e1} --e2 {args.e2} --output {args.output}',
             '```', '']
    (args.output / 'README.md').write_text('\n'.join(text))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['svg.hashsalt'] = 'damer-spark-20261130'
    plot_ranges(args.output, ep_observations, pp_observations, plt)
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.4))
    for column, (rows, name, xlabel) in enumerate(((ep, 'EP=2', 'Global tokens per step'), (pp, 'PP=4, same RC', 'Tokens per microbatch (four in flight)'))):
        for axis, metric, title in ((axes[0, column], 'latency_ratio', 'B1 / D median latency'),
                                    (axes[1, column], 'process_cpu_ratio', 'B1 / D median process CPU')):
            for placement in ('clean', 'isolated', 'stress'):
                points = sorted((r for r in rows if r['interference'] == placement), key=lambda r: r['batch'])
                if points:
                    axis.plot([r['batch'] for r in points], [r[metric] for r in points], marker='o',
                              label={'stress': 'Shared proxy core', 'isolated': 'Isolated proxy core', 'clean': 'Clean'}[placement])
            axis.axhline(1, color='black', linewidth=.8, linestyle='--')
            axis.set(xscale='log', xlabel=xlabel, ylabel=title, title=name)
            if column == 0:
                axis.set_yscale('log')
            axis.grid(alpha=.2)
            axis.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output / 'primary-ratios.svg', metadata={'Date': None})
    fig.savefig(args.output / 'primary-ratios.png', dpi=200)
    plt.close(fig)
    print(json.dumps(dict(e0_trials=report['e0_trials'], e1_completed_pairs=report['e1_completed_pairs'],
                          e1_placements=dict(Counter(r['interference'] for r in e1['observations'])),
                          e2_complete_loops=report['e2_complete_loops'], evidence_files=len(report['evidence']))))


if __name__ == '__main__':
    main()
