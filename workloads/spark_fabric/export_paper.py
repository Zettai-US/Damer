#!/usr/bin/env python3
"""Export archived Spark and production serving measurements for the paper."""
import argparse
import hashlib
import json
from pathlib import Path


def table(path, columns, header, rows, caption, label, font="small"):
    path.write_text('\n'.join([
        r'\begin{table}[t]', r'\centering' + chr(92) + font,
        r'\setlength{\tabcolsep}{3pt}',
        r'\begin{tabular}{' + columns + '}', r'\toprule',
        header + r' \\', r'\midrule',
        *(' & '.join(row) + r' \\' for row in rows),
        r'\bottomrule', r'\end{tabular}',
        r'\caption{' + caption + '}', r'\label{' + label + '}',
        r'\end{table}', '']))


def export(source, e0_source, output, extension_source=None, finish_source=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    output.mkdir(parents=True, exist_ok=True)
    report = json.loads(source.read_text())
    e0 = json.loads(e0_source.read_text())
    points = [p for p in e0['points'] if p['dag'] == 'dynamic'
              and p['n'] == 256 and p['tasks_per_submission'] == 256]
    assert len(points) == 5 and all(p['trials'] == 5 for p in points)
    table(output / 'spark_e0_table.tex', 'lrr',
          r'Path & Event ($\mu$s/task) & CPU ($\mu$s/task)',
          [[p['mode'], f"{p['gpu_ms']['median']:.3f}",
            f"{p['process_cpu_ms']['median']:.3f}"] for p in points],
          'E0 dynamic integer tasks: 256 elements and 256 tasks per submission; '
          'five trials. Event and process CPU medians use separate clocks.', 'tab:spark-e0')
    clean = [p for p in report['e1_comparisons'] if p['interference'] == 'clean']
    table(output / 'spark_e1_table.tex', 'rrrrrr',
          r'Batch & B1 ms & D ms & B1/D & D CPU$^a$ & Proxy$^a$',
          [[str(p['batch']), f"{p['b1']['latency_us']['p50']/1000:.3f}",
            f"{p['d']['latency_us']['p50']/1000:.3f}", f"{p['latency_ratio']:.3f}",
            f"{p['d']['process_cpu_us_per_token']['p50']/1000:.2f}",
            f"{p['d']['proxy_cpu_us_per_token']['p50']/1000:.2f}"] for p in clean],
          r'E1 clean EP=2, 60 layers; five steps per case. $^a$Aggregate ms/token '
          'across both ranks; proxy CPU is included in process CPU. B1 uses NCCL; D uses RC.',
          'tab:spark-e1')
    if extension_source:
        extension=json.loads(extension_source.read_text())
        rows=[]
        original=report['e2_comparisons']
        rows.append(['Clean','1--128',str(report['e2_complete_loops']),
            f"{min(p['latency_ratio'] for p in original):.3f}--{max(p['latency_ratio'] for p in original):.3f}",
            f"{min(p['process_cpu_ratio'] for p in original):.2f}--{max(p['process_cpu_ratio'] for p in original):.2f}"])
        index={(p['interference'],p['mode'],p['batch_per_microbatch']):p for p in extension['summary']}
        for placement,label in [('clean','Clean'),('isolated','CPUs 1--19'),('stress','CPUs 0--19')]:
            pairs=[p for p in extension['primary_comparisons'] if p['interference']==placement]
            cpu=[index[(placement,'b1',p['batch_per_microbatch'])]['process_cpu_us_per_token']['p50']/index[(placement,'d',p['batch_per_microbatch'])]['process_cpu_us_per_token']['p50'] for p in pairs]
            loops=sum(p['interference']==placement for p in extension['observations'])
            rows.append([label,'/'.join(str(p['batch_per_microbatch']) for p in pairs),str(loops),
                f"{min(p['b1_over_d_latency_p50'] for p in pairs):.3f}--{max(p['b1_over_d_latency_p50'] for p in pairs):.3f}",
                f"{min(cpu):.2f}--{max(cpu):.2f}"])
        table(output/'spark_e2_table.tex','llrrr',r'Placement & Batches & Loops & B1/D time & B1/D CPU',rows,
            'Four-stage same-RC pipeline, four microbatches; five trials per mode/batch. '
            'The clean campaigns cover eight and four batches. Stressed cases use twenty workers per host. '
            'Ratios span cell medians; process CPU includes forwarding.', 'tab:spark-e2')
    else:
        table(output / 'spark_e2_table.tex', 'rrrrrr',
              r'Batch & B1 ms & D ms & B1/D & CPU ratio & D proxy$^a$',
              [[str(p['batch']), f"{p['b1']['latency_us']['p50']/1000:.3f}",
                f"{p['d']['latency_us']['p50']/1000:.3f}", f"{p['latency_ratio']:.3f}",
                f"{p['process_cpu_ratio']:.2f}",
                f"{p['d']['proxy_cpu_us_per_token']['p50']/1000:.2f}"]
               for p in report['e2_comparisons']],
              r'E2 same-RC, four stages and four microbatches; batch is per microbatch. '
              r'CPU ratio is B1/D. $^a$Aggregate ms/token across four stages, included in process CPU.',
              'tab:spark-e2')
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'ps.fonttype': 42})
    fig, axes = plt.subplots(1, 3, figsize=(7, 2.0), sharey=False)
    for ax, placement, title in zip(axes[:2], ['isolated', 'stress'],
                                     ['E1: isolated core', 'E1: shared core']):
        group = [p for p in report['e1_comparisons'] if p['interference'] == placement]
        for mode, marker in [('b1', 'o'), ('d', 's')]:
            xs, ys = [], []
            for p in group:
                reference = next(q for q in clean if q['batch'] == p['batch'])
                xs.append(p['batch'])
                ys.append(p[mode]['latency_us']['p50'] / reference[mode]['latency_us']['p50'])
            ax.plot(xs, ys, marker=marker, markersize=3, label=mode.upper())
        ax.set_ylabel('Stress / clean median')
        ax.set_title(title)
        ax.set_xlabel('Global tokens')
        ax.set_xscale('log', base=2)
        ax.axhline(1, color='grey', linewidth=.6, linestyle=':')
        ax.legend(frameon=False, fontsize=8)
    if finish_source:
        ax=axes[2]
        comparison=json.loads(finish_source.read_text())['comparisons']
        for placement,label in [('clean','Clean'),('partial','CPUs 10--19'),('stress','CPUs 0--19')]:
            points=sorted((p for p in comparison if p['placement']==placement and p['input_target']==1000),key=lambda p:p['concurrency'])
            assert [p['concurrency'] for p in points]==[1,4,16,32]
            ax.plot([p['concurrency'] for p in points],[p['gpu_over_stock_tpot_ms_median'] for p in points],marker='o',markersize=3,label=label)
        ax.axhline(1,color='grey',linewidth=.6,linestyle=':')
        ax.set_xscale('log',base=2);ax.set_xticks([1,4,16,32],[1,4,16,32])
        rows=[]
        for length in [1000,8000,32000]:
            cells=[p for p in comparison if p['input_target']==length]
            row=[f'{length//1000}k',str(len(cells))]
            for metric in ['ttft_ms_median','tpot_ms_median','e2e_ms_median','output_tokens_per_second']:
                values=[p['gpu_over_stock_'+metric] for p in cells]
                row.append(f'{min(values):.3f}--{max(values):.3f}')
            rows.append(row)
        table(output/'serving_finish_table.tex','lrrrrr',r'Input & Cells & TTFT & TPOT & E2E & Tok./s',rows,
            'Private TP4 serving: GPU finish-control / official stock ratios, spanning cell medians for latency and whole-point output rates. '
            '1k covers three CPU placements; 8k/32k cover clean execution. Each cell has 32 requests per arm; output cap 256.', 'tab:serving-finish', font='footnotesize')
        ax.set_title('DeepSeek finish control');ax.set_ylabel('GPU / stock TPOT')
        ax.set_xlabel('Offered concurrency');ax.legend(frameon=False,fontsize=7)
    else:
        ax = axes[2]
        for p in report['e2_comparisons']:
            steps = [s['b1_over_d_latency'] for s in report['e2_matched_steps']
                     if s['batch'] == p['batch']]
            assert len(steps) == 5
            ax.scatter([p['batch']]*5, steps, s=9, color='black', alpha=.55)
        ax.plot([p['batch'] for p in report['e2_comparisons']],
                [p['latency_ratio'] for p in report['e2_comparisons']],
                color='black', linewidth=.7, label='Ratio of medians')
        ax.axhline(1, color='grey', linewidth=.6, linestyle=':')
        ax.set_xscale('log', base=2)
        ax.set_title('E2: same RC')
        ax.set_ylabel('B1 / D loop time')
        ax.set_xlabel('Tokens / microbatch')
    fig.tight_layout(pad=.2, w_pad=.8)
    fig.savefig(output / 'spark_control.pdf', metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(output / 'spark_control.png', dpi=220)
    plt.close(fig)
    manifest = dict(inputs=[dict(path=str(p), sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                            for p in [source, e0_source, Path(__file__), *([extension_source] if extension_source else []), *([finish_source] if finish_source else [])]],
                    scope='Archived completed observations; exported figures and tables perform no execution.',
                    excluded='Failed, partial, unpaired and unavailable comparisons.',
                    e0_trials=report['e0_trials'], e1_completed_pairs=report['e1_completed_pairs'],
                    e2_complete_loops=report['e2_complete_loops'] + (len(extension['observations']) if extension_source else 0))
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


def export_serving(source, output):
    points=json.loads(source.read_text())['points']
    lookup={(p['placement'],p['input_target'],p['concurrency']):p for p in points}
    keys=sorted({(p['input_target'],p['concurrency']) for p in points})
    assert len(keys)==12 and len(points)==36
    assert all(p['complete'] and p['successful']==32 and p['primary_usage_valid']==32 for p in points)
    lines=[r'\begin{table*}[t]',r'\centering\small',r'\setlength{\tabcolsep}{3pt}',
           r'\begin{tabular}{rrrrrrrrrrrrrr}',r'\toprule',
           r'Input & C & \multicolumn{3}{c}{TTFT (s)} & \multicolumn{3}{c}{TPOT (ms)} & \multicolumn{3}{c}{End-to-end (s)} & \multicolumn{3}{c}{Output tokens/s} \\',
           r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(lr){9-11}\cmidrule(lr){12-14}',
           r' & & Clean & 10--19 & 0--19 & Clean & 10--19 & 0--19 & Clean & 10--19 & 0--19 & Clean & 10--19 & 0--19 \\',r'\midrule']
    for length,concurrency in keys:
        row=[f'{length//1000}k',str(concurrency)]
        for metric,scale,digits in [('ttft_ms_median',1000,3),('tpot_ms_median',1,2),('e2e_ms_median',1000,3),('output_tokens_per_second',1,1)]:
            for placement in ('clean','partial','stress'):
                row.append(f"{lookup[(placement,length,concurrency)][metric]/scale:.{digits}f}")
        lines.append(' & '.join(row)+r' \\')
    lines.extend([r'\bottomrule',r'\end{tabular}',
        r'\caption{DeepSeek-V4.1-Flash serving on four Sparks. Columns 10--19 and 0--19 give the stress-worker CPU masks on every host; both use 20 workers. C is offered concurrency; admission is 16. Latencies are client medians and output throughput spans all 32 requests at each point. Input labels are approximate targets.}',
        r'\label{tab:serving}',r'\end{table*}',''])
    output.mkdir(parents=True,exist_ok=True)
    (output/'serving_table.tex').write_text('\n'.join(lines))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path('workloads/spark_fabric/results/summary-20261130T134100Z/report.json'))
    parser.add_argument('--e0', type=Path, default=Path('workloads/spark_fabric/results/e0-20261130T111451Z/e0-summary.json'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--serving-source',type=Path,help='Export the completed production serving matrix')
    parser.add_argument('--e2-extension-source',type=Path)
    parser.add_argument('--finish-source',type=Path)
    args = parser.parse_args()
    if args.serving_source:
        export_serving(args.serving_source,args.output)
    else:
        export(args.source, args.e0, args.output, args.e2_extension_source, args.finish_source)
