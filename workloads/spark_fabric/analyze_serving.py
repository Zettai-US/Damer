#!/usr/bin/env python3
"""Recompute production streaming metrics from retained request records."""
import argparse
import csv
import json
from pathlib import Path
import statistics


def analyze(root):
    points=[]
    for placement in ('clean','partial','stress','isolated'):
        base=root/placement
        for manifest in sorted(base.glob('input-target-*/bench-manifest.json')):
            path=manifest.parent
            config=json.loads(manifest.read_text())['parameters']
            raw=path/'raw.jsonl'
            rows=[json.loads(line) for line in raw.read_text().splitlines()] if raw.exists() else []
            for concurrency in map(int,config['concurrency'].split(',')):
                samples=[r for r in rows if r['concurrency']==concurrency]
                valid=[r for r in samples if r['valid']]
                checkpoint=path/f'point-{concurrency}.json'
                wall=json.loads(checkpoint.read_text())['wall_ns'] if checkpoint.exists() else None
                point=dict(placement=placement,input_target=config['input_tokens'],concurrency=concurrency,
                           expected=int(config['requests']),observed=len(samples),successful=len(valid),
                           failed=len(samples)-len(valid),complete=wall is not None and len(samples)==int(config['requests']),
                           wall_ns=wall,primary_usage_valid=0,reasoning_detail_inconsistent=0)
                metrics={k:[] for k in ('ttft_ms','tpot_ms','delta_tpot_ms','e2e_ms','prompt_tokens','completion_tokens')}
                generated=0
                for row in valid:
                    metrics['ttft_ms'].append(row['ttft_ns']/1e6)
                    metrics['e2e_ms'].append(row['end_to_end_ns']/1e6)
                    usage=row.get('usage') or {}
                    prompt=usage.get('prompt_tokens');tokens=usage.get('completion_tokens')
                    primary=(type(prompt) is int and prompt>=0 and type(tokens) is int and
                             0<tokens<=row['request']['max_tokens'] and usage.get('total_tokens')==prompt+tokens)
                    detail=(usage.get('completion_tokens_details') or {}).get('reasoning_tokens')
                    point['reasoning_detail_inconsistent']+=int(type(tokens) is int and type(detail) is int and detail>tokens)
                    if not primary:
                        continue
                    point['primary_usage_valid']+=1
                    generated+=tokens
                    metrics['prompt_tokens'].append(prompt);metrics['completion_tokens'].append(tokens)
                    if tokens>1:
                        metrics['tpot_ms'].append((row['end_to_end_ns']-row['ttft_ns'])/(tokens-1)/1e6)
                        metrics['delta_tpot_ms'].append((row['last_generation_ns']-row['ttft_ns'])/(tokens-1)/1e6)
                point['output_tokens_per_second']=generated*1e9/wall if wall and point['complete'] and valid and point['primary_usage_valid']==len(valid) else None
                for key,values in metrics.items():
                    point[key+'_median']=statistics.median(values) if values else None
                    point[key+'_min']=min(values) if values else None
                    point[key+'_max']=max(values) if values else None
                points.append(point)
    return points


def plot(root, points):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    lengths=sorted({p['input_target'] for p in points})
    metrics=[('ttft_ms_median','TTFT (ms)'),('tpot_ms_median','TPOT (ms/token)'),
             ('e2e_ms_median','End-to-end (ms)'),('output_tokens_per_second','Output tokens/s')]
    fig,axes=plt.subplots(len(lengths),4,figsize=(12,2.6*len(lengths)),squeeze=False)
    for i,length in enumerate(lengths):
        for j,(metric,label) in enumerate(metrics):
            ax=axes[i,j]
            for placement in ('clean','partial','stress','isolated'):
                rows=sorted([p for p in points if p['input_target']==length and p['placement']==placement and p['complete'] and p[metric] is not None],key=lambda p:p['concurrency'])
                if rows:ax.plot([p['concurrency'] for p in rows],[p[metric] for p in rows],marker='o',label=placement)
            ax.set_xscale('log',base=2);ax.set_xticks([1,4,16,32],[1,4,16,32]);ax.set_yscale('log')
            ax.set_xlabel('Offered concurrency');ax.set_ylabel(label);ax.set_title(f'Input target {length:,}')
            ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(root/'serving-metrics.pdf');fig.savefig(root/'serving-metrics.png',dpi=160)
    plt.close(fig)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    points=analyze(args.root)
    summary=dict(points=points,
        completion_count='Primary completion_tokens; installed output_streamer reports clipped output_ids_through_stop length. See production source accounting report.',
        reasoning_detail='Retained as diagnostic only; its pre-clipping counter may exceed emitted completion count.',
        tpot='(request-to-stream-end duration - TTFT) / (completion_tokens - 1)',
        output_throughput='Successful primary completion tokens / whole-point wall time; failures remain in the wall interval.',
        scope='Client-visible latency including gateway, queueing and network; offered concurrency may exceed server admission.')
    (args.root/'serving-summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if points:
        with (args.root/'serving-summary.csv').open('w',newline='') as handle:
            writer=csv.DictWriter(handle,fieldnames=list(points[0]));writer.writeheader();writer.writerows(points)
    if points:
        plot(args.root,points)
    print(json.dumps(dict(points=len(points),complete=sum(p['complete'] for p in points),successful=sum(p['successful'] for p in points),failed=sum(p['failed'] for p in points),reasoning_detail_inconsistent=sum(p['reasoning_detail_inconsistent'] for p in points)),indent=2))


if __name__=='__main__':
    main()
