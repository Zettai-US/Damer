"""Compare private serving arms using emitted tokens and matched client points."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path
from analyze_serving import analyze_point

p=argparse.ArgumentParser()
p.add_argument('root',type=Path)
a=p.parse_args()
root=a.root
sources={'stock':root/'raw/066-serving-stock-exact/spark-9773',
         'gpu':root/'raw/059-serving-gpu-finish/spark-9773',
         'capture_inspected_stock':root/'raw/054-serving-stock/spark-9773'}
points=[];inventory=[];nonces={};duplicates=[]
for arm,base in sources.items():
    for manifest in sorted(base.glob('client-*/bench-manifest.json')):
        path=manifest.parent
        config=json.loads(manifest.read_text())['parameters']
        rows=[json.loads(x) for x in (path/'raw.jsonl').read_text().splitlines()]
        for point in analyze_point(path,config['placement']):
            sample=[r for r in rows if r['concurrency']==point['concurrency']]
            events=[]
            for r in sample:
                events.extend([(r['started_unix_ns'],1),
                    (r['started_unix_ns']+r['end_to_end_ns'],-1)])
            live=0;peak=0
            for _,delta in sorted(events):live+=delta;peak=max(peak,live)
            point.update(arm=arm,raw_path=str((path/'raw.jsonl').relative_to(root)),
                         backend=config['backend'],observed_max_inflight=peak)
            point['admissible']=(point['complete'] and point['successful']==point['expected']
                and point['primary_usage_valid']==point['expected'] and point['failed']==0
                and peak==point['concurrency'])
            points.append(point)
        paths=[manifest,path/'raw.jsonl',*path.glob('point-*.json'),*path.glob('*warm*.jsonl')]
        for file in paths:
            inventory.append(dict(path=str(file.relative_to(root)),bytes=file.stat().st_size,
                sha256=hashlib.sha256(file.read_bytes()).hexdigest()))
            if file.suffix=='.jsonl':
                for line in file.read_text().splitlines():
                    row=json.loads(line)
                    if 'nonce' not in row:continue
                    if row['nonce'] in nonces:duplicates.append(dict(nonce=row['nonce'],first=nonces[row['nonce']],second=str(file.relative_to(root))))
                    nonces[row['nonce']]=str(file.relative_to(root))
index={}
for point in points:
    key=(point['arm'],point['placement'],point['input_target'],point['concurrency'])
    if key in index:raise ValueError(f'Duplicate client point: {key}')
    index[key]=point
metrics=['ttft_ms_median','tpot_ms_median','e2e_ms_median','output_tokens_per_second']
comparisons=[];excluded=[];calibration=[]
for point in points:
    if point['arm']!='gpu':continue
    key=(point['placement'],point['input_target'],point['concurrency'])
    for baseline,destination in [('stock',comparisons),('capture_inspected_stock',calibration)]:
        stock=index.get((baseline,*key))
        if stock is None or not stock['admissible'] or not point['admissible']:
            if baseline=='stock':excluded.append(dict(placement=key[0],input_target=key[1],concurrency=key[2],reason='matched complete valid points required'))
            continue
        record=dict(placement=key[0],input_target=key[1],concurrency=key[2],
            stock_requests=stock['successful'],gpu_requests=point['successful'])
        for metric in metrics:
            record['stock_'+metric]=stock[metric]
            record['gpu_'+metric]=point[metric]
            record['gpu_over_stock_'+metric]=point[metric]/stock[metric]
        destination.append(record)
if duplicates:raise ValueError('Repeated benchmark/warmup prefixes')
validation={}
for arm,base in sources.items():
    path=base/'validation-comparison.json'
    if path.exists():validation[arm]=json.loads(path.read_text())
counters={}
for directory in sorted((root/'raw/059-serving-gpu-finish').glob('*/finish-control')):
    host=directory.parent.name;counters[host]={}
    for file in directory.glob('worker-*.json'):
        for k,v in json.loads(file.read_text()).items():counters[host][k]=counters[host].get(k,0)+v
report=dict(points=points,comparisons=comparisons,excluded=excluded,
    capture_inspected_calibration=calibration,validation=validation,gpu_counters_by_host=counters,
    unique_benchmark_and_warmup_nonces=len(nonces),source_inventory=inventory,
    latency_ratio='GPU finish-control median divided by official stock median; below one is shorter',
    throughput_ratio='GPU finish-control output tokens/s divided by official stock; above one is higher',
    route='Private loopback HTTP client inside the serving container; queueing and streaming included',
    control_scope='Device EOS/cap/continuation decisions inside host-scheduled TP4 serving',
    tpot='(request-to-stream-end duration - TTFT) / (emitted completion_tokens - 1)',
    completion_count='Primary emitted/clipped completion_tokens; pre-clipping reasoning detail is diagnostic')
(root/'serving-finish-summary.json').write_text(json.dumps(report,indent=2)+'\n')
if comparisons:
    with (root/'serving-finish-summary.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(comparisons[0]));writer.writeheader();writer.writerows(comparisons)
print(json.dumps(dict(points=len(points),admissible=sum(x['admissible'] for x in points),
    primary_comparisons=len(comparisons),calibration_comparisons=len(calibration),
    measured_requests=sum(x['observed'] for x in points),nonces=len(nonces)),indent=2))
