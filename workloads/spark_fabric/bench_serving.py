#!/usr/bin/env python3
"""Record client-observed streaming latency from a serving endpoint."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import http.client
import json
import os
from pathlib import Path
import statistics
import time
from urllib.parse import urlsplit


def request(args, prompt, concurrency, index):
    endpoint=urlsplit(args.url)
    connection=(http.client.HTTPSConnection if endpoint.scheme=='https' else http.client.HTTPConnection)(
        endpoint.hostname,endpoint.port,timeout=args.timeout)
    body=dict(model=args.served_name,messages=[dict(role='user',content=prompt)],
              max_tokens=args.output_tokens,temperature=0,seed=args.seed,stream=True,
              stream_options=dict(include_usage=True))
    row=dict(concurrency=concurrency,index=index,request=body,events=[],usage=None,valid=False)
    start=time.monotonic_ns();first=None;last=None;done=False;finished=False;failed=False
    try:
        connection.request('POST',endpoint.path or '/v1/chat/completions',body=json.dumps(body),
                           headers={'Content-Type':'application/json'})
        response=connection.getresponse();row['http_status']=response.status
        if response.status!=200:
            row['error_body']=response.read().decode('utf-8',errors='replace')
            return row
        data=[]
        while line:=response.readline():
            if line.strip():
                if line.startswith(b'data:'):
                    data.append(line[5:].strip())
                continue
            if not data:
                continue
            payload=b'\n'.join(data);data=[]
            elapsed=time.monotonic_ns()-start
            if payload==b'[DONE]':
                done=True
                break
            row['unparsed_event']=payload.decode('utf-8',errors='replace')
            event=json.loads(payload)
            row.pop('unparsed_event',None)
            if event.get('error'):
                failed=True
            row['events'].append(dict(elapsed_ns=elapsed,data=event))
            if event.get('usage'):
                row['usage']=event['usage']
            for choice in event.get('choices',[]):
                delta=choice.get('delta',{})
                if any(delta.get(k) for k in ('content','reasoning_content','reasoning')):
                    if first is None:
                        first=elapsed
                    last=elapsed
                if choice.get('finish_reason') is not None:
                    finished=True
                    if choice.get('finish_reason')=='error':
                        failed=True
        row.update(stream_done=done,finish_received=finished,ttft_ns=first,last_generation_ns=last,
                   tpot_ns=None,valid=done and finished and first is not None and not failed)
        tokens=(row.get('usage') or {}).get('completion_tokens')
        if type(tokens) is int and tokens>1 and first is not None:
            row['tpot_ns']=(last-first)/(tokens-1)
    except Exception as error:
        row['error']=repr(error)
    finally:
        row['end_to_end_ns']=time.monotonic_ns()-start
        connection.close()
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',required=True)
    parser.add_argument('--served-name',required=True)
    parser.add_argument('--prompt-file',type=Path,required=True)
    parser.add_argument('--concurrency',required=True,help='comma-separated closed-loop client counts')
    parser.add_argument('--requests',type=int,required=True,help='requests at each concurrency')
    parser.add_argument('--output-tokens',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--warmup',type=int,default=1)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--timeout',type=int,default=300)
    parser.add_argument('--placement',choices=('clean','isolated','stress'),required=True)
    parser.add_argument('--backend',required=True)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    levels=list(map(int,args.concurrency.split(',')))
    if not levels or min(levels)<1 or args.requests<max(levels) or args.output_tokens<2 or args.warmup<0:
        parser.error('invalid request counts or output length')
    if urlsplit(args.url).scheme not in ('http','https'):
        parser.error('endpoint must use http or https')
    prompt=args.prompt_file.read_text()
    manifest=dict(parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        concurrency=levels,prompt=prompt,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        source_commit=os.environ.get('SOURCE_COMMIT'),request_id=os.environ.get('REQ_ID'),host=os.environ.get('HOST'),
        load='closed-loop clients; each worker starts another request after its previous request completes',
        ttft='HTTP request start to first nonempty content or reasoning SSE delta at the client',
        tpot='first-to-last generation-delta interval / (server-reported completion tokens - 1); unavailable without usage',
        scope='Client and network timing; SSE chunk boundaries are not per-token device timestamps')
    if args.plan_only:
        print(json.dumps(manifest,indent=2))
        return
    args.output.mkdir(parents=True,exist_ok=True)
    with (args.output/'bench-manifest.json').open('x') as handle:
        json.dump(manifest,handle,indent=2);handle.write('\n')
    with (args.output/'warmup.jsonl').open('x') as handle:
        for index in range(args.warmup):
            row=request(args,prompt,1,index);handle.write(json.dumps(row)+'\n');handle.flush()
            if not row['valid']:
                raise RuntimeError('Warmup failed; evidence retained')
    observations=[]
    with (args.output/'raw.jsonl').open('x') as handle:
        for concurrency in levels:
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures=[pool.submit(request,args,prompt,concurrency,i) for i in range(args.requests)]
                for future in as_completed(futures):
                    row=future.result();observations.append(row)
                    handle.write(json.dumps(row)+'\n');handle.flush()
    summary=[]
    for concurrency in levels:
        rows=[r for r in observations if r['concurrency']==concurrency]
        valid=[r for r in rows if r['valid']]
        point=dict(concurrency=concurrency,completed=len(valid),failed=len(rows)-len(valid))
        for metric in ('ttft_ns','tpot_ns','end_to_end_ns'):
            values=[r[metric] for r in valid if r.get(metric) is not None]
            point[metric]=dict(samples=len(values),median=statistics.median(values) if values else None,
                               minimum=min(values) if values else None,maximum=max(values) if values else None)
        summary.append(point)
    with (args.output/'summary.json').open('x') as handle:
        json.dump(summary,handle,indent=2);handle.write('\n')
    if not all(r['valid'] for r in observations):
        raise SystemExit('Some serving requests failed; raw responses retained')


if __name__=='__main__':
    main()
