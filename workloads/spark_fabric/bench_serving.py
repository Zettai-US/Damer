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
import subprocess
import time
import uuid
from urllib.parse import urlsplit


def request(args, prompt, concurrency, index):
    endpoint=urlsplit(args.url)
    connection=(http.client.HTTPSConnection if endpoint.scheme=='https' else http.client.HTTPConnection)(
        endpoint.hostname,endpoint.port,timeout=args.timeout)
    prefix=uuid.uuid4().hex
    prompt=f'Request nonce {prefix}.\n{prompt}'
    body=dict(model=args.served_name,messages=[dict(role='user',content=prompt)],
              max_tokens=args.output_tokens,temperature=0,seed=args.seed,stream=True,
              stream_options=dict(include_usage=True))
    row=dict(concurrency=concurrency,index=index,nonce=prefix,request=body,events=[],usage=None,valid=False,
             started_unix_ns=time.time_ns())
    start=time.monotonic_ns();first=None;last=None;done=False;finished=False;failed=False
    try:
        headers={'Content-Type':'application/json','Connection':'close'}
        key=os.environ.get(args.api_key_env)
        if key:
            headers['Authorization']='Bearer '+key
        target=endpoint.path or '/v1/chat/completions'
        if endpoint.query:
            target+='?'+endpoint.query
        connection.request('POST',target,body=json.dumps(body),headers=headers)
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
        row['finished_unix_ns']=time.time_ns()
        tokens=(row.get('usage') or {}).get('completion_tokens')
        reasoning=((row.get('usage') or {}).get('completion_tokens_details') or {}).get('reasoning_tokens')
        row['token_usage_consistent']=type(tokens) is int and tokens>0 and (reasoning is None or type(reasoning) is int and 0<=reasoning<=tokens)
        row['standard_tpot_ns']=(row['end_to_end_ns']-first)/(tokens-1) if row['token_usage_consistent'] and tokens>1 and first is not None and row.get('valid') else None
        row['output_tokens_per_second']=tokens*1e9/row['end_to_end_ns'] if row['token_usage_consistent'] and row.get('valid') else None
        row['decode_tokens_per_second']=1e9/row['tpot_ns'] if row['token_usage_consistent'] and row.get('tpot_ns',0) and row.get('valid') else None
        if not row['token_usage_consistent']:
            row['tpot_ns']=None
        connection.close()
    return row


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    base=os.environ.get('LITELLM_BASE_URL','').rstrip('/')
    parser.add_argument('--url',default=base+'/chat/completions' if base else None)
    parser.add_argument('--api-key-env',default='LITELLM_API_KEY',help='environment variable name; its value is never recorded')
    parser.add_argument('--served-name',required=True)
    parser.add_argument('--prompt-file',type=Path,required=True)
    parser.add_argument('--concurrency',required=True,help='comma-separated closed-loop client counts')
    parser.add_argument('--requests',type=int,required=True,help='requests at each concurrency')
    parser.add_argument('--output-tokens',type=int,required=True)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--warmup',type=int,default=1)
    parser.add_argument('--seed',type=int,default=0)
    parser.add_argument('--timeout',type=int,default=300)
    parser.add_argument('--placement',choices=('clean','isolated','partial','stress'),required=True)
    parser.add_argument('--backend',required=True)
    parser.add_argument('--input-tokens',type=int,help='approximate target for this prompt; actual prompt usage stays in every response')
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    levels=list(map(int,args.concurrency.split(',')))
    if not levels or min(levels)<1 or args.requests<max(levels) or args.output_tokens<2 or args.warmup<0:
        parser.error('invalid request counts or output length')
    if not args.url or urlsplit(args.url).scheme not in ('http','https'):
        parser.error('endpoint must use http or https')
    prompt=args.prompt_file.read_text()
    manifest=dict(parameters={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        concurrency=levels,prompt=prompt,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        source_commit=os.environ.get('SOURCE_COMMIT'),request_id=os.environ.get('REQ_ID'),host=os.environ.get('HOST'),
        load='closed-loop clients; each worker starts another request after its previous request completes',
        ttft='HTTP request start to first nonempty content or reasoning SSE delta at the client',
        tpot='first-to-last generation-delta interval / (server-reported completion tokens - 1)',
        standard_tpot='(end-to-end latency - TTFT) / (server-reported completion tokens - 1); token-normalized metrics require internally consistent usage',
        scope='Client and network timing; SSE chunk boundaries are not per-token device timestamps')
    manifest['client_sha256']=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if manifest['source_commit'] is None:
        revision=subprocess.run(['git','rev-parse','HEAD'],capture_output=True,text=True)
        manifest['source_commit']=revision.stdout.strip() if revision.returncode==0 else None
    manifest.update(connection='Fresh HTTP connection per request; unique nonce at prompt start defeats shared prefix caching',
                    authorization='Bearer credential read from the named environment variable; value omitted')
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
    point_intervals={}
    with (args.output/'raw.jsonl').open('x') as handle:
        for concurrency in levels:
            begin=time.monotonic_ns()
            with ThreadPoolExecutor(max_workers=concurrency) as pool:
                futures=[pool.submit(request,args,prompt,concurrency,i) for i in range(args.requests)]
                for future in as_completed(futures):
                    row=future.result();observations.append(row)
                    handle.write(json.dumps(row)+'\n');handle.flush()
            point_intervals[concurrency]=time.monotonic_ns()-begin
            with (args.output/f'point-{concurrency}.json').open('x') as checkpoint:
                json.dump(dict(concurrency=concurrency,wall_ns=point_intervals[concurrency],completed=len([r for r in observations if r['concurrency']==concurrency and r['valid']])),checkpoint);checkpoint.write('\n')
    summary=[]
    for concurrency in levels:
        rows=[r for r in observations if r['concurrency']==concurrency]
        valid=[r for r in rows if r['valid']]
        point=dict(concurrency=concurrency,completed=len(valid),failed=len(rows)-len(valid),token_usage_consistent=sum(r['token_usage_consistent'] for r in valid))
        known=[r['usage']['completion_tokens'] for r in valid if r['token_usage_consistent']]
        point.update(wall_ns=point_intervals[concurrency],
                     aggregate_output_tokens_per_second=sum(known)*1e9/point_intervals[concurrency] if len(known)==len(valid) and valid else None)
        for metric in ('ttft_ns','tpot_ns','standard_tpot_ns','end_to_end_ns','output_tokens_per_second','decode_tokens_per_second'):
            values=[r[metric] for r in valid if r.get(metric) is not None]
            point[metric]=dict(samples=len(values),median=statistics.median(values) if values else None,
                               minimum=min(values) if values else None,maximum=max(values) if values else None)
        for metric in ('prompt_tokens','completion_tokens'):
            values=[r['usage'][metric] for r in valid if type((r.get('usage') or {}).get(metric)) is int]
            point[metric]=dict(samples=len(values),median=statistics.median(values) if values else None,
                               minimum=min(values) if values else None,maximum=max(values) if values else None)
        summary.append(point)
    with (args.output/'summary.json').open('x') as handle:
        json.dump(summary,handle,indent=2);handle.write('\n')
    if not all(r['valid'] for r in observations):
        raise SystemExit('Some serving requests failed; raw responses retained')


if __name__=='__main__':
    main()
