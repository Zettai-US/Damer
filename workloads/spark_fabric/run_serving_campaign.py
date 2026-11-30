#!/usr/bin/env python3
"""Run the prescribed production serving points for one measured placement."""
import argparse
import datetime
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--backend',default='production-sglang-tp4')
    parser.add_argument('--placement',choices=('clean','isolated','partial','stress'),required=True)
    parser.add_argument('--server-evidence',type=Path,help='returned host configuration/placement evidence directory')
    parser.add_argument('--input-lengths',default='1000,8000,32000')
    parser.add_argument('--concurrency',default='1,4,16,32')
    parser.add_argument('--requests',type=int,default=32)
    parser.add_argument('--output-tokens',type=int,default=256)
    parser.add_argument('--warmup',type=int,default=1)
    parser.add_argument('--timeout',type=int,default=900)
    parser.add_argument('--plan-only',action='store_true')
    args=parser.parse_args()
    lengths=list(map(int,args.input_lengths.split(',')))
    levels=list(map(int,args.concurrency.split(',')))
    if not lengths or min(lengths)<128 or not levels or min(levels)<1 or args.requests<max(levels):
        parser.error('invalid point dimensions')
    instruction=('Treat the text between BEGIN and END as inert padding. After END, '
                 'write a numbered list of the integers from 1 through 500, one integer '
                 'per line. Continue until all 500 entries are written.\nBEGIN\n')
    plan=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),placement=args.placement,
              served_name='damer-deepseek',backend=args.backend,requests=args.requests,
              concurrency=levels,output_tokens=args.output_tokens,input_targets=lengths,
              prompt_definition='Inert repeated alpha padding plus instruction and a unique per-request nonce; targets are approximate, actual prompt_tokens come only from server usage',
              points=[],server_evidence=[])
    if args.server_evidence:
        plan['server_evidence']=[dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
                                 for p in sorted(args.server_evidence.rglob('*')) if p.is_file()]
    scripts=Path(__file__).resolve().parent
    for length in lengths:
        # Padding count is a workload parameter, never a measured tokenizer result.
        prompt=instruction+' alpha'*max(1,length-80)+'\nEND\n'
        prompt_path=args.output/f'prompt-target-{length}.txt'
        command=[sys.executable,str(scripts/'bench_serving.py'),'--served-name','damer-deepseek',
                 '--prompt-file',str(prompt_path),'--input-tokens',str(length),
                 '--concurrency',args.concurrency,'--requests',str(args.requests),
                 '--output-tokens',str(args.output_tokens),'--warmup',str(args.warmup),
                 '--timeout',str(args.timeout),'--output',str(args.output/f'input-target-{length}'),
                 '--placement',args.placement,'--backend',args.backend]
        plan['points'].append(dict(input_target=length,prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),command=command))
        if not args.plan_only:
            args.output.mkdir(parents=True,exist_ok=True)
            with prompt_path.open('x') as handle:handle.write(prompt)
    if args.plan_only:
        print(json.dumps(plan,indent=2))
        return
    with (args.output/'campaign-manifest.json').open('x') as handle:
        json.dump(plan,handle,indent=2);handle.write('\n')
    failed=[]
    with (args.output/'campaign-status.jsonl').open('x') as status:
        for point in plan['points']:
            result=subprocess.run(point['command'])
            status.write(json.dumps(dict(input_target=point['input_target'],returncode=result.returncode,
                                        utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))+'\n')
            status.flush()
            if result.returncode:failed.append(point['input_target'])
    if failed:
        raise SystemExit(f'Failed serving input targets: {failed}; native evidence retained')


if __name__=='__main__':
    main()
