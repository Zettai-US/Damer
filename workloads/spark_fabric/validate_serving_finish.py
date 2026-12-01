"""Record deterministic real-serving token and finish outputs for a matched check."""
import argparse
import json
from pathlib import Path
import time
import urllib.request

p=argparse.ArgumentParser()
p.add_argument('--output',type=Path,required=True)
p.add_argument('--url',default='http://127.0.0.1:8001')
p.add_argument('--key-file',type=Path,default=Path('/secret/api-key'))
a=p.parse_args()
a.output.mkdir(parents=True,exist_ok=True)
key=a.key_file.read_text().strip()
headers={'Authorization':'Bearer '+key,'Content-Type':'application/json'}
for attempt in range(1200):
    try:
        with urllib.request.urlopen(urllib.request.Request(a.url+'/health',headers=headers),timeout=2) as r:
            if r.status==200:break
    except Exception:
        time.sleep(1)
else:
    raise SystemExit('Private server readiness timeout')
failures=0
config=json.loads(Path('/models/DeepSeek-V4.1-Flash/config.json').read_text())
eos=config['eos_token_id']
if isinstance(eos,list):eos=eos[0]
cases=[(f'cap-{cap}',dict(temperature=0,max_new_tokens=cap,sampling_seed=0)) for cap in [1,5,6,7,255,256]]
for cap in [3,7]:
    cases.append((f'forced-eos-{cap}',dict(temperature=0,max_new_tokens=cap,sampling_seed=0,min_new_tokens=2,logit_bias={str(eos):100.0})))
with (a.output/'responses.jsonl').open('x') as out:
    for case,params in cases:
        cap=params['max_new_tokens']
        request=dict(text='Give a concise explanation of why the sky looks blue.',
                     sampling_params=params,
                     return_logprob=True,logprob_start_len=-1,return_text_in_logprobs=False,stream=False)
        row=dict(case=case,cap=cap,request=request)
        try:
            req=urllib.request.Request(a.url+'/generate',data=json.dumps(request).encode(),headers=headers)
            with urllib.request.urlopen(req,timeout=300) as r:row.update(status=r.status,response=json.load(r))
        except Exception as error:
            row['error']=str(error)
            failures+=1
        out.write(json.dumps(row)+'\n');out.flush()

if failures:
    raise SystemExit(f'{failures} deterministic validation requests failed')
