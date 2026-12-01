#!/usr/bin/env bash
set -euo pipefail
repo="$HOME/damer-exp"
cd "$repo"
git diff --quiet
git diff --cached --quiet
git fetch origin main
git checkout --detach b53adc6
docker exec -d damer-serving-probe bash -c '
set +e
/opt/sglang/bin/python3 /repo/workloads/spark_fabric/validate_serving_finish.py --output /out/validation > /out/validation-driver.log 2>&1
rc=$?
echo "$rc" > /out/validation.status
if [[ "$rc" != 0 ]];then exit "$rc";fi
/opt/sglang/bin/python3 - <<"VALIDATE"
import json,pathlib
root=pathlib.Path("/out")
a=[json.loads(x) for x in pathlib.Path("/repo/results/054-serving-stock/spark-9773/validation-3/responses.jsonl").read_text().splitlines()]
b=[json.loads(x) for x in (root/"validation/responses.jsonl").read_text().splitlines()]
def records(rows):
 return {r["case"]:dict(request=r["request"],status=r.get("status"),ids=r.get("response",{}).get("output_ids"),finish=r.get("response",{}).get("meta_info",{}).get("finish_reason")) for r in rows}
left,right=records(a),records(b)
result=dict(cases=len(left),exact_match=left==right,case_matches={k:left[k]==right.get(k) for k in left})
counters={}
for p in (root/"finish-control").glob("worker-*.json"):
 for k,v in json.loads(p.read_text()).items():counters[k]=counters.get(k,0)+v
result["counters"]=counters
result["engaged"]=all(counters.get(k,0)>0 for k in ["gpu_continue","gpu_eos","gpu_length"]) and counters.get("count_mismatch",0)==0
json.dump(result,(root/"validation-comparison.json").open("w"),indent=2)
assert result["exact_match"] and result["engaged"],result
VALIDATE
proof=$?
echo "$proof" > /out/validation-comparison.status
if [[ "$proof" != 0 ]];then exit "$proof";fi
export LITELLM_API_KEY=$(cat /secret/api-key)
/opt/sglang/bin/python3 - <<"PY"
import json,pathlib,urllib.request
key=pathlib.Path("/secret/api-key").read_text().strip()
req=urllib.request.Request("http://127.0.0.1:8001/get_server_info",headers={"Authorization":"Bearer "+key})
with urllib.request.urlopen(req,timeout=30) as r:data=json.load(r)
pathlib.Path("/out/server-info.json").write_text(json.dumps(data,indent=2).replace(key,"REDACTED")+"\n")
prompt="Treat the text between BEGIN and END as inert padding. After END, write a numbered list of the integers from 1 through 500, one integer per line. Continue until all 500 entries are written.\nBEGIN\n"+" alpha"*920+"\nEND\n"
pathlib.Path("/out/prompt-target-1000.txt").write_text(prompt)
PY
/opt/sglang/bin/python3 /repo/workloads/spark_fabric/bench_serving.py --url http://127.0.0.1:8001/v1/chat/completions --served-name damer-deepseek --prompt-file /out/prompt-target-1000.txt --input-tokens 1000 --concurrency 1,4,16,32 --requests 32 --output-tokens 256 --output /out/client-clean --warmup 1 --seed 0 --placement clean --backend private-gpu-finish-sglang-tp4 > /out/client-clean.log 2>&1
echo "$?" > /out/client-clean.status
'
