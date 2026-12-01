#!/usr/bin/env bash
set -euo pipefail
case "${ARM:-}" in stock|stock-exact|gpu) ;;*)exit 2;;esac
docker exec -d -e ARM="$ARM" damer-serving-probe bash -c '
set +e
if [[ -f /out/long-clean.status || -f /out/client-clean-8000/bench-manifest.json ]];then exit 0;fi
mkdir -p /out/client-owners
if ! mkdir /out/client-owners/long-clean 2>/dev/null;then exit 0;fi
echo $$ > /out/client-owners/long-clean/pid
export LITELLM_API_KEY=$(cat /secret/api-key)
/opt/sglang/bin/python3 - <<"CLIENT"
import datetime,json,os,pathlib,subprocess
root=pathlib.Path("/out")
instruction="Treat the text between BEGIN and END as inert padding. After END, write a numbered list of the integers from 1 through 500, one integer per line. Continue until all 500 entries are written.\nBEGIN\n"
failed=[]
for length in [8000,32000]:
 prompt=root/f"prompt-target-{length}.txt"
 prompt.write_text(instruction+" alpha"*(length-80)+"\nEND\n")
 command=["/opt/sglang/bin/python3","/repo/workloads/spark_fabric/bench_serving.py","--url","http://127.0.0.1:8001/v1/chat/completions","--served-name","damer-deepseek","--prompt-file",str(prompt),"--input-tokens",str(length),"--concurrency","1,4,16,32","--requests","32","--output-tokens","256","--output",str(root/f"client-clean-{length}"),"--warmup","1","--seed","0","--placement","clean","--backend","private-"+os.environ["ARM"]+"-sglang-tp4"]
 with (root/f"client-clean-{length}.log").open("w") as out:run=subprocess.run(command,stdout=out,stderr=subprocess.STDOUT)
 with (root/"long-clean-status.jsonl").open("a") as out:out.write(json.dumps(dict(input_target=length,returncode=run.returncode,utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),command=command))+"\n")
 if run.returncode:failed.append(length);break
if failed:raise SystemExit(1)
CLIENT
printf "%s\n" "$?" > /out/long-clean.status
'
