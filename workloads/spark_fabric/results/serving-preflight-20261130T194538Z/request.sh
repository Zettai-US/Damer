#!/usr/bin/env bash
# hosts: spark-9773 spark-d1d8 spark-44d7 spark-d5fe
# commit: a5063be
# timeout-min: 5
# purpose: Inspect existing serving package support and collect weight progress without GPU access or source builds.
# window: none
set -euo pipefail
commit=a5063be
repo="$HOME/damer-exp"
test -d "$repo/.git"
cd "$repo"
# Fetch keeps the request revision available without changing a running job's checkout.
git fetch origin main
git cat-file -e "$commit^{commit}"
output="$repo/results/$REQ_ID/$HOST"
mkdir -p "$output"
case "$HOST" in
  spark-9773|spark-d5fe) docker_command=(docker);;
  spark-d1d8|spark-44d7) docker_command=(sudo -n docker);;
  *) exit 2;;
esac
name="damer-$REQ_ID"
trap '"${docker_command[@]}" rm -f "$name" >/dev/null 2>&1 || true' EXIT
"${docker_command[@]}" inspect damer-weights --format '{{.State.Status}}' > "$output/download-container.txt" 2>&1 || true
if [[ -d "$repo/results/018-weights-inventory/$HOST" ]]; then
  mkdir -p "$output/download-status"
  for file in "$repo/results/018-weights-inventory/$HOST/"*.json "$repo/results/018-weights-inventory/$HOST/"*.jsonl "$repo/results/018-weights-inventory/$HOST/worker.status" "$repo/results/018-weights-inventory/$HOST/worker.log"; do
    if [[ -f "$file" ]]; then cp "$file" "$output/download-status/"; fi
  done
fi
free -b > "$output/memory.txt"
df -B1 "$repo/models" > "$output/disk.txt"
"${docker_command[@]}" image inspect vllm-dsv41:overlay5 --format '{{.Id}}' > "$output/serving-image.txt"
"${docker_command[@]}" run --rm -i --name "$name" --memory 6g --cpus 2 --entrypoint python3 \
  -e CUDA_VISIBLE_DEVICES= -e HOST="$HOST" -e HOSTS="$HOSTS" -e RANK="$RANK" -e REQ_ID="$REQ_ID" -e SOURCE_COMMIT="$commit" \
  -v /usr/local/cuda-13.0:/usr/local/cuda:ro -v "$repo/models:/models:ro" \
  vllm-dsv41:overlay5 - > "$output/serving-support.json" <<'PY'
import importlib.util,importlib.metadata,json,pathlib,re,platform,hashlib
result={'platform':platform.machine(),'packages':{},'sources':[],'weights':[]}
for name in ['vllm','torch','transformers','flashinfer-python','ray','triton']:
 try:result['packages'][name]=importlib.metadata.version(name)
 except importlib.metadata.PackageNotFoundError:result['packages'][name]=None
spec=importlib.util.find_spec('vllm')
if spec:
 root=pathlib.Path(spec.origin).parent
 for pattern in ['model_executor/models/qwen3_5*.py','model_executor/layers/quantization/modelopt*.py','model_executor/layers/fused_moe/*nvfp4*.py','model_executor/layers/fused_moe/*marlin*.py']:
  for file in root.glob(pattern):
   text=file.read_text()
   result['sources'].append({'path':str(file.relative_to(root)),'sha256':hashlib.sha256(file.read_bytes()).hexdigest(),'classes':re.findall(r'^class (\w+)',text,re.M),'nvfp4':'nvfp4' in text.lower(),'sm121':'121' in text})
for directory in pathlib.Path('/models').iterdir():
 if directory.is_dir():
  result['weights'].append({'directory':directory.name,'files':len(list(directory.rglob('*'))),'bytes':sum(p.stat().st_size for p in directory.rglob('*') if p.is_file()),'index_present':(directory/'model.safetensors.index.json').exists()})
print(json.dumps(result,indent=2))
PY
