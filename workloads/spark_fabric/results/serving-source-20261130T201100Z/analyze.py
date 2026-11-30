#!/usr/bin/env python3
"""Reproduce installed-package evidence and interrupted source-build inventory."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
hosts=[]
for directory in sorted(root.glob('spark-*')):
 if not directory.is_dir():continue
 data=json.loads((directory/'sglang-inspection.json').read_text())
 build=directory/'023-nccl-build'
 hosts.append(dict(host=directory.name,image=(directory/'inspected-image.txt').read_text().strip(),
                   image_id=(directory/'serving-identity.txt').read_text().strip(),
                   packages=data['packages'],source_excerpt_count=len(data['sources']),
                   live_production=(directory/'serving-container.txt').exists(),
                   successful_server_info=[x for x in data['server_info'] if 'data' in x],
                   nccl_files=[p.name for p in sorted(build.glob('*'))],
                   nccl_start=(build/'start.txt').read_text().strip() if (build/'start.txt').exists() else None,
                   nccl_completion=(build/'worker.status').read_text().strip() if (build/'worker.status').exists() else None))
files=[dict(path=str(p.relative_to(root)),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
       for p in sorted(root.rglob('*')) if p.is_file() and
       (p.relative_to(root).parts[0].startswith('spark-') or p.name in ('request.sh','done','request-026-not-run.sh','request-026-rejected.txt') or p.name.startswith('run-'))]
(root/'evidence-manifest.json').write_text(json.dumps(dict(request='025-sglang-source-inspect',source_commit='18dd3f4',hosts=hosts,files=files),indent=2)+'\n')
print(json.dumps(hosts,indent=2))
