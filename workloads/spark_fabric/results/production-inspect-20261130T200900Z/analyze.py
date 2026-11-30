#!/usr/bin/env python3
"""Inventory readiness snapshots without inferring successful serving."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parent
hosts={h.name:dict(ready=(h/'sglang-inspection.json').exists(),
                 containers=(h/'containers.txt').read_text().splitlines(),
                 note=(h/'not-ready.txt').read_text() if (h/'not-ready.txt').exists() else None)
       for h in sorted(root.glob('spark-*')) if h.is_dir()}
files=[dict(path=str(p.relative_to(root)),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
       for p in sorted(root.rglob('*')) if p.is_file() and
       (p.relative_to(root).parts[0].startswith('spark-') or p.name in ('request.sh','done') or p.name.startswith('run-'))]
(root/'evidence-manifest.json').write_text(json.dumps(dict(request='024-sglang-inspect',source_commit='e03b2e8',hosts=hosts,files=files),indent=2)+'\n')
print(json.dumps(hosts))
