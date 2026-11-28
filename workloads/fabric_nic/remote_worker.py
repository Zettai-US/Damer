"""Persistent remote client; stdout is one JSON record per command."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import zlib
from benchmark import run_campaign, sha_file
from plan_adapter import make_plan

root = Path(__file__).resolve().parents[2]
library = root / 'libcxl_nic_kernels.so'
print(json.dumps({'host': platform.node(), 'python': platform.python_version(),
                  'cpu': subprocess.check_output(['lscpu'], universal_newlines=True),
                  'affinity': sorted(os.sched_getaffinity(0)), 'zlib': zlib.ZLIB_RUNTIME_VERSION,
                  'library_sha256': sha_file(library)}), flush=True)
for line in sys.stdin:
    job = json.loads(line)
    case = job['case']
    plans = {(case[0], case[1]): make_plan(case[0], case[1])[1]}
    row = run_campaign(job['server'], job['port'], library, case, job['policy'],
                       job['repetition'], job['order'], job['epoch'], plans, job['base_slot'])
    row['client_host'] = platform.node()
    print(json.dumps(row), flush=True)
