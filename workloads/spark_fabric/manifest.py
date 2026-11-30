#!/usr/bin/env python3
"""Record the exact container, checkout, CUDA runtime and network inventory."""
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time


def capture(command):
    p = subprocess.run(command, text=True, capture_output=True)
    return dict(command=command, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)


def main():
    out = Path(sys.argv[1])
    manifest = dict(schema=1, utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                    commit=os.environ['SOURCE_COMMIT'], image_digest=os.environ['IMAGE_DIGEST'],
                    host=os.environ['HOST'], request=os.environ['REQ_ID'], machine=platform.machine(),
                    driver=capture(['nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader']),
                    cuda=capture(['/usr/local/cuda/bin/nvcc', '--version']),
                    packages=capture(['dpkg-query', '-W', 'libnccl2', 'libibverbs1', 'libmlx5-1', 'libcublas-13-0']))
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')


if __name__ == '__main__':
    main()
