#!/usr/bin/env python3
"""Expose OpenMPI's remote-daemon command for an authenticated outer launcher."""
import json
import os
from pathlib import Path
import sys
import time
out=Path('/out/mpi-remote');out.mkdir(exist_ok=True)
p=out/f'{os.getpid()}.json'
p.write_text(json.dumps(dict(argv=sys.argv[1:]))+'\n')
while not p.with_suffix('.done').exists():
    time.sleep(0.2)
