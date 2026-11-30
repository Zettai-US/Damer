#!/usr/bin/env python3
"""Archive five randomized trials per launch-path and task-size point."""
import argparse
import itertools
import json
from pathlib import Path
import random
import subprocess
import time


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--binary', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--trials', type=int, default=5)
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    binary = str(args.binary.resolve())
    jobs = list(itertools.product(range(args.trials), ('static', 'dynamic'),
                (256, 4096, 65536), (1, 8, 64, 256),
                ('host', 'graph', 'conditional', 'tail', 'persistent')))
    random.Random(20261130).shuffle(jobs)
    failures = 0
    with (args.output / 'raw.jsonl').open('x') as out:
        for trial, dag, n, tasks, mode in jobs:
            command = [binary, '--mode', mode, '--dag', dag, '--n', str(n),
                       '--steps', str(tasks), '--repeats', '10']
            start = time.time()
            try:
                p = subprocess.run(command, capture_output=True, text=True, timeout=60)
                row = json.loads(p.stdout) if p.returncode == 0 else {}
                valid = p.returncode == 0 and row.get('valid') is True
                row.update(returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
            except (subprocess.TimeoutExpired, ValueError) as exc:
                valid = False
                row = dict(error=str(exc))
            row.update(experiment='e0', trial=trial, mode=mode, dag=dag, n=n,
                       tasks_per_submission=tasks, command=command, start_unix=start,
                       valid=valid)
            failures += not valid
            out.write(json.dumps(row) + '\n')
            out.flush()
            print(f'trial={trial} dag={dag} n={n} tasks={tasks} mode={mode} valid={valid}', flush=True)
    if failures:
        raise SystemExit(f'{failures} failed observations retained')


if __name__ == '__main__':
    main()
