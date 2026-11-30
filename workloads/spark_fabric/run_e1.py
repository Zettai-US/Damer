#!/usr/bin/env python3
"""Run paired EP correctness checks and archive bounded decode cases."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def run(command, output, label, timeout):
    start = time.time()
    try:
        p = subprocess.run(command, text=True, capture_output=True, timeout=timeout)
        code, stdout, stderr = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as exc:
        code = 124
        stdout = exc.stdout or b''
        stderr = exc.stderr or b''
        if isinstance(stdout, bytes):
            stdout = stdout.decode(errors='replace')
        if isinstance(stderr, bytes):
            stderr = stderr.decode(errors='replace')
    (output / f'{label}.stdout').write_text(stdout)
    (output / f'{label}.stderr').write_text(stderr)
    rows = []
    for line in stdout.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        row.update(host=os.environ['HOST'], label=label, command=command,
                   process_returncode=code, start_unix=start)
        rows.append(row)
    if code or not rows:
        rows.append(dict(experiment='e1-case-status', status='failed', returncode=code,
                         host=os.environ['HOST'], label=label, command=command,
                         start_unix=start, measured_rows=len(rows)))
    with (output / 'raw.jsonl').open('a') as out:
        for row in rows:
            out.write(json.dumps(row) + '\n')
    return code == 0 and bool(rows) and all(r.get('valid') is True for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--smoke-only', action='store_true')
    ap.add_argument('--batches', default='1,2,4,8,16,32,64,128,256')
    ap.add_argument('--budget-seconds', type=int, default=1000)
    ap.add_argument('--interference', choices=('clean', 'stress'), default='clean')
    args = ap.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ['RANK'])
    local, peer, device = (('10.100.0.2', '10.100.0.1', 'rocep1s0f1') if rank == 0
                           else ('10.100.0.1', '10.100.0.2', 'mlx5_1'))
    common = ['--rank', str(rank), '--local', local, '--peer', peer, '--device', device]
    if not run(['build/spark-fabric/transport_probe', str(rank), local, peer, device],
               args.output, 'transport-contract', 150):
        raise SystemExit('Transport contract failed; raw evidence retained')
    for batch in (1, 4):
        for mode in ('b1', 'b2', 'd'):
            if not run(['build/spark-fabric/moe_decode', *common, '--mode', mode, '--batch', str(batch),
                        '--layers', '2', '--samples', '2'], args.output, f'smoke-{mode}-{batch}', 150):
                raise SystemExit(f'Smoke failed: {mode} batch={batch}; evidence retained')
    if args.smoke_only:
        return
    stress = None
    stress_log = None
    try:
        if args.interference == 'stress':
            stress_log = (args.output / 'stress-ng.log').open('w')
            stress = subprocess.Popen(['stress-ng', '--cpu', '20', '--cpu-method', 'matrixprod',
                                       '--timeout', f'{args.budget_seconds + 30}s', '--metrics-brief'],
                                      stdout=stress_log, stderr=subprocess.STDOUT)
            time.sleep(2)
        begin = time.monotonic()
        for batch in map(int, args.batches.split(',')):
            for mode in ('b1', 'b2', 'd'):
                if time.monotonic() - begin > args.budget_seconds - 150:
                    with (args.output / 'pending.jsonl').open('a') as out:
                        out.write(json.dumps(dict(mode=mode, batch=batch, interference=args.interference,
                                                 reason='request time budget reached; no measurement attempted')) + '\n')
                    continue
                label = f'{args.interference}-{mode}-{batch}'
                run(['build/spark-fabric/moe_decode', *common, '--mode', mode, '--batch', str(batch),
                     '--layers', '60', '--samples', '5'], args.output, label, 150)
    finally:
        if stress is not None:
            stress.terminate()
            stress.wait(timeout=20)
            stress_log.close()


if __name__ == '__main__':
    main()
