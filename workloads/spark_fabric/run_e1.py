#!/usr/bin/env python3
"""Run paired EP correctness checks and archive bounded decode cases."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import socket
import time


class PairControl:
    def __init__(self, rank, local, peer, port=19475, startup_timeout=120):
        self.rank = rank
        if rank == 0:
            listener = socket.socket()
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((local, port))
            listener.listen(1)
            listener.settimeout(startup_timeout)
            self.sock, _ = listener.accept()
            listener.close()
        else:
            deadline = time.monotonic() + startup_timeout
            while True:
                try:
                    self.sock = socket.create_connection((peer, port), timeout=2)
                    break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(.25)
        self.sock.settimeout(200)

    def exchange(self, value):
        data = json.dumps(value).encode()
        self.sock.sendall(len(data).to_bytes(4, 'big') + data)
        def receive(n):
            result = b''
            while len(result) < n:
                chunk = self.sock.recv(n - len(result))
                if not chunk:
                    raise RuntimeError('Peer control connection closed')
                result += chunk
            return result
        return json.loads(receive(int.from_bytes(receive(4), 'big')))

    def both(self, value):
        peer = self.exchange(bool(value))
        return value and peer


def counters():
    root = Path('/sys/class/infiniband')
    result = {}
    for device in root.iterdir():
        for folder in ('counters', 'hw_counters'):
            directory = device / 'ports' / '1' / folder
            if not directory.exists():
                continue
            for path in directory.iterdir():
                try:
                    result[str(path)] = path.read_text().strip()
                except OSError as exc:
                    result[str(path)] = dict(error=str(exc))
    return result


def run(command, output, label, timeout, experiment="e1"):
    start = time.time()
    before = counters()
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
    (output / f'{label}.nic-counters.json').write_text(json.dumps(dict(before=before, after=counters(), scope='Whole process, including setup, warmup, timing and validation; raw counter units unchanged'), indent=2) + '\n')
    (output / f'{label}.stdout').write_text(stdout)
    (output / f'{label}.stderr').write_text(stderr)
    rows = []
    for line in stdout.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        row.update(policy_label=os.environ.get('DAMER_POLICY_LABEL','disabled'), host=os.environ['HOST'], request=os.environ.get('REQ_ID'), label=label, command=command,
                   interference=label.split('-')[0] if label.startswith(('clean-', 'stress-', 'isolated-')) else 'smoke',
                   process_returncode=code, start_unix=start)
        rows.append(row)
    valid_rows = bool(rows) and all(r.get('valid') is True for r in rows)
    elapsed = time.time() - start
    (output / f'{label}.status.json').write_text(json.dumps(dict(
        request=os.environ.get('REQ_ID'), label=label, returncode=code,
        elapsed_seconds=elapsed, measured_rows=len(rows), valid=code == 0 and valid_rows), indent=2) + '\n')
    if code or not valid_rows:
        rows.append(dict(experiment=f'{experiment}-case-status', status='failed', returncode=code,
                         host=os.environ['HOST'], request=os.environ.get('REQ_ID'), label=label, command=command,
                         start_unix=start, measured_rows=len(rows)))
    with (output / 'raw.jsonl').open('a') as out:
        for row in rows:
            out.write(json.dumps(row) + '\n')
    return code == 0 and bool(rows) and all(r.get('valid') is True for r in rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--smoke-only', action='store_true')
    ap.add_argument('--smoke-batches', default='1,4')
    ap.add_argument('--plan-only', action='store_true')
    ap.add_argument('--batches', default='1,2,4,8,16,32,64,128,256')
    ap.add_argument('--modes', default='b1,b2,d')
    ap.add_argument('--expert-backend', choices=('auto', 'wmma', 'cublas'), default='auto')
    ap.add_argument('--case-timeout', type=int, default=150)
    ap.add_argument('--budget-seconds', type=int, default=1000)
    ap.add_argument('--interference', choices=('clean', 'stress', 'isolated'), default='clean')
    args = ap.parse_args()
    if not set(args.modes.split(',')) <= {'b1', 'b2', 'b2s', 'd'} or args.case_timeout < 1:
        ap.error('invalid modes or case timeout')
    if args.plan_only:
        print(json.dumps(dict(expert_backend=args.expert_backend, smoke_batches=args.smoke_batches, interference=args.interference, layers=60, samples=5,
                              cases=[dict(batch=b, mode=m) for b in map(int, args.batches.split(','))
                                     for m in args.modes.split(',')],
                              case_timeout=args.case_timeout, budget_seconds=args.budget_seconds)))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ['RANK'])
    local, peer, device = (('10.100.0.2', '10.100.0.1', 'rocep1s0f1') if rank == 0
                           else ('10.100.0.1', '10.100.0.2', 'mlx5_1'))
    control = PairControl(rank, local, peer)
    common = ['--expert-backend', args.expert_backend, '--rank', str(rank), '--local', local, '--peer', peer, '--device', device]
    if not control.both(run(['build/spark-fabric/transport_probe', str(rank), local, peer, device],
               args.output, 'transport-contract', 150)):
        raise SystemExit('Transport contract failed; raw evidence retained')
    for batch in map(int, args.smoke_batches.split(',')):
        for mode in args.modes.split(','):
            if not control.both(run(['build/spark-fabric/moe_decode', *common, '--mode', mode, '--batch', str(batch),
                        '--layers', '2', '--samples', '2'], args.output, f'smoke-{mode}-{batch}', 150)):
                raise SystemExit(f'Smoke failed: {mode} batch={batch}; evidence retained')
    if args.smoke_only:
        return
    stress = None
    stress_log = None
    failed = []
    try:
        if args.interference in ('stress', 'isolated'):
            stress_log = (args.output / 'stress-ng.log').open('w')
            affinity = sorted(os.sched_getaffinity(0))
            stress_cpus = affinity[1:] if args.interference == 'isolated' else affinity
            if not stress_cpus:
                raise RuntimeError('No CPUs available for the requested interference placement')
            stress_command = ['taskset', '-c', ','.join(map(str, stress_cpus)), 'stress-ng', '--cpu', '20', '--cpu-method', 'matrixprod',
                                       '--timeout', f'{args.budget_seconds + 30}s', '--metrics-brief']
            (args.output / 'stress-placement.json').write_text(json.dumps(dict(
                command=stress_command, allowed_cpus=affinity, proxy_core=affinity[0],
                stress_cpus=stress_cpus, placement=args.interference), indent=2) + '\n')
            stress = subprocess.Popen(stress_command, stdout=stress_log, stderr=subprocess.STDOUT)
            time.sleep(2)
        control.exchange('ready')
        begin = time.monotonic()
        for batch in map(int, args.batches.split(',')):
            for mode in args.modes.split(','):
                should_run = time.monotonic() - begin <= args.budget_seconds - args.case_timeout
                peer_decision = control.exchange(should_run if rank == 0 else None)
                if rank != 0:
                    should_run = peer_decision
                if not should_run:
                    with (args.output / 'pending.jsonl').open('a') as out:
                        out.write(json.dumps(dict(mode=mode, batch=batch, interference=args.interference,
                                                 reason='request time budget reached; no measurement attempted')) + '\n')
                    continue
                label = f'{args.interference}-{mode}-{batch}'
                success = run(['build/spark-fabric/moe_decode', *common, '--mode', mode, '--batch', str(batch),
                     '--layers', '60', '--samples', '5'], args.output, label, args.case_timeout)
                if not control.both(success):
                    failed.append(label)
    finally:
        if stress is not None:
            stress.terminate()
            stress.wait(timeout=20)
            stress_log.close()
            (args.output / 'stress-status.json').write_text(json.dumps(dict(
                returncode=stress.returncode, workers=20, method='matrixprod',
                log='stress-ng.log', scope='Full cases only; paired smoke checks run before stress')) + '\n')
    if failed:
        raise SystemExit(f'Failed paired cases: {failed}; raw evidence retained')


if __name__ == '__main__':
    main()
