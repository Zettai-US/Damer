"""Two real TCP clients against one functional simulator. No paper files deployed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import random
import shlex
import subprocess
import tarfile
import time
import uuid

from benchmark import BUILD, POLICIES, policy_order, sha_file
from simulator import Simulator


def deploy(alias, remote):
    root = Path(__file__).resolve().parents[2]
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode='w:gz') as tar:
        for p in Path(__file__).parent.glob('*.py'):
            tar.add(p, arcname=str(p.relative_to(root)))
        tar.add(root / 'tools/damer_compile.py', arcname='tools/damer_compile.py')
        tar.add('/root/CXLMemSim/src/nic_compute.cpp', arcname='nic_compute.cpp')
        tar.add('/root/CXLMemSim/include/nic_compute.h', arcname='nic_compute.h')
    command = (f'mkdir -p {shlex.quote(remote)} && tar xzf - -C {shlex.quote(remote)} && '
               f'cd {shlex.quote(remote)} && g++ -std=c++2a -O3 -DNDEBUG -fPIC -shared '
               'nic_compute.cpp -I. -lz -pthread -o libcxl_nic_kernels.so')
    subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', alias, command],
                   input=data.getvalue(), check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--server-address', default='128.114.59.92')
    parser.add_argument('--repetitions', type=int, default=8)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    remote = '/tmp/relay-nic-' + uuid.uuid4().hex
    aliases = ('bana', '6787p')
    # Both deploys finish before measurement begins.
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda a: deploy(a, remote), aliases))
    processes, errors = [], []
    try:
        for alias in aliases:
            log = (args.output / f'{alias}.stderr').open('w')
            errors.append(log)
            processes.append(subprocess.Popen(
                ['ssh', '-o', 'BatchMode=yes', alias,
                 f'python3 -u {remote}/workloads/fabric_nic/remote_worker.py'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1))
        metadata = {'boundary': 'Two simultaneous remote TCP clients; functional simulator CPU kernels',
                    'remote_directory': remote, 'repetitions': args.repetitions,
                    'order': 'randomly relabeled Williams square, four blocks per cycle',
                    'client_metadata': [json.loads(p.stdout.readline()) for p in processes],
                    'binary_sha256': sha_file(BUILD / 'cxlmemsim_server'),
                    'library_sha256': sha_file(BUILD / 'libcxl_nic_kernels.so'),
                    'sources_sha256': {str(p): sha_file(p) for p in Path(__file__).parent.glob('*.py')},
                    'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        cases = [(t, n, 1, 4, 'remote') for t in
                 ('fetch', 'sum', 'filter', 'compressible', 'incompressible')
                 for n in (65536, 1048576)]
        if args.smoke:
            cases = [('compressible', 65536, 1, 4, 'remote_smoke')]
        rng = random.Random(20261127)
        with Simulator(BUILD / 'cxlmemsim_server', args.output) as server:
            metadata.update(server_command=server.command, server_info=server.info)
            (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
            epoch = 0
            with (args.output / 'campaigns.jsonl').open('w') as f:
                for repetition in range(-1, args.repetitions):
                    sequence = cases.copy() if repetition >= 0 else [('fetch', 65536, 1, 2, 'warmup')]
                    rng.shuffle(sequence)
                    for case in sequence:
                        policies = policy_order(case, max(0, repetition))
                        for order, policy in enumerate(policies):
                            epoch += 1
                            for index, p in enumerate(processes):
                                job = dict(case=case, policy=policy, repetition=repetition,
                                           order=order, epoch=epoch, base_slot=index * 2,
                                           server=args.server_address, port=server.port)
                                p.stdin.write(json.dumps(job) + '\n')
                                p.stdin.flush()
                            for p in processes:
                                line = p.stdout.readline()
                                if not line:
                                    raise RuntimeError('Remote client exited; inspect stderr files')
                                row = json.loads(line)
                                if repetition >= 0:
                                    f.write(json.dumps(row) + '\n')
                                    f.flush()
                    print(f'Completed remote block {repetition + 1}/{args.repetitions}', flush=True)
        metadata.update(completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                        campaigns_sha256=sha_file(args.output / 'campaigns.jsonl'))
        (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    finally:
        for p in processes:
            p.stdin.close()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.terminate()
        for log in errors:
            log.close()


if __name__ == '__main__':
    main()
