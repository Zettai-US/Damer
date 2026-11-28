"""Remote CPU clients against hardware memory tiers over a real network path.

The clients run ../fabric_nic/remote_worker.py unchanged, so this is the remote
simulator campaign with the source object in NUMA-bound memory. Only client and
kernel code is deployed to the remote /tmp directories.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import io
import json
import os
from pathlib import Path
import random
import shlex
import subprocess
import sys
import tarfile
import time
import uuid

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(HERE.parent / 'fabric_nic')]
from benchmark import policy_order, sha_file  # fabric_nic
import hardware

SSH = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10']
TASKS = ('fetch', 'sum', 'filter', 'compressible', 'incompressible')


def deploy(alias, remote):
    """Ship the unchanged simulator-campaign client and build its kernels on the client CPU."""
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode='w:gz') as tar:
        for p in (HERE.parent / 'fabric_nic').glob('*.py'):
            tar.add(p, arcname=str(p.relative_to(ROOT)))
        tar.add(ROOT / 'tools/damer_compile.py', arcname='tools/damer_compile.py')
        for name in ('nic_compute.cpp', 'nic_compute.h'):
            tar.add(HERE / 'native' / name, arcname=name)
    command = (f'mkdir -p {shlex.quote(remote)} && tar xzf - -C {shlex.quote(remote)} && '
               f'cd {shlex.quote(remote)} && g++ -std=c++2a -O3 -DNDEBUG -fPIC -shared '
               'nic_compute.cpp -I. -lz -pthread -o libcxl_nic_kernels.so')
    subprocess.run([*SSH, alias, command], input=data.getvalue(), check=True)


class Server:
    """A tier_server reachable from other machines for the duration of one run."""
    def __init__(self, binary, directory, tier, address):
        self.log = (Path(directory) / f"{tier['name']}.server.log").open('w')
        self.command = [str(binary), f'--bind={address}', '--port=0', f"--numa-node={tier['node']}"]
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=self.log, text=True)
        line = self.process.stdout.readline()
        if not line:
            self.close()
            raise RuntimeError(f"tier_server failed for {tier['name']}")
        self.report = json.loads(line)
        self.port = self.report['port']

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait(timeout=5)
        self.process.stdout.close()
        self.log.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--server-address', required=True, help='Address the clients can reach')
    parser.add_argument('--clients', required=True, help='Comma-separated SSH aliases')
    parser.add_argument('--repetitions', type=int, default=8)
    parser.add_argument('--simulator-build', type=Path)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.repetitions % 4:
        raise SystemExit('Repetitions must be a multiple of four to balance policy order.')
    aliases = args.clients.split(',')
    args.output.mkdir(parents=True, exist_ok=False)
    machine = hardware.detect()
    remote = '/tmp/damer-tier-' + uuid.uuid4().hex
    with ThreadPoolExecutor(max_workers=len(aliases)) as pool:  # Deploys finish before measurement.
        list(pool.map(lambda a: deploy(a, remote), aliases))
    cases = [(t, n, 1, 4, 'remote') for t in TASKS for n in (65536, 1048576)]
    if args.smoke:
        cases = [('sum', 65536, 1, 4, 'remote_smoke')]
    processes, logs, servers, sources = [], [], [], {}
    try:
        for tier in hardware.tiers(machine):
            server = Server(args.build / 'tier_server', args.output, tier, args.server_address)
            servers.append(server)
            sources[tier['name']] = {'port': server.port, 'kind': tier['kind'], 'node': tier['node'],
                                     'command': server.command, 'placement': server.report}
        if args.simulator_build:
            from simulator import Simulator  # fabric_nic
            simulator = Simulator(args.simulator_build / 'cxlmemsim_server', args.output / 'simulator')
            servers.append(simulator)
            sources['simulator'] = {'port': simulator.port, 'kind': 'simulator', 'node': None,
                                    'command': simulator.command, 'placement': None}
        for alias in aliases:
            log = (args.output / f'{alias}.stderr').open('w')
            logs.append(log)
            processes.append(subprocess.Popen(
                [*SSH, alias, f'python3 -u {remote}/workloads/fabric_nic/remote_worker.py'],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1))
        measured = [HERE / 'remote_campaign.py', HERE / 'hardware.py', *sorted((HERE / 'native').iterdir()),
                    *sorted((HERE.parent / 'fabric_nic').glob('*.py')), ROOT / 'tools/damer_compile.py']
        metadata = {
            'boundary': 'Simultaneous remote CPU clients over TCP; CPU kernels at the tier executor; '
                        'no NIC offload, DPU, RDMA, or GPU consumer',
            'machine': machine, 'sources': sources, 'clients': aliases,
            'remote_directory': remote, 'repetitions': args.repetitions,
            'order': 'randomly relabeled Williams square, four blocks per cycle',
            'client_metadata': [json.loads(p.stdout.readline()) for p in processes],
            'load_average_start': os.getloadavg(),
            'sources_sha256': {str(p.relative_to(ROOT)): sha_file(p) for p in measured},
            'binaries_sha256': {'tier_server': sha_file(args.build / 'tier_server')},
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        rng = random.Random(20261128)
        epoch = 0
        with (args.output / 'campaigns.jsonl').open('w') as f:
            for repetition in range(-1, args.repetitions):
                sequence = cases.copy() if repetition >= 0 else [('fetch', 65536, 1, 2, 'warmup')]
                rng.shuffle(sequence)
                for case in sequence:
                    names = list(sources)
                    rng.shuffle(names)  # Sources are interleaved so they share network conditions.
                    for name in names:
                        for order, policy in enumerate(policy_order(case, max(0, repetition))):
                            epoch += 1
                            for index, p in enumerate(processes):
                                job = dict(case=case, policy=policy, repetition=repetition, order=order,
                                           epoch=epoch, base_slot=index * 2, server=args.server_address,
                                           port=sources[name]['port'])
                                p.stdin.write(json.dumps(job) + '\n')
                                p.stdin.flush()
                            for p in processes:
                                line = p.stdout.readline()
                                if not line:
                                    raise RuntimeError('Remote client exited; inspect stderr files')
                                if repetition >= 0:
                                    row = {'source': name, 'source_kind': sources[name]['kind'],
                                           'endpoint': 'host', **json.loads(line)}
                                    f.write(json.dumps(row) + '\n')
                    f.flush()
                print(f'Completed remote block {repetition + 1}/{args.repetitions}', flush=True)
        metadata.update(completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                        load_average_end=os.getloadavg(),
                        campaigns_sha256=hardware.seal(args.output))
        (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    finally:
        for p in processes:
            p.stdin.close()
            try:
                p.wait(timeout=10)
            except subprocess.TimeoutExpired:
                p.terminate()
        for log in logs:
            log.close()
        for server in servers:
            server.close()
        for alias in aliases:  # Leave nothing behind on the client machines.
            subprocess.run([*SSH, alias, f'rm -rf {shlex.quote(remote)}'], check=False)


if __name__ == '__main__':
    main()
