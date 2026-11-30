#!/usr/bin/env python3
"""Run bounded adjacent-link pipeline cases and retain each native outcome."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time
from run_e1 import PairControl, run

RING = ['spark-9773', 'spark-d1d8', 'spark-44d7', 'spark-d5fe']
PAIR = ['spark-9773', 'spark-d5fe']
LINKS = {
    frozenset(('spark-9773', 'spark-d5fe')): {'spark-9773': '10.100.0.2', 'spark-d5fe': '10.100.0.1'},
    frozenset(('spark-9773', 'spark-d1d8')): {'spark-9773': '10.100.2.2', 'spark-d1d8': '10.100.2.1'},
    frozenset(('spark-d1d8', 'spark-44d7')): {'spark-d1d8': '10.100.4.2', 'spark-44d7': '10.100.4.1'},
    frozenset(('spark-44d7', 'spark-d5fe')): {'spark-44d7': '10.100.6.2', 'spark-d5fe': '10.100.6.1'},
}


def link(source, destination):
    addresses = LINKS[frozenset((source, destination))]
    return addresses[source], addresses[destination]


def device_for(address):
    interfaces = json.loads(subprocess.check_output(['ip', '-j', 'addr'], text=True))
    interface = next(r['ifname'] for r in interfaces if any(a.get('local') == address for a in r.get('addr_info', [])))
    links = json.loads(subprocess.check_output(['rdma', '-j', 'link', 'show'], text=True))
    return next(r['ifname'] for r in links if r.get('netdev') == interface), interface


class RingControl:
    def __init__(self, hosts, stage, timeout):
        self.links = []
        for edge, source in enumerate(hosts):
            destination = hosts[(edge + 1) % len(hosts)]
            if hosts[stage] not in (source, destination):
                continue
            sender = hosts[stage] == source
            outgoing, incoming = link(source, destination)
            control = PairControl(0 if sender else 1, outgoing if sender else incoming,
                                  incoming if sender else outgoing, 19500 + edge, startup_timeout=600)
            control.sock.settimeout(timeout + 60)
            self.links.append((sender, control))

    def broadcast(self, value):
        for sender, control in self.links:
            peer = control.exchange(value if sender else None)
            if not sender:
                value = peer
        return value

    def all(self, value):
        for _ in range(2):
            for _, control in self.links:
                value = bool(control.exchange(bool(value))) and value
        return value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--stages', choices=(2, 4), type=int, default=2)
    ap.add_argument('--batches', default='1,4')
    ap.add_argument('--modes', default='b1,b2,d')
    ap.add_argument('--expert-backend', choices=('auto', 'wmma', 'cublas'), default='auto')
    ap.add_argument('--transport', choices=('nccl', 'rc'), default='nccl')
    ap.add_argument('--samples', type=int, default=2)
    ap.add_argument('--case-timeout', type=int, default=180)
    ap.add_argument('--budget-seconds', type=int, default=900)
    ap.add_argument('--interference', choices=('clean', 'isolated', 'stress'), default='clean')
    ap.add_argument('--plan-only', action='store_true')
    args = ap.parse_args()
    batches = list(map(int, args.batches.split(',')))
    modes = args.modes.split(',')
    if not batches or any(b < 1 or b > 128 for b in batches) or not set(modes) <= {'b1', 'b2', 'b2s', 'd'} or not 1 <= args.samples <= 5:
        ap.error('invalid pipeline configuration')
    hosts = RING if args.stages == 4 else PAIR
    plan = dict(expert_backend=args.expert_backend, hosts=hosts, layers_per_stage=15, microbatches=4, samples=args.samples, interference=args.interference, transport=args.transport,
                links=[link(h, hosts[(i + 1) % len(hosts)]) for i, h in enumerate(hosts)],
                cases=[dict(batch_per_microbatch=b, mode=m) for b in batches for m in modes])
    if args.plan_only:
        print(json.dumps(plan))
        return
    if os.environ['HOSTS'].split() != hosts:
        raise RuntimeError('Request hosts must follow physical pipeline order')
    stage = hosts.index(os.environ['HOST'])
    args.output.mkdir(parents=True, exist_ok=True)
    incoming_peer, incoming = link(hosts[(stage - 1) % len(hosts)], hosts[stage])
    outgoing, outgoing_peer = link(hosts[stage], hosts[(stage + 1) % len(hosts)])
    in_device, in_interface = device_for(incoming)
    out_device, out_interface = device_for(outgoing)
    plan.update(stage=stage, incoming=dict(local=incoming, peer=incoming_peer, device=in_device, interface=in_interface),
                outgoing=dict(local=outgoing, peer=outgoing_peer, device=out_device, interface=out_interface))
    (args.output / 'plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    for label, command in [('ip-addresses', ['ip', '-j', 'addr']), ('routes', ['ip', '-j', 'route']),
                           ('rdma-links', ['rdma', '-j', 'link', 'show']), ('rdma-devices', ['ibv_devinfo'])]:
        p = subprocess.run(command, text=True, capture_output=True)
        (args.output / f'{label}.json').write_text(json.dumps(dict(command=command, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr), indent=2) + '\n')
    os.environ.update(NCCL_DEBUG='INFO', NCCL_ALGO='Ring', NCCL_IB_GID_INDEX='3', NCCL_NET_GDR_LEVEL='0',
                      NCCL_DMABUF_ENABLE='0', NCCL_NET=os.environ.get('SPARK_NCCL_NET', 'IB'),
                      NCCL_IB_HCA=','.join(sorted({in_device, out_device})))
    if args.stages == 2:
        os.environ['NCCL_SOCKET_IFNAME'] = '=' + out_interface
    else:
        routes = json.loads(subprocess.check_output(['ip', '-j', 'route', 'show', 'default'], text=True))
        os.environ['NCCL_SOCKET_IFNAME'] = '=' + routes[0]['dev']
    begin = time.monotonic()
    control = RingControl(hosts, stage, args.case_timeout)
    control.all(True)
    failed = []
    stress = None
    stress_log = None
    try:
        if args.interference != 'clean':
            affinity = sorted(os.sched_getaffinity(0))
            stress_cpus = affinity[1:] if args.interference == 'isolated' else affinity
            if not stress_cpus:
                raise RuntimeError('No CPUs available for interference placement')
            command = ['taskset', '-c', ','.join(map(str, stress_cpus)), 'stress-ng', '--cpu', '20',
                       '--cpu-method', 'matrixprod', '--timeout', f'{args.budget_seconds + 30}s', '--metrics-brief']
            (args.output / 'stress-placement.json').write_text(json.dumps(dict(
                command=command, allowed_cpus=affinity, proxy_core=affinity[0],
                stress_cpus=stress_cpus, placement=args.interference), indent=2) + '\n')
            stress_log = (args.output / 'stress-ng.log').open('w')
            stress = subprocess.Popen(command, stdout=stress_log, stderr=subprocess.STDOUT)
            time.sleep(2)
        control.all(True)
        for batch in batches:
            for mode in modes:
                should_run = time.monotonic() - begin < args.budget_seconds - args.case_timeout
                if not control.broadcast(should_run if stage == 0 else None):
                    with (args.output / 'pending.jsonl').open('a') as out:
                        out.write(json.dumps(dict(batch_per_microbatch=batch, mode=mode, interference=args.interference,
                                                  reason='request budget reached; not started')) + '\n')
                    continue
                label = f'{args.interference}-{mode}-{batch}'
                command = ['build/spark-fabric/pipeline_decode', '--mode', mode, '--stage', str(stage), '--stages', str(args.stages),
                           '--transport', args.transport, '--expert-backend', args.expert_backend, '--batch', str(batch), '--samples', str(args.samples), '--in-local', incoming, '--in-peer', incoming_peer,
                           '--in-device', in_device, '--out-local', outgoing, '--out-peer', outgoing_peer, '--out-device', out_device]
                success = run(command, args.output, label, args.case_timeout, experiment='e2')
                if not control.all(success):
                    failed.append(label)
    finally:
        if stress is not None:
            stress.terminate()
            try:
                stress.wait(timeout=10)
            except subprocess.TimeoutExpired:
                stress.kill()
                stress.wait()
            (args.output / 'stress-status.json').write_text(json.dumps(dict(returncode=stress.returncode)) + '\n')
        if stress_log is not None:
            stress_log.close()
    if failed:
        raise SystemExit(f'Failed pipeline cases: {failed}; evidence retained')


if __name__ == '__main__':
    main()
