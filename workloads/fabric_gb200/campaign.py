"""Paired publish-and-consume campaigns against hardware memory tiers and GPU consumers.

The policies, framing, payloads, oracles, and block design are those of
../fabric_nic/benchmark.py. The source object lives in memory bound to a NUMA
node instead of a simulator backing store, and the consumer may be a GPU.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import sys
import threading
import time
import zlib

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'fabric_nic'), str(HERE.parents[1] / 'tools')]
from benchmark import POLICIES, digest, payload_and_oracle, policy_order, sha_file  # fabric_nic
from damer_compile import CompileOptions, compile_plan, parse_json_switchlet
from nic_client import (Client, NativeKernel, FIELDS, OUTPUT_LIMIT, REQUEST, RESPONSE, SLOT,
                        MOVE, ZLIB, CRC32, SUM64, FILTER32)
from plan_adapter import ACTIONS, KERNELS
import hardware
from gpu_consumer import GpuConsumer, GpuLibrary

HOST_TASKS = ('fetch', 'checksum', 'sum', 'filter', 'compressible', 'incompressible')
GPU_TASKS = tuple(t for t in HOST_TASKS if t != 'checksum')  # No device CRC32 kernel.
DESTINATIONS = {'host': ('memref<?xi8, "host">', 'host_memory'),
                'gpu': ('memref<?xi8, "gpu">', 'gpu_memory')}


def make_plan(task, size, endpoint):
    """Compile the one verified edge this executor binds; the destination names the endpoint."""
    kind, node = DESTINATIONS[endpoint]
    event = {
        'switchlet': f'tier_{endpoint}_{task}',
        'source': {'name': 'src', 'type': 'memref<?xi8, "cxl">', 'node': 'cxl_memory_device'},
        'destination': {'name': 'dst', 'type': kind, 'node': node},
        'actions': ['move'] + ACTIONS[KERNELS[task]],
        'edge': {'bytes': size, 'stride': 'contiguous', 'reuse_distance': 'short',
                 'read_write_ratio': '1:0', 'ordering_requirement': 'program_order',
                 'alias_set': 'nic_object', 'ownership': 'destination', 'priority': 8, 'ttl': 4}}
    return compile_plan(parse_json_switchlet(event), CompileOptions(strict=True))


def bind(plan, endpoint):
    if not plan['verifier']['ok'] or len(plan['edges']) != 1:
        raise ValueError('Executor requires one verified edge')
    edge = plan['edges'][0]
    props = edge['properties']
    if (edge['source']['node'] != 'cxl_memory_device' or
            edge['destination']['node'] != DESTINATIONS[endpoint][1] or
            props['stride'] != 'contiguous' or props['ordering_requirement'] != 'program_order' or
            props['ownership'] != 'destination'):
        raise ValueError('Unsupported executor endpoint or consistency contract')
    for op, transforms in ACTIONS.items():
        if edge['actions'] == ['move'] + transforms:
            return op, props['bytes']
    raise ValueError('Executor does not implement this ordered action sequence')


class TierClient(Client):
    def execute_into(self, view, address, size, epoch, kernel, parameter=0, cache=0):
        """Like execute, but the response body lands in a caller-owned (pinned) buffer."""
        args = FIELDS.pack(parameter, cache, OUTPUT_LIMIT, 0, 0, 0, 0, 0)
        self.send(REQUEST.pack(65, address, size, time.monotonic_ns(), kernel, epoch, args))
        status, _, count, data = RESPONSE.unpack(self.receive(RESPONSE.size))
        names = ('input_bytes', 'output_bytes', 'lines', 'read_ns', 'kernel_ns',
                 'scalar', 'epoch', 'cache_hit')
        stats = dict(zip(names, FIELDS.unpack(data)))
        if count != stats['output_bytes'] or count > len(view):
            raise ValueError('Invalid bounded output frame')
        done = 0
        while done < count:
            n = self.socket.recv_into(view[done:count])
            if not n:
                raise EOFError('Tier server closed a partial frame')
            done += n
        self.rx += count
        return status, count, stats


def run_campaign(port, library, case, policy, repetition, order, epoch, plan, endpoint, consumers=()):
    task, size, workers, reuse, suite = case
    kernel, bound = bind(plan, endpoint)
    if bound != size:
        raise ValueError('Bound plan differs from payload')
    parameter = 256 if kernel == FILTER32 else 0
    bulk = policy in ('host', 'host_cache')
    clients = [TierClient('127.0.0.1', port) for _ in range(workers)]
    natives = [NativeKernel(library) for _ in range(workers)] if endpoint == 'host' else []
    payloads = [payload_and_oracle(task, size, 10000 * max(repetition, 0) + w + 71)
                for w in range(workers)]
    barrier = threading.Barrier(workers + 1, timeout=120)
    publication_ns = publication_wire = 0

    def fetch_to_host(w, stats_out):
        """Original CPU consumer: the result ends in host memory."""
        c = clients[w]
        status, result, stats = c.execute(w * SLOT, size, epoch, 0 if bulk else kernel,
                                          parameter, int(policy == 'nic_cache'))
        if status:
            raise RuntimeError(f'Execute status {status}: {case}, {policy}')
        stats_out.update(stats)
        scalar = stats['scalar']
        start = time.perf_counter_ns()
        if bulk and kernel in (CRC32, SUM64, FILTER32):
            result, scalar = natives[w].transform(kernel, result, parameter)
        elif not bulk and kernel == ZLIB:
            result = zlib.decompress(result)
        return result, scalar, time.perf_counter_ns() - start, {}

    def fetch_to_gpu(w, stats_out):
        """GPU consumer: the response lands in pinned memory and the result on the device."""
        c, gpu = clients[w], consumers[w]
        status, count, stats = c.execute_into(gpu.staging, w * SLOT, size, epoch,
                                              0 if bulk else kernel, parameter,
                                              int(policy == 'nic_cache'))
        if status:
            raise RuntimeError(f'Execute status {status}: {case}, {policy}')
        stats_out.update(stats)
        scalar = stats['scalar']
        start = time.perf_counter_ns()
        device_kernel = kernel if bulk and kernel in (SUM64, FILTER32) else MOVE
        if not bulk and kernel == ZLIB:
            # No device inflate: the consumer's CPU reconstructs before the device copy.
            raw = zlib.decompress(gpu.staging[:count])
            count = len(raw)
            gpu.staging[:count] = raw
        _, device_scalar, copy_ns, kernel_ns = gpu.consume(device_kernel, count, parameter)
        if device_kernel == SUM64:
            scalar = device_scalar
        return None, scalar, time.perf_counter_ns() - start, {'h2d_ns': copy_ns,
                                                              'device_kernel_ns': kernel_ns}

    def consume(w):
        c = clients[w]
        _, expected_digest, expected_scalar = payloads[w]
        cached = None
        records = []
        barrier.wait()
        started = time.perf_counter_ns()
        for request in range(reuse):
            tx, rx = c.tx, c.rx
            start = time.perf_counter_ns()
            stats = {k: 0 for k in ('input_bytes', 'output_bytes', 'lines', 'read_ns',
                                    'kernel_ns', 'scalar', 'epoch', 'cache_hit')}
            extra = {'h2d_ns': 0, 'device_kernel_ns': 0, 'readback_ns': 0}
            host_compute_ns = 0
            if policy == 'host_cache' and cached is not None:
                result, scalar = cached  # On a GPU the retained result is device-resident.
            else:
                fetch = fetch_to_gpu if endpoint == 'gpu' else fetch_to_host
                result, scalar, host_compute_ns, timing = fetch(w, stats)
                extra.update(timing)
                if policy == 'host_cache':
                    cached = (result, scalar)
            if endpoint == 'gpu':
                # Validate what the device holds, not the bytes that were sent to it.
                result, extra['readback_ns'] = consumers[w].readback()
            if digest(result) != expected_digest or scalar != expected_scalar:
                raise AssertionError(f'Consumer mismatch: {case}, {policy}, {w}')
            end = time.perf_counter_ns()
            records.append({'worker': w, 'request': request, 'latency_ns': end - start,
                            'tx_bytes': c.tx - tx, 'rx_bytes': c.rx - rx,
                            'host_compute_ns': host_compute_ns,
                            'host_cache_hit': int(policy == 'host_cache' and request > 0),
                            'validated_sha256': expected_digest, **stats, **extra})
        return started, end, records

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(consume, w) for w in range(workers)]
            pipeline_start = time.perf_counter_ns()
            try:
                for w, (payload, _, _) in enumerate(payloads):
                    start = time.perf_counter_ns()
                    before = clients[w].tx + clients[w].rx
                    status, _, _ = clients[w].put(w * SLOT, epoch, payload)
                    publication_ns += time.perf_counter_ns() - start
                    publication_wire += clients[w].tx + clients[w].rx - before
                    if status:
                        raise RuntimeError(f'Publication failed: {status}')
            except BaseException:
                barrier.abort()
                raise
            barrier.wait()
            completed = [future.result() for future in futures]
            retrieval_ns = max(c[1] for c in completed) - min(c[0] for c in completed)
            pipeline_ns = max(c[1] for c in completed) - pipeline_start
            request_rows = [r for c in completed for r in c[2]]
    finally:
        for c in clients:
            c.close()
    return {
        'suite': suite, 'task': task, 'size': size, 'workers': workers, 'reuse': reuse,
        'policy': policy, 'repetition': repetition, 'randomized_order': order, 'epoch': epoch,
        'pipeline_ns': pipeline_ns, 'retrieval_ns': retrieval_ns, 'publication_ns': publication_ns,
        'publication_wire_bytes': publication_wire, 'requests': request_rows, 'result_valid': True,
        'input_sha256': [digest(p[0]) for p in payloads],
        'plan_sha256': digest(json.dumps(plan, sort_keys=True).encode())}


def build_cases(smoke):
    if smoke:
        return [('sum', 65536, 1, 4, 'smoke'), ('compressible', 65536, 1, 4, 'smoke')]
    cases = [(t, n, 1, 4, 'size') for t in HOST_TASKS for n in (4096, 65536, 1048576)]
    cases += [(t, 1048576, w, 4, 'contention')
              for t in ('fetch', 'sum', 'compressible', 'incompressible') for w in (1, 4)]
    cases += [(t, 1048576, 1, r, 'reuse') for t in ('sum', 'compressible') for r in (1, 16)]
    return cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--profile', type=Path, required=True)
    parser.add_argument('--build', type=Path, required=True, help='CMake build of this directory')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repetitions', type=int, default=8)
    parser.add_argument('--simulator-build', type=Path,
                        help='Optional CXLMemSim build; adds the simulator as a paired source')
    parser.add_argument('--no-gpu', action='store_true', help='CPU consumers only')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.repetitions % 4:
        raise SystemExit('Repetitions must be a multiple of four to balance policy order.')
    profile = json.loads(args.profile.read_text())
    gpu_path = args.build / 'libdamer_gpu_consumer.so'
    if not (args.no_gpu or gpu_path.exists()):
        raise SystemExit(f'{gpu_path} is missing; build with DAMER_GPU=ON or pass --no-gpu.')
    # Detection uses the CUDA runtime whenever it is built, even for CPU-only campaigns.
    gpu_library = GpuLibrary(gpu_path) if gpu_path.exists() else None
    machine = hardware.detect(gpu_library)
    failures = hardware.profile_failures(profile, machine)
    if failures:
        # A profile names a machine; running it elsewhere would mislabel the measurements.
        raise SystemExit(f"This machine is not profile {profile['name']!r}:\n  " + '\n  '.join(failures))
    if args.output.exists():
        raise SystemExit('Use a new output directory; measured records are immutable.')
    args.output.mkdir(parents=True)
    kernels = args.build / 'libcxl_nic_kernels.so'
    endpoints = ('host',) if args.no_gpu else ('host', 'gpu')
    cases = build_cases(args.smoke)
    plans = {}
    for endpoint in endpoints:
        for task, size in sorted({(c[0], c[1]) for c in cases} | {(t, 65536) for t in HOST_TASKS}):
            if endpoint == 'gpu' and task not in GPU_TASKS:
                continue
            plan = make_plan(task, size, endpoint)
            bind(plan, endpoint)
            plans[(endpoint, task, size)] = plan
            (args.output / f'{endpoint}-{task}-{size}.plan.json').write_text(json.dumps(plan, indent=2) + '\n')

    servers, sources, consumers = [], {}, []
    try:
        for tier in hardware.tiers(machine):
            server = hardware.TierServer(args.build / 'tier_server', args.output, tier['name'], tier['node'])
            servers.append(server)
            sources[tier['name']] = {'port': server.port, 'kind': tier['kind'], 'node': tier['node'],
                                     'command': server.command, 'placement': server.report}
        if args.simulator_build:
            from simulator import Simulator  # fabric_nic; same frames, simulated backing store
            simulator = Simulator(args.simulator_build / 'cxlmemsim_server', args.output / 'simulator')
            servers.append(simulator)
            sources['simulator'] = {'port': simulator.port, 'kind': 'simulator', 'node': None,
                                    'command': simulator.command, 'placement': None}
        if not args.no_gpu:
            devices = [g['index'] for g in machine['gpus']]
            consumers = [GpuConsumer(gpu_library, devices[w % len(devices)], OUTPUT_LIMIT) for w in range(4)]
        # The simulator is compared with its original CPU consumer only.
        configs = [(name, endpoint) for name in sources for endpoint in endpoints
                   if not (name == 'simulator' and endpoint == 'gpu')]
        # Everything that can change a measurement; analysis and tests are hashed where they run.
        source_files = [HERE / 'campaign.py', HERE / 'hardware.py', HERE / 'gpu_consumer.py',
                        HERE / 'CMakeLists.txt', *(HERE / 'native').iterdir(),
                        *(HERE.parent / 'fabric_nic' / name for name in
                          ('benchmark.py', 'nic_client.py', 'plan_adapter.py', 'simulator.py')),
                        HERE.parents[1] / 'tools/damer_compile.py']
        metadata = {
            'boundary': 'Loopback TCP between a CPU tier executor and CPU/GPU consumers on one machine; '
                        'no NIC, DPU, RDMA, or cross-host transfer',
            'profile': profile, 'machine': machine, 'sources': sources,
            'configs': [list(c) for c in configs], 'repetitions': args.repetitions,
            'consumer_devices': [c.device for c in consumers],
            'random_seed': 20261128, 'order': 'randomly relabeled Williams square, four blocks per cycle',
            'python': platform.python_version(), 'zlib': zlib.ZLIB_RUNTIME_VERSION,
            'affinity': sorted(os.sched_getaffinity(0)),
            'load_average_start': os.getloadavg(), 'other_gpu_tenants_start': hardware.other_gpu_tenants(),
            'sources_sha256': {str(p.relative_to(HERE.parents[1])): sha_file(p) for p in sorted(source_files)},
            'binaries_sha256': {p.name: sha_file(p) for p in sorted(args.build.glob('*')) if p.is_file()
                                and (p.suffix == '.so' or p.name in ('tier_server', 'test_nic_compute'))},
            'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
        (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')

        def run(config, case, policy, repetition, order, epoch):
            name, endpoint = config
            row = run_campaign(sources[name]['port'], kernels, case, policy, repetition, order, epoch,
                               plans[(endpoint, case[0], case[1])], endpoint, consumers)
            return {'source': name, 'source_kind': sources[name]['kind'], 'endpoint': endpoint, **row}

        rng = random.Random(20261128)
        epoch = 0
        for config in configs:  # Warm every kernel on every path; warm-up rows are discarded.
            for task in (GPU_TASKS if config[1] == 'gpu' else HOST_TASKS):
                for policy in ('host', 'compute'):
                    epoch += 1
                    run(config, (task, 65536, 1, 2, 'warmup'), policy, 0, 0, epoch)
        with (args.output / 'campaigns.jsonl').open('w') as f:
            for repetition in range(args.repetitions):
                sequence = cases.copy()
                rng.shuffle(sequence)
                for case in sequence:
                    # Sources and endpoints are interleaved so they share ambient load.
                    order_of_configs = [c for c in configs if c[1] == 'host' or case[0] in GPU_TASKS]
                    rng.shuffle(order_of_configs)
                    for config in order_of_configs:
                        for order, policy in enumerate(policy_order(case, repetition)):
                            epoch += 1
                            f.write(json.dumps(run(config, case, policy, repetition, order, epoch)) + '\n')
                    f.flush()
                print(f'Completed block {repetition + 1}/{args.repetitions}', flush=True)
        metadata.update(completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                        load_average_end=os.getloadavg(),
                        other_gpu_tenants_end=hardware.other_gpu_tenants(),
                        campaigns_sha256=hardware.seal(args.output))
        (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    finally:
        for consumer in consumers:
            consumer.close()
        for server in servers:
            server.close()


if __name__ == '__main__':
    main()
