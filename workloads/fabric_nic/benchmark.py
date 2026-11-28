"""Randomized paired producer-to-consumer experiments using real simulator bytes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import threading
import time
import zlib

import numpy as np
from nic_client import Client, NativeKernel, SLOT, ZLIB, CRC32, SUM64, FILTER32
from plan_adapter import make_plan, bind, KERNELS
from simulator import Simulator

POLICIES = ('host', 'compute', 'nic_cache', 'host_cache')
BUILD = Path('/root/CXLMemSim/build-relay-nic-20261127')


def policy_order(case, repetition):
    """Randomly relabeled Williams square: balance position and preceding policy."""
    square = ((0, 1, 3, 2), (1, 2, 0, 3), (2, 3, 1, 0), (3, 0, 2, 1))
    seed = hashlib.sha256(json.dumps([list(case), repetition // 4, 20261127]).encode()).digest()
    labels = list(POLICIES)
    random.Random(int.from_bytes(seed[:8], 'little')).shuffle(labels)
    return [labels[i] for i in square[repetition % 4]]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def payload_and_oracle(task, size, seed):
    rng = np.random.default_rng(seed)
    data = rng.integers(0, 256, size, dtype=np.uint8)
    if task == 'compressible':
        data[:size * 9 // 10] = 0  # Explicit synthetic entropy, not a captured KV trace.
    elif task == 'filter':
        data = rng.integers(0, 1024, size // 4, dtype='<u4').view(np.uint8)
    raw = data.tobytes()
    scalar = 0
    if task == 'sum':
        scalar = int(np.frombuffer(raw, dtype='<u8').sum(dtype=np.uint64))
        expected = scalar.to_bytes(8, 'little')
    elif task == 'filter':
        words = np.frombuffer(raw, dtype='<u4')
        expected = words[words < 256].tobytes()
    else:
        expected = raw
        if task == 'checksum':
            scalar = zlib.crc32(raw)
    return raw, digest(expected), scalar


def run_campaign(host, port, library, case, policy, repetition, order, epoch, plans, base_slot=0):
    task, size, workers, reuse, suite = case
    plan = plans[(task, size)]
    kernel, bound = bind(plan)
    if bound != size:
        raise ValueError('Bound plan differs from payload')
    parameter = 256 if kernel == FILTER32 else 0
    clients = [Client(host, port) for _ in range(workers)]
    natives = [NativeKernel(library) for _ in range(workers)]
    payloads = [payload_and_oracle(task, size, 10000 * max(repetition, 0) + w + 71)
                for w in range(workers)]
    barrier = threading.Barrier(workers + 1, timeout=120)
    request_rows = []
    publication_ns = 0
    publication_wire = 0

    def consume(w):
        c, native = clients[w], natives[w]
        _, expected_digest, expected_scalar = payloads[w]
        cached = None
        records = []
        barrier.wait()
        started = time.perf_counter_ns()
        for request in range(reuse):
            tx, rx = c.tx, c.rx
            start = time.perf_counter_ns()
            scalar = 0
            host_compute_ns = 0
            stats = {k: 0 for k in ('input_bytes', 'output_bytes', 'lines', 'read_ns',
                                    'kernel_ns', 'scalar', 'epoch', 'cache_hit')}
            if policy == 'host_cache' and cached is not None:
                result, scalar = cached
            else:
                remote_kernel = 0 if policy in ('host', 'host_cache') else kernel
                status, result, stats = c.execute((base_slot + w) * SLOT, size, epoch, remote_kernel,
                                                parameter, int(policy == 'nic_cache'))
                if status:
                    raise RuntimeError(f'Execute status {status}: {case}, {policy}')
                scalar = stats['scalar']
                host_start = time.perf_counter_ns()
                if policy in ('host', 'host_cache') and kernel in (CRC32, SUM64, FILTER32):
                    result, scalar = native.transform(kernel, result, parameter)
                elif policy in ('compute', 'nic_cache') and kernel == ZLIB:
                    result = zlib.decompress(result)
                # Raw-fetch baselines do not compress/decompress gratuitously.
                host_compute_ns = time.perf_counter_ns() - host_start
                if policy == 'host_cache':
                    cached = (result, scalar)
            if digest(result) != expected_digest or scalar != expected_scalar:
                raise AssertionError(f'Consumer mismatch: {case}, {policy}, {w}')
            end = time.perf_counter_ns()
            records.append({'worker': w, 'request': request, 'latency_ns': end - start,
                            'tx_bytes': c.tx - tx, 'rx_bytes': c.rx - rx,
                            'host_compute_ns': host_compute_ns,
                            'host_cache_hit': int(policy == 'host_cache' and request > 0),
                            'validated_sha256': expected_digest, **stats})
        return started, end, records

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(consume, w) for w in range(workers)]
            pipeline_start = time.perf_counter_ns()
            try:
                for w, (payload, _, _) in enumerate(payloads):
                    start = time.perf_counter_ns()
                    before = clients[w].tx + clients[w].rx
                    status, _, _ = clients[w].put((base_slot + w) * SLOT, epoch, payload)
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
        'publication_wire_bytes': publication_wire, 'requests': request_rows,
        'result_valid': True,
        'input_sha256': [digest(p[0]) for p in payloads],
        'plan_sha256': digest(json.dumps(plan, sort_keys=True).encode())}


def sha_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--build', type=Path, default=BUILD)
    parser.add_argument('--repetitions', type=int, default=8)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.output.exists():
        raise SystemExit('Use a new output directory; measured records are immutable.')
    args.output.mkdir(parents=True)
    tasks = ('fetch', 'checksum', 'sum', 'filter', 'compressible', 'incompressible')
    cases = [(t, n, 1, 4, 'size') for t in tasks for n in (4096, 65536, 1048576)]
    cases += [(t, 1048576, w, 4, 'contention')
              for t in ('fetch', 'sum', 'compressible', 'incompressible') for w in (1, 4)]
    cases += [(t, 1048576, 1, r, 'reuse') for t in ('sum', 'compressible') for r in (1, 16)]
    if args.smoke:
        cases = [('compressible', 4096, 1, 4, 'smoke')]
    plans = {}
    for task, size, *_ in cases:
        event, plan = make_plan(task, size)
        bind(plan)
        plans[(task, size)] = plan
        (args.output / f'{task}-{size}.plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    sources = [Path(__file__), *Path(__file__).parent.glob('*.py'),
               Path('/root/Damer/tools/damer_compile.py'),
               Path('/root/CXLMemSim/src/nic_compute.cpp'),
               Path('/root/CXLMemSim/src/nic_server.inc'),
               Path('/root/CXLMemSim/src/main_server.cc'),
               Path('/root/CXLMemSim/include/nic_compute.h')]
    metadata = {'boundary': 'TCP functional simulator; host CPU execution, not NIC hardware timing',
                'python': platform.python_version(), 'platform': platform.platform(),
                'cpu': subprocess.check_output(['lscpu'], text=True),
                'affinity': sorted(os.sched_getaffinity(0)), 'repetitions': args.repetitions,
                'random_seed': 20261127, 'order': 'randomly relabeled Williams square, four blocks per cycle',
                'zlib': zlib.ZLIB_RUNTIME_VERSION,
                'sources_sha256': {str(p): sha_file(p) for p in sources},
                'binary_sha256': sha_file(args.build / 'cxlmemsim_server'),
                'library_sha256': sha_file(args.build / 'libcxl_nic_kernels.so'),
                'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    with Simulator(args.build / 'cxlmemsim_server', args.output) as server:
        metadata.update(server_command=server.command, server_info=server.info)
        (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
        rng = random.Random(20261127)
        epoch = 0
        # Warm all kernels once; each subsequent campaign publishes a fresh version.
        for t in tasks:
            if (t, 4096) not in plans:
                plans[(t, 4096)] = make_plan(t, 4096)[1]
            epoch += 1
            run_campaign('127.0.0.1', server.port, args.build / 'libcxl_nic_kernels.so',
                         (t, 4096, 1, 2, 'warmup'), 'compute', 0, 0, epoch, plans)
        with (args.output / 'campaigns.jsonl').open('w') as f:
            for repetition in range(args.repetitions):
                sequence = cases.copy()
                rng.shuffle(sequence)
                for case in sequence:
                    policies = policy_order(case, repetition)
                    for order, policy in enumerate(policies):
                        epoch += 1
                        row = run_campaign('127.0.0.1', server.port,
                                           args.build / 'libcxl_nic_kernels.so', case, policy,
                                           repetition, order, epoch, plans)
                        f.write(json.dumps(row) + '\n')
                        f.flush()
                print(f'Completed block {repetition + 1}/{args.repetitions}', flush=True)
    metadata['completed_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    metadata['campaigns_sha256'] = sha_file(args.output / 'campaigns.jsonl')
    (args.output / 'metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
