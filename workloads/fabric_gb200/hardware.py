"""Detect the machine an experiment actually runs on, and own tier-server processes.

Labels in records and figures come from this detection, never from a profile name.
"""
import gzip
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import subprocess

NODES = Path('/sys/devices/system/node')
MEMORY = Path('/sys/devices/system/memory')


def cxl_windows():
    """Physical ranges the firmware declared as CXL windows; needs root to see addresses."""
    windows = []
    try:
        for line in Path('/proc/iomem').read_text().splitlines():
            match = re.match(r'\s*([0-9a-f]+)-([0-9a-f]+) : CXL Window', line)
            if match and int(match[2], 16):
                windows.append((int(match[1], 16), int(match[2], 16)))
    except OSError:
        pass
    return windows


def node_kind(cpus, in_cxl_window):
    if cpus:
        return 'dram'
    # A CPU-less node is CXL only with firmware evidence; otherwise say what is known.
    return 'cxl' if in_cxl_window else 'cpuless'


def numa_nodes():
    windows = cxl_windows()
    try:
        block = int((MEMORY / 'block_size_bytes').read_text(), 16)
    except OSError:
        block = 0
    nodes = []
    for path in sorted(NODES.glob('node[0-9]*'), key=lambda p: int(p.name[4:])):
        total = re.search(r'MemTotal:\s+(\d+) kB', (path / 'meminfo').read_text())
        cpus = (path / 'cpulist').read_text().strip()
        blocks = [int((MEMORY / p.name / 'phys_index').read_text(), 16) * block
                  for p in path.glob('memory[0-9]*')] if block else []
        in_window = bool(blocks) and all(any(lo <= b and b + block - 1 <= hi for lo, hi in windows)
                                         for b in blocks)
        if total and int(total[1]):
            nodes.append({'node': int(path.name[4:]), 'kind': node_kind(cpus, in_window), 'cpus': cpus,
                          'mem_total_kb': int(total[1]), 'memory_blocks': len(blocks),
                          'all_blocks_in_cxl_window': in_window})
    return nodes


def cxl_memdevs():
    devices = []
    for path in sorted(Path('/sys/bus/cxl/devices').glob('mem[0-9]*')):
        def read(name):
            try:
                return (path / name).read_text().strip()
            except OSError:
                return None
        devices.append({'name': path.name, 'ram_bytes': int(read('ram/size') or '0', 16),
                        'firmware': read('firmware_version')})
    return devices


def gpus(library=None):
    """Prefer the CUDA runtime's view; it is the one the consumer endpoint will use."""
    if library is not None:
        return [library.device_info(i) for i in range(library.device_count())]
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-gpu=index,name,memory.total', '--format=csv,noheader,nounits'],
            text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return []
    rows = [[field.strip() for field in line.split(',')] for line in out.splitlines() if line.strip()]
    return [{'index': int(r[0]), 'name': r[1], 'compute_capability': None,
             'memory_bytes': int(r[2]) << 20} for r in rows]


def other_gpu_tenants():
    try:
        out = subprocess.check_output(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
            text=True, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.CalledProcessError):
        return None
    own = os.getpid()
    return [{'used_mib': int(mib)} for pid, mib in
            (line.split(',') for line in out.splitlines() if line.strip()) if int(pid) != own]


def detect(library=None):
    model = ''
    try:
        lscpu = subprocess.check_output(['lscpu'], text=True)
        match = re.search(r'Model name:\s+(.*)', lscpu)
        model = match[1].strip() if match else ''
    except OSError:
        lscpu = ''
    return {'machine': platform.machine(), 'cpu_model': model, 'lscpu': lscpu,
            'platform': platform.platform(), 'hostname': platform.node(),
            'nodes': numa_nodes(), 'cxl_memdevs': cxl_memdevs(), 'gpus': gpus(library)}


def profile_failures(profile, hardware):
    """Reasons this machine is not the one a profile describes; empty when it is."""
    expect = profile.get('expect', {})
    failures = []
    if 'machine' in expect and hardware['machine'] != expect['machine']:
        failures.append(f"machine is {hardware['machine']}, profile expects {expect['machine']}")
    found = hardware['gpus']
    if len(found) < expect.get('min_gpus', 0):
        failures.append(f"{len(found)} GPU(s) visible, profile expects at least {expect['min_gpus']}")
    for gpu in found:
        if 'gpu_name_regex' in expect and not re.search(expect['gpu_name_regex'], gpu['name']):
            failures.append(f"GPU {gpu['index']} is {gpu['name']!r}, profile expects /{expect['gpu_name_regex']}/")
        capability = expect.get('gpu_compute_capability')
        if capability and gpu['compute_capability'] != capability:
            failures.append(f"GPU {gpu['index']} has compute capability {gpu['compute_capability']}, "
                            f"profile expects {capability}")
    kinds = {node['kind'] for node in hardware['nodes']}
    for kind in expect.get('tier_kinds', []):
        if kind not in kinds:
            failures.append(f'no {kind} NUMA node detected')
    return failures


def tiers(hardware):
    """One source tier per NUMA node with memory, named after what backs it."""
    return [{'name': f"{node['kind']}-node{node['node']}", **node} for node in hardware['nodes']]


def seal(directory):
    """Hash the completed records, then keep only a reproducible gzip of them."""
    path = Path(directory) / 'campaigns.jsonl'
    raw = path.read_bytes()
    with (Path(directory) / 'campaigns.jsonl.gz').open('wb') as f:
        with gzip.GzipFile(fileobj=f, mode='wb', compresslevel=9, mtime=0, filename='') as z:
            z.write(raw)
    path.unlink()
    return hashlib.sha256(raw).hexdigest()


def records(directory):
    """Uncompressed campaign records of a sealed or still-open run."""
    path = Path(directory) / 'campaigns.jsonl'
    return path.read_bytes() if path.exists() else gzip.decompress(path.with_name(path.name + '.gz').read_bytes())


class TierServer:
    """Own one tier_server process whose store is bound to a NUMA node."""
    def __init__(self, binary, directory, name, node, capacity_mib=64, launcher=()):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.name = name
        self.log = (directory / f'{name}.server.log').open('w')
        self.command = [*launcher, str(binary), '--bind=127.0.0.1', '--port=0',
                        f'--capacity-mib={capacity_mib}', f'--numa-node={node}']
        self.process = subprocess.Popen(self.command, stdout=subprocess.PIPE, stderr=self.log, text=True)
        line = self.process.stdout.readline()
        if not line:
            self.close()
            raise RuntimeError(f'tier_server failed for {name}: {directory / (name + ".server.log")}')
        self.report = json.loads(line)
        self.port = self.report['port']

    def close(self):
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()
        self.log.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()
