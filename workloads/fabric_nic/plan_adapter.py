"""A narrow executor binding of the existing verified plan, not a general runtime."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'tools'))
from damer_compile import CompileOptions, compile_plan, parse_json_switchlet
from nic_client import MOVE, ZLIB, CRC32, SUM64, FILTER32

KERNELS = {'fetch': MOVE, 'compressible': ZLIB, 'incompressible': ZLIB,
           'checksum': CRC32, 'sum': SUM64, 'filter': FILTER32}
ACTIONS = {MOVE: [], ZLIB: ['compress'], CRC32: ['checksum'],
           SUM64: ['reduce'], FILTER32: ['filter']}


def make_plan(task, size):
    event = {
        'switchlet': 'nic_' + task,
        'source': {'name': 'src', 'type': 'memref<?xi8, "cxl">',
                   'node': 'cxl_memory_device'},
        'destination': {'name': 'dst', 'type': 'memref<?xi8, "host">',
                        'node': 'host_memory'},
        'actions': ['move'] + ACTIONS[KERNELS[task]],
        'edge': {'bytes': size, 'stride': 'contiguous', 'reuse_distance': 'short',
                 'read_write_ratio': '1:0', 'ordering_requirement': 'program_order',
                 'alias_set': 'nic_object', 'ownership': 'destination', 'priority': 8,
                 'ttl': 4}}
    plan = compile_plan(parse_json_switchlet(event), CompileOptions(strict=True))
    return event, plan


def bind(plan):
    if not plan['verifier']['ok'] or len(plan['edges']) != 1:
        raise ValueError('Executor requires one verified edge')
    edge = plan['edges'][0]
    props = edge['properties']
    if (edge['source']['node'] != 'cxl_memory_device' or
            edge['destination']['node'] != 'host_memory' or
            props['stride'] != 'contiguous' or
            props['ordering_requirement'] != 'program_order' or
            props['ownership'] != 'destination'):
        raise ValueError('Unsupported executor endpoint or consistency contract')
    for op, transforms in ACTIONS.items():
        if edge['actions'] == ['move'] + transforms:
            return op, props['bytes']
    raise ValueError('Executor does not implement this ordered action sequence')
