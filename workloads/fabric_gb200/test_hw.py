"""Protocol, placement, profile, and GPU-endpoint tests for the hardware executor.

FABRIC_BUILD selects the CMake build. FABRIC_TIER_LAUNCHER (for example a
qemu-aarch64 command) and FABRIC_TIER_NODES=-1 run the protocol tests against a
foreign-architecture server; FABRIC_KERNEL_LIBRARY then names the native library.
"""
import copy
import json
import os
from pathlib import Path
import shlex
import struct
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'fabric_nic')]
import campaign
import hardware
import test_nic  # fabric_nic: the simulator's protocol tests, reused against real memory
from gpu_consumer import GpuConsumer, GpuLibrary
from nic_client import NativeKernel, SLOT, OUTPUT_LIMIT, MOVE, SUM64, FILTER32

BUILD = Path(os.environ.get('FABRIC_BUILD', HERE.parents[1] / 'build/fabric-gb200-sm120'))
LAUNCHER = shlex.split(os.environ.get('FABRIC_TIER_LAUNCHER', ''))
KERNELS = Path(os.environ.get('FABRIC_KERNEL_LIBRARY', BUILD / 'libcxl_nic_kernels.so'))
GPU_LIBRARY = BUILD / 'libdamer_gpu_consumer.so'
if 'FABRIC_TIER_NODES' in os.environ:
    TIERS = [{'name': f'node{n}', 'node': int(n)} for n in os.environ['FABRIC_TIER_NODES'].split(',')]
else:
    TIERS = hardware.tiers(hardware.detect())


class TierProtocol(test_nic.NicTests):
    """The nine simulator protocol tests, with a NUMA-bound store instead of the simulator."""
    tier = None

    @classmethod
    def setUpClass(cls):
        if cls.tier is None:
            raise unittest.SkipTest('instantiated per tier below')
        cls.directory = tempfile.TemporaryDirectory(prefix='fabric-tier-tests-')
        cls.server = hardware.TierServer(BUILD / 'tier_server', cls.directory.name, cls.tier['name'],
                                         cls.tier['node'], launcher=LAUNCHER)
        cls.native = NativeKernel(KERNELS)
        cls.epoch = 0

    def test_store_is_resident_on_requested_node(self):
        report = self.server.report
        self.assertEqual(report['capacity'], 64 << 20)
        if self.tier['node'] >= 0:
            pages = report['capacity'] // report['page_size']
            self.assertEqual(report['pages_by_node'], {str(self.tier['node']): pages})

    def test_limits_and_unknown_kernel(self):
        for kwargs in ({'limit': 4}, {'limit': 8192}):
            self.assertEqual(self.execute(1, **kwargs)[0], 5)
        self.assertEqual(self.execute(99)[0], 1)
        self.assertEqual(self.execute(1, cache=2)[0], 1)
        self.assertEqual(self.execute(1, limit=OUTPUT_LIMIT + 1)[0], 1)
        self.assertEqual(self.c.execute(1, 8192, self.e, 0)[0], 1)
        self.assertEqual(self.c.execute(8 * SLOT, 8192, self.e, 0)[0], 1)
        self.assertEqual(self.c.execute(2**64 - SLOT, 8192, self.e, 0)[0], 1)
        # Unlike the simulator, the store is exactly eight slots: the last one is valid but empty.
        self.assertEqual(self.c.execute(7 * SLOT, SLOT, self.e, 0)[0], 3)
        self.assertEqual(self.c.execute(6 * SLOT, 8192, self.e, 0)[0], 3)
        self.assertEqual(self.execute(0)[0], 0)  # Error frames preserve framing.


for _tier in TIERS:
    _name = 'TierProtocol_' + _tier['name'].replace('-', '_')
    globals()[_name] = type(_name, (TierProtocol,), {'tier': _tier})


class Placement(unittest.TestCase):
    @unittest.skipIf(LAUNCHER, 'memory policy is not exercised under user-mode emulation')
    def test_unsatisfiable_binding_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(RuntimeError):
                hardware.TierServer(BUILD / 'tier_server', directory, 'absent', 1000)

    def test_cpuless_node_needs_cxl_evidence(self):
        self.assertEqual(hardware.node_kind('0-47', False), 'dram')
        self.assertEqual(hardware.node_kind('', True), 'cxl')
        self.assertEqual(hardware.node_kind('', False), 'cpuless')


class Profiles(unittest.TestCase):
    gb200 = json.loads((HERE / 'profiles/gb200.json').read_text())
    node = {'machine': 'aarch64', 'nodes': [{'node': 0, 'kind': 'dram'}, {'node': 1, 'kind': 'dram'}],
            'gpus': [{'index': i, 'name': 'NVIDIA B200', 'compute_capability': '10.0'} for i in range(4)]}

    def test_gb200_profile_accepts_only_a_gb200_node(self):
        self.assertEqual(hardware.profile_failures(self.gb200, self.node), [])
        for change in ({'machine': 'x86_64'}, {'gpus': []},
                       {'gpus': [{'index': 0, 'name': 'NVIDIA GeForce RTX 5090', 'compute_capability': '12.0'}]},
                       {'gpus': [{'index': 0, 'name': 'NVIDIA B200', 'compute_capability': None}]}):
            self.assertTrue(hardware.profile_failures(self.gb200, {**self.node, **change}), change)

    def test_required_tier_kind(self):
        profile = {'expect': {'tier_kinds': ['cxl']}}
        self.assertTrue(hardware.profile_failures(profile, self.node))
        cxl = {**self.node, 'nodes': [{'node': 1, 'kind': 'cxl'}]}
        self.assertEqual(hardware.profile_failures(profile, cxl), [])


class PlanBinding(unittest.TestCase):
    def test_gpu_destination_and_rejection(self):
        for task in campaign.GPU_TASKS:
            plan = campaign.make_plan(task, 4096, 'gpu')
            self.assertEqual(plan['edges'][0]['destination']['node'], 'gpu_memory')
            self.assertEqual(campaign.bind(plan, 'gpu')[1], 4096)
            with self.assertRaises(ValueError):  # A GPU-destined edge is not a host edge.
                campaign.bind(plan, 'host')
            broken = copy.deepcopy(plan)
            broken['edges'][0]['actions'].append('quantize')
            with self.assertRaises(ValueError):
                campaign.bind(broken, 'gpu')


@unittest.skipUnless(GPU_LIBRARY.exists(), 'CUDA consumer was not built')
class GpuEndpoint(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.library = GpuLibrary(GPU_LIBRARY)
        if not cls.library.device_count():
            raise unittest.SkipTest('no CUDA device')
        cls.gpu = GpuConsumer(cls.library, 0, OUTPUT_LIMIT)
        cls.rng = np.random.default_rng(20261128)

    @classmethod
    def tearDownClass(cls):
        cls.gpu.close()

    def load(self, data):
        self.gpu.staging[:len(data)] = data

    def test_kernels_match_independent_oracles(self):
        for size in (8, 4096, 8200, 65536, 1048576, 8 << 20):  # 8200: a partial chunk.
            raw = self.rng.integers(0, 256, size, dtype=np.uint8).tobytes()
            self.load(raw)
            count, _, _, _ = self.gpu.consume(MOVE, size)
            self.assertEqual((count, bytes(self.gpu.readback()[0])), (size, raw))
            count, scalar, _, _ = self.gpu.consume(SUM64, size)
            expected = sum(struct.unpack(f'<{size // 8}Q', raw)) % 2**64
            self.assertEqual((count, scalar), (8, expected))
            self.assertEqual(bytes(self.gpu.readback()[0]), struct.pack('<Q', expected))
            words = self.rng.integers(0, 1024, size // 4, dtype='<u4')
            self.load(words.tobytes())
            count, _, _, _ = self.gpu.consume(FILTER32, size, 256)
            kept = b''.join(struct.pack('<I', w) for w in words.tolist() if w < 256)
            self.assertEqual((count, bytes(self.gpu.readback()[0])), (len(kept), kept))

    def test_empty_filter_result(self):
        self.load(struct.pack('<2I', 7, 9))
        self.assertEqual(self.gpu.consume(FILTER32, 8, 0)[0], 0)
        self.assertEqual(len(self.gpu.readback()[0]), 0)

    def test_validation_reads_device_memory(self):
        raw = self.rng.integers(0, 256, 4096, dtype=np.uint8).tobytes()
        self.load(raw)
        self.gpu.consume(MOVE, 4096)
        self.load(bytes(4096))  # The host copy is destroyed; only the device still holds it.
        self.assertEqual(bytes(self.gpu.readback()[0]), raw)

    def test_invalid_requests_leave_no_result(self):
        self.load(bytes(16))
        self.gpu.consume(MOVE, 16)
        for kernel, size, parameter in ((SUM64, 12, 0), (FILTER32, 6, 0), (FILTER32, 8, 2**32),
                                        (2, 8, 0), (MOVE, OUTPUT_LIMIT + 8, 0), (SUM64, 0, 0)):
            with self.assertRaises(RuntimeError):
                self.gpu.consume(kernel, size, parameter)
            with self.assertRaises(RuntimeError):  # No stale result survives a failed request.
                self.gpu.readback()

    @unittest.skipIf(LAUNCHER, 'timed campaigns are not run under emulation')
    def test_every_policy_validates_on_the_device(self):
        tier = TIERS[-1]
        with tempfile.TemporaryDirectory() as directory:
            with hardware.TierServer(BUILD / 'tier_server', directory, tier['name'], tier['node']) as server:
                epoch = 0
                for task in campaign.GPU_TASKS:
                    plan = campaign.make_plan(task, 65536, 'gpu')
                    for policy in campaign.POLICIES:
                        epoch += 1
                        row = campaign.run_campaign(server.port, KERNELS, (task, 65536, 1, 3, 'test'),
                                                    policy, 0, 0, epoch, plan, 'gpu', [self.gpu])
                        self.assertTrue(row['result_valid'])
                        hits = [r['host_cache_hit'] for r in row['requests']]
                        self.assertEqual(hits, [0, 1, 1] if policy == 'host_cache' else [0, 0, 0])
                        copies = [r['h2d_ns'] > 0 for r in row['requests']]
                        self.assertEqual(copies, [True, False, False] if policy == 'host_cache' else [True] * 3)
                        self.assertTrue(all(r['readback_ns'] > 0 for r in row['requests']))


if __name__ == '__main__':
    unittest.main(verbosity=2)
