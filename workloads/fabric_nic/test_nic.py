import copy
import os
from pathlib import Path
import random
import struct
import tempfile
import threading
import time
import unittest
import zlib

from nic_client import Client, NativeKernel, SLOT, OUTPUT_LIMIT, REQUEST
from plan_adapter import make_plan, bind
from simulator import Simulator

BUILD = Path(os.environ.get('NIC_BUILD', '/root/CXLMemSim/build-relay-nic-20261127'))


class NicTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix='relay-nic-tests-')
        cls.server = Simulator(BUILD / 'cxlmemsim_server', cls.directory.name)
        cls.native = NativeKernel(BUILD / 'libcxl_nic_kernels.so')
        cls.epoch = 0

    @classmethod
    def tearDownClass(cls):
        cls.server.close()
        cls.directory.cleanup()

    def setUp(self):
        self.c = Client('127.0.0.1', self.server.port)
        type(self).epoch += 100
        self.e = self.epoch
        self.payload = random.Random(self.e).randbytes(8192)
        self.assertEqual(self.c.put(0, self.e, self.payload)[0], 0)

    def tearDown(self):
        self.c.close()

    def execute(self, op, **kwargs):
        return self.c.execute(0, len(self.payload), self.e, op, **kwargs)

    def test_independent_oracles(self):
        words64 = struct.unpack('<1024Q', self.payload)
        words32 = struct.unpack('<2048I', self.payload)
        filtered = b''.join(struct.pack('<I', w) for w in words32 if w < 2**31)
        for op in range(5):
            status, result, stats = self.execute(op, parameter=2**31)
            self.assertEqual(status, 0)
            self.assertEqual(stats['lines'], len(self.payload) // 64)
            expected = {0: self.payload, 2: self.payload,
                        3: struct.pack('<Q', sum(words64) % 2**64), 4: filtered}
            if op == 1:
                self.assertEqual(zlib.decompress(result), self.payload)
                self.assertGreater(len(result), len(self.payload))
            else:
                self.assertEqual(result, expected[op])
            if op == 2:
                self.assertEqual(stats['scalar'], zlib.crc32(self.payload))
            native, scalar = self.native.transform(op, self.payload, 2**31)
            self.assertEqual(native, result)
            self.assertEqual(scalar, stats['scalar'])

    def test_empty_filter_and_cache(self):
        for hit in (0, 1):
            status, result, stats = self.execute(4, parameter=0, cache=1)
            self.assertEqual((status, result, stats['cache_hit']), (0, b'', hit))

    def test_version_and_size(self):
        self.assertEqual(self.c.put(0, self.e, self.payload)[0], 2)
        self.assertEqual(self.c.execute(0, 8192, self.e - 1, 0)[0], 2)
        self.assertEqual(self.c.execute(0, 4096, self.e, 0)[0], 2)

    def test_cache_keys_and_invalidation(self):
        self.assertEqual(self.execute(1, cache=1)[2]['cache_hit'], 0)
        self.assertEqual(self.execute(1, cache=1)[2]['cache_hit'], 1)
        self.assertEqual(self.execute(2, cache=1)[2]['cache_hit'], 0)
        self.assertEqual(self.execute(4, parameter=1, cache=1)[2]['cache_hit'], 0)
        self.assertEqual(self.execute(4, parameter=2, cache=1)[2]['cache_hit'], 0)
        self.payload = b'\0' * 8192
        self.e += 1
        self.assertEqual(self.c.put(0, self.e, self.payload)[0], 0)
        status, result, stats = self.execute(1, cache=1)
        self.assertEqual((status, stats['cache_hit']), (0, 0))
        self.assertEqual(zlib.decompress(result), self.payload)

    def test_limits_and_unknown_kernel(self):
        for kwargs in ({'limit': 4}, {'limit': 8192}):
            self.assertEqual(self.execute(1, **kwargs)[0], 5)
        self.assertEqual(self.execute(99)[0], 1)
        self.assertEqual(self.execute(1, cache=2)[0], 1)
        self.assertEqual(self.execute(1, limit=OUTPUT_LIMIT + 1)[0], 1)
        self.assertEqual(self.c.execute(1, 8192, self.e, 0)[0], 1)
        self.assertEqual(self.c.execute(8 * SLOT, 8192, self.e, 0)[0], 1)
        self.assertEqual(self.c.execute(2**64 - SLOT, 8192, self.e, 0)[0], 1)
        self.assertEqual(self.c.execute(7 * SLOT, SLOT, self.e, 0)[0], 1)
        self.assertEqual(self.c.execute(6 * SLOT, 8192, self.e, 0)[0], 3)
        self.assertEqual(self.execute(0)[0], 0)  # Error frames preserve framing.

    def test_cached_capacity(self):
        self.execute(0, cache=1)
        self.assertEqual(self.execute(0, cache=1, limit=64)[0], 5)

    def test_truncated_upload_not_published(self):
        other = Client('127.0.0.1', self.server.port)
        other.send(REQUEST.pack(64, 0, 8192, time.monotonic_ns(), 0,
                                self.e + 1, bytes(64)) + b'partial')
        other.close()
        status, result, _ = self.execute(0)
        self.assertEqual((status, result), (0, self.payload))

    def test_snapshot_during_publication(self):
        errors = []
        barrier = threading.Barrier(2)
        def writer():
            c = Client('127.0.0.1', self.server.port)
            barrier.wait()
            for i in range(1, 12):
                data = bytes([i]) * 8192
                if c.put(0, self.e + i, data)[0] != 0:
                    errors.append('write failed')
            c.close()
        thread = threading.Thread(target=writer)
        thread.start()
        barrier.wait()
        for i in range(1, 12):
            status, output, _ = self.c.execute(0, 8192, self.e + i, 0, cache=1)
            if status == 0 and output != bytes([i]) * 8192:
                errors.append('torn snapshot')
            elif status not in (0, 2):
                errors.append('unexpected status')
        thread.join()
        self.assertFalse(errors, errors)
        self.assertEqual(self.c.execute(0, 8192, self.e + 11, 0)[1], bytes([11]) * 8192)

    def test_compiler_binding_and_rejection(self):
        for task in ('fetch', 'compressible', 'checksum', 'sum', 'filter'):
            _, plan = make_plan(task, 4096)
            self.assertEqual(bind(plan)[1], 4096)
            broken = copy.deepcopy(plan)
            broken['edges'][0]['actions'].append('quantize')
            with self.assertRaises(ValueError):
                bind(broken)
            broken = copy.deepcopy(plan)
            broken['edges'][0]['properties']['ownership'] = 'shared'
            with self.assertRaises(ValueError):
                bind(broken)


if __name__ == '__main__':
    unittest.main(verbosity=2)
