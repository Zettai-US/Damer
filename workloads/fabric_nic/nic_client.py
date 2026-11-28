"""Bulk CXLMemSim TCP extension. Functional execution, not a NIC timing model."""
import ctypes
import socket
import struct
import time

REQUEST = struct.Struct('<BQQQQQ64s')
RESPONSE = struct.Struct('<BQQ64s')
INFO = struct.Struct('<BQQQ256s')
FIELDS = struct.Struct('<8Q')
SLOT = 8 << 20
OUTPUT_LIMIT = 9 << 20
MOVE, ZLIB, CRC32, SUM64, FILTER32 = range(5)


class Client:
    def __init__(self, host, port):
        self.socket = socket.create_connection((host, port), timeout=60)
        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.tx = self.rx = 0

    def close(self):
        self.socket.close()

    def receive(self, count):
        parts = bytearray(count)
        view = memoryview(parts)
        done = 0
        while done < count:
            n = self.socket.recv_into(view[done:])
            if not n:
                raise EOFError('CXLMemSim closed a partial frame')
            done += n
        self.rx += count
        return bytes(parts)

    def send(self, data):
        self.socket.sendall(data)
        self.tx += len(data)

    def info(self):
        self.send(REQUEST.pack(2, 0, 0, time.monotonic_ns(), 0, 0, bytes(64)))
        return INFO.unpack(self.receive(INFO.size))

    def command(self, opcode, address, size, epoch, kernel=0, parameter=0,
                cache=0, limit=OUTPUT_LIMIT, payload=b''):
        args = FIELDS.pack(parameter, cache, limit, 0, 0, 0, 0, 0)
        # Keep header and upload in a single send to avoid deliberate framing skew.
        self.send(REQUEST.pack(opcode, address, size, time.monotonic_ns(),
                               kernel, epoch, args) + payload)
        status, model_ns, count, data = RESPONSE.unpack(self.receive(RESPONSE.size))
        names = ('input_bytes', 'output_bytes', 'lines', 'read_ns', 'kernel_ns',
                 'scalar', 'epoch', 'cache_hit')
        stats = dict(zip(names, FIELDS.unpack(data)))
        if count != stats['output_bytes'] or count > OUTPUT_LIMIT:
            raise ValueError('Invalid bounded output frame')
        output = self.receive(count)
        return status, output, stats

    def put(self, address, epoch, payload):
        return self.command(64, address, len(payload), epoch, payload=payload)

    def execute(self, address, size, epoch, kernel, parameter=0, cache=0,
                limit=OUTPUT_LIMIT):
        return self.command(65, address, size, epoch, kernel, parameter, cache, limit)


class NativeKernel:
    """Same native implementation as the server; independent oracles live in tests."""
    def __init__(self, library):
        self.library = ctypes.CDLL(str(library))
        self.fn = self.library.nic_transform
        self.fn.argtypes = [ctypes.c_uint32, ctypes.c_char_p, ctypes.c_uint64,
                           ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64,
                           ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64)]
        self.fn.restype = ctypes.c_int
        self.output = ctypes.create_string_buffer(OUTPUT_LIMIT)

    def transform(self, kernel, payload, parameter=0):
        count, scalar = ctypes.c_uint64(), ctypes.c_uint64()
        status = self.fn(kernel, payload, len(payload), parameter, self.output,
                         OUTPUT_LIMIT, ctypes.byref(count), ctypes.byref(scalar))
        if status:
            raise RuntimeError(f'Native kernel status {status}')
        return ctypes.string_at(self.output, count.value), scalar.value
