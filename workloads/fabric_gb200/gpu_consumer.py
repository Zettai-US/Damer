"""ctypes binding for the CUDA consumer endpoint."""
import ctypes

u64 = ctypes.c_uint64
u64p = ctypes.POINTER(u64)


class GpuLibrary:
    def __init__(self, path):
        lib = self.lib = ctypes.CDLL(str(path))
        lib.dgc_device_count.restype = ctypes.c_int
        lib.dgc_device_info.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int,
                                        ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int), u64p]
        lib.dgc_create.argtypes = [ctypes.c_int, u64]
        lib.dgc_create.restype = ctypes.c_void_p
        lib.dgc_destroy.argtypes = [ctypes.c_void_p]
        lib.dgc_destroy.restype = None
        for name in ('dgc_staging', 'dgc_readback_buffer'):
            getattr(lib, name).argtypes = [ctypes.c_void_p]
            getattr(lib, name).restype = ctypes.c_void_p
        lib.dgc_consume.argtypes = [ctypes.c_void_p, ctypes.c_uint32, u64, u64, u64p, u64p, u64p, u64p]
        lib.dgc_readback.argtypes = [ctypes.c_void_p, u64p, u64p]

    def device_count(self):
        count = self.lib.dgc_device_count()
        if count < 0:
            raise RuntimeError('CUDA runtime is unavailable')
        return count

    def device_info(self, index):
        name = ctypes.create_string_buffer(256)
        major, minor, memory = ctypes.c_int(), ctypes.c_int(), u64()
        if self.lib.dgc_device_info(index, name, 256, ctypes.byref(major), ctypes.byref(minor),
                                    ctypes.byref(memory)):
            raise RuntimeError(f'Cannot query CUDA device {index}')
        return {'index': index, 'name': name.value.decode(),
                'compute_capability': f'{major.value}.{minor.value}', 'memory_bytes': memory.value}


class GpuConsumer:
    """Pinned staging buffer, device buffers, and one stream on one GPU."""
    def __init__(self, library, device, capacity):
        self.lib = library.lib
        self.device = device
        self.handle = self.lib.dgc_create(device, capacity)
        if not self.handle:
            raise RuntimeError(f'Cannot allocate consumer buffers on CUDA device {device}')
        view = lambda address: memoryview((ctypes.c_ubyte * capacity).from_address(address)).cast('B')
        self.staging = view(self.lib.dgc_staging(self.handle))
        self._readback = view(self.lib.dgc_readback_buffer(self.handle))

    def close(self):
        if self.handle:
            self.staging.release()
            self._readback.release()
            self.lib.dgc_destroy(self.handle)
            self.handle = None

    def consume(self, kernel, size, parameter=0):
        """Move staging[:size] to the device and leave the kernel's result there."""
        count, scalar, copy_ns, kernel_ns = u64(), u64(), u64(), u64()
        status = self.lib.dgc_consume(self.handle, kernel, size, parameter, ctypes.byref(count),
                                      ctypes.byref(scalar), ctypes.byref(copy_ns), ctypes.byref(kernel_ns))
        if status:
            raise RuntimeError(f'GPU consume status {status}')
        return count.value, scalar.value, copy_ns.value, kernel_ns.value

    def readback(self):
        """Return the device-resident result as host bytes for validation."""
        count, copy_ns = u64(), u64()
        status = self.lib.dgc_readback(self.handle, ctypes.byref(count), ctypes.byref(copy_ns))
        if status:
            raise RuntimeError(f'GPU readback status {status}')
        return self._readback[:count.value], copy_ns.value
