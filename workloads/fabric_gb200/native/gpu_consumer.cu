// GPU consumer endpoint: a transferred payload must become a device-resident
// result. The bulk baseline's sum/filter run here as CUDA kernels; validation
// reads the result back from device memory.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cuda_runtime.h>

namespace {
constexpr uint32_t MOVE = 0, SUM64 = 3, FILTER32 = 4;
constexpr uint64_t CHUNK = 1024; // Words handled sequentially by one thread.

uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

__global__ void chunk_sum(const uint64_t *in, uint64_t words, uint64_t *partial) {
    uint64_t chunk = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    uint64_t begin = chunk * CHUNK;
    if (begin >= words)
        return;
    uint64_t end = begin + CHUNK < words ? begin + CHUNK : words;
    uint64_t sum = 0; // Modulo 2^64, as in the CPU kernel.
    for (uint64_t i = begin; i < end; ++i)
        sum += in[i];
    partial[chunk] = sum;
}
__global__ void total_sum(const uint64_t *partial, uint64_t chunks, uint64_t *out) {
    uint64_t sum = 0;
    for (uint64_t i = 0; i < chunks; ++i)
        sum += partial[i];
    out[0] = sum;
}
__global__ void chunk_count(const uint32_t *in, uint64_t words, uint32_t bound, uint64_t *counts) {
    uint64_t chunk = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    uint64_t begin = chunk * CHUNK;
    if (begin >= words)
        return;
    uint64_t end = begin + CHUNK < words ? begin + CHUNK : words;
    uint64_t count = 0;
    for (uint64_t i = begin; i < end; ++i)
        count += in[i] < bound;
    counts[chunk] = count;
}
// Exclusive scan in place; the total lands in counts[chunks].
__global__ void scan_counts(uint64_t *counts, uint64_t chunks) {
    uint64_t offset = 0;
    for (uint64_t i = 0; i < chunks; ++i) {
        uint64_t count = counts[i];
        counts[i] = offset;
        offset += count;
    }
    counts[chunks] = offset;
}
// Order-preserving compaction: each chunk writes at its scanned offset.
__global__ void chunk_compact(const uint32_t *in, uint64_t words, uint32_t bound, const uint64_t *offsets,
                              uint32_t *out) {
    uint64_t chunk = blockIdx.x * (uint64_t)blockDim.x + threadIdx.x;
    uint64_t begin = chunk * CHUNK;
    if (begin >= words)
        return;
    uint64_t end = begin + CHUNK < words ? begin + CHUNK : words;
    uint64_t at = offsets[chunk];
    for (uint64_t i = begin; i < end; ++i)
        if (in[i] < bound)
            out[at++] = in[i];
}
} // namespace

struct Consumer {
    int device = -1;
    uint64_t capacity = 0, result_bytes = 0;
    cudaStream_t stream = nullptr;
    uint8_t *staging = nullptr, *readback = nullptr; // Pinned host buffers.
    uint8_t *input = nullptr, *output = nullptr;     // Device buffers.
    uint64_t *scratch = nullptr;                     // Per-chunk partials, counts, and offsets.
    uint64_t *scalar = nullptr;                      // Pinned.
    bool result_in_output = false, has_result = false;
};

extern "C" {
int dgc_device_count() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess ? count : -1;
}

int dgc_device_info(int device, char *name, int capacity, int *major, int *minor, uint64_t *memory) {
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, device) != cudaSuccess)
        return 1;
    snprintf(name, capacity, "%s", p.name);
    *major = p.major;
    *minor = p.minor;
    *memory = p.totalGlobalMem;
    return 0;
}

void dgc_destroy(Consumer *c) {
    if (!c)
        return;
    if (c->device >= 0 && cudaSetDevice(c->device) == cudaSuccess) {
        if (c->stream)
            cudaStreamDestroy(c->stream);
        cudaFreeHost(c->staging);
        cudaFreeHost(c->readback);
        cudaFreeHost(c->scalar);
        cudaFree(c->input);
        cudaFree(c->output);
        cudaFree(c->scratch);
    }
    delete c;
}

Consumer *dgc_create(int device, uint64_t capacity) {
    if (!capacity || capacity % 8 || cudaSetDevice(device) != cudaSuccess)
        return nullptr;
    auto *c = new Consumer;
    c->device = device;
    c->capacity = capacity;
    uint64_t chunks = capacity / 4 / CHUNK + 2;
    bool ok = cudaStreamCreate(&c->stream) == cudaSuccess &&
              cudaHostAlloc((void **)&c->staging, capacity, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void **)&c->readback, capacity, cudaHostAllocDefault) == cudaSuccess &&
              cudaHostAlloc((void **)&c->scalar, 8, cudaHostAllocDefault) == cudaSuccess &&
              cudaMalloc((void **)&c->input, capacity) == cudaSuccess &&
              cudaMalloc((void **)&c->output, capacity) == cudaSuccess &&
              cudaMalloc((void **)&c->scratch, chunks * 8) == cudaSuccess;
    if (!ok) {
        dgc_destroy(c);
        return nullptr;
    }
    return c;
}

uint8_t *dgc_staging(Consumer *c) { return c->staging; }
uint8_t *dgc_readback_buffer(Consumer *c) { return c->readback; }
uint64_t dgc_result_bytes(Consumer *c) { return c->result_bytes; }

// Copies staging[0, bytes) to the device and leaves the kernel's result there.
int dgc_consume(Consumer *c, uint32_t kernel, uint64_t bytes, uint64_t parameter, uint64_t *result_bytes,
                uint64_t *scalar, uint64_t *copy_ns, uint64_t *kernel_ns) {
    *result_bytes = *scalar = *copy_ns = *kernel_ns = 0;
    c->result_bytes = 0;
    c->has_result = false; // A failed call never leaves a stale result visible.
    if ((!bytes && kernel != MOVE) || bytes > c->capacity || (kernel != MOVE && kernel != SUM64 && kernel != FILTER32) ||
        (kernel == SUM64 && bytes % 8) || (kernel == FILTER32 && (bytes % 4 || parameter > UINT32_MAX)))
        return 1;
    if (cudaSetDevice(c->device) != cudaSuccess)
        return 2;
    uint64_t start = now_ns();
    if (bytes && (cudaMemcpyAsync(c->input, c->staging, bytes, cudaMemcpyHostToDevice, c->stream) != cudaSuccess ||
                  cudaStreamSynchronize(c->stream) != cudaSuccess))
        return 3;
    *copy_ns = now_ns() - start;
    start = now_ns();
    uint64_t produced = bytes;
    c->result_in_output = kernel != MOVE;
    if (kernel != MOVE) {
        uint64_t words = bytes / (kernel == SUM64 ? 8 : 4);
        uint64_t chunks = (words + CHUNK - 1) / CHUNK;
        unsigned threads = 128, blocks = (unsigned)((chunks + threads - 1) / threads);
        if (kernel == SUM64) {
            chunk_sum<<<blocks, threads, 0, c->stream>>>((const uint64_t *)c->input, words, c->scratch);
            total_sum<<<1, 1, 0, c->stream>>>(c->scratch, chunks, (uint64_t *)c->output);
            if (cudaMemcpyAsync(c->scalar, c->output, 8, cudaMemcpyDeviceToHost, c->stream) != cudaSuccess)
                return 4;
        } else {
            chunk_count<<<blocks, threads, 0, c->stream>>>((const uint32_t *)c->input, words, (uint32_t)parameter,
                                                          c->scratch);
            scan_counts<<<1, 1, 0, c->stream>>>(c->scratch, chunks);
            chunk_compact<<<blocks, threads, 0, c->stream>>>((const uint32_t *)c->input, words, (uint32_t)parameter,
                                                            c->scratch, (uint32_t *)c->output);
            if (cudaMemcpyAsync(c->scalar, c->scratch + chunks, 8, cudaMemcpyDeviceToHost, c->stream) !=
                cudaSuccess)
                return 4;
        }
        if (cudaStreamSynchronize(c->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess)
            return 5;
        if (kernel == SUM64) {
            produced = 8;
            *scalar = *c->scalar;
        } else {
            produced = *c->scalar * 4;
        }
    }
    *kernel_ns = now_ns() - start;
    c->result_bytes = *result_bytes = produced;
    c->has_result = true;
    return 0;
}

// Copies the device-resident result into the pinned readback buffer.
int dgc_readback(Consumer *c, uint64_t *bytes, uint64_t *copy_ns) {
    *bytes = *copy_ns = 0;
    if (!c->has_result)
        return 1;
    if (cudaSetDevice(c->device) != cudaSuccess)
        return 2;
    uint64_t start = now_ns();
    if (c->result_bytes &&
        (cudaMemcpyAsync(c->readback, c->result_in_output ? c->output : c->input, c->result_bytes,
                         cudaMemcpyDeviceToHost, c->stream) != cudaSuccess ||
         cudaStreamSynchronize(c->stream) != cudaSuccess))
        return 3;
    *copy_ns = now_ns() - start;
    *bytes = c->result_bytes;
    return 0;
}
}
