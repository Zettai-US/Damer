#include "nic_compute.h"
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <limits>
#include <zlib.h>

static_assert(std::endian::native == std::endian::little,
              "The experimental TCP descriptor ABI currently requires little endian hosts");

uint64_t nic_now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
bool nic_kernel_valid(uint64_t op, uint64_t bytes, uint64_t parameter) {
    return bytes && bytes <= NIC_SLOT_BYTES && op <= NIC_FILTER32 && (op != NIC_SUM64 || bytes % 8 == 0) &&
           (op != NIC_FILTER32 || (bytes % 4 == 0 && parameter <= UINT32_MAX));
}
extern "C" int nic_transform(uint32_t op, const uint8_t *input, uint64_t bytes, uint64_t parameter, uint8_t *output,
                             uint64_t capacity, uint64_t *output_bytes, uint64_t *scalar) {
    *output_bytes = 0;
    *scalar = 0;
    if (!nic_kernel_valid(op, bytes, parameter))
        return 1;
    uint64_t needed = op == NIC_ZLIB ? compressBound(bytes) : (op == NIC_SUM64 ? 8 : bytes);
    if (capacity < needed)
        return 2;
    if (op == NIC_ZLIB) {
        uLongf length = capacity;
        if (compress2(output, &length, input, bytes, 1) != Z_OK)
            return 3;
        *output_bytes = length;
    } else if (op == NIC_SUM64) {
        uint64_t sum = 0, word;
        for (uint64_t i = 0; i < bytes; i += 8) {
            std::memcpy(&word, input + i, 8);
            sum += word; // Deliberately modulo 2^64, identical on both paths.
        }
        std::memcpy(output, &sum, 8);
        *output_bytes = 8;
        *scalar = sum;
    } else if (op == NIC_FILTER32) {
        uint32_t word;
        for (uint64_t i = 0; i < bytes; i += 4) {
            std::memcpy(&word, input + i, 4);
            if (word < parameter) {
                std::memcpy(output + *output_bytes, input + i, 4);
                *output_bytes += 4;
            }
        }
    } else {
        std::memcpy(output, input, bytes);
        *output_bytes = bytes;
        if (op == NIC_CRC32)
            *scalar = crc32(0, input, bytes);
    }
    return 0;
}

std::shared_ptr<NicExecutor::Object> NicExecutor::object(uint64_t address, bool create) {
    std::lock_guard lock(registry_mutex_);
    auto it = objects_.find(address);
    if (it != objects_.end())
        return it->second;
    if (!create || objects_.size() >= 64)
        return nullptr;
    auto value = std::make_shared<Object>();
    objects_.emplace(address, value);
    return value;
}

NicResult NicExecutor::put(uint64_t address, uint64_t epoch, const std::vector<uint8_t> &input, const NicWrite &write) {
    NicResult r;
    if (address % NIC_SLOT_BYTES || !epoch || input.empty() || input.size() > NIC_SLOT_BYTES) {
        r.status = 1;
        return r;
    }
    auto o = object(address, true);
    if (!o) {
        r.status = 7;
        return r;
    }
    std::unique_lock pin(o->mutex);
    if (epoch <= o->epoch) {
        r.status = 2;
        return r;
    }
    // Once mutation starts, neither a failed write nor an old cache can publish.
    o->ready = false;
    o->epoch = epoch;
    {
        std::lock_guard budget(budget_mutex_);
        cache_bytes_ -= o->cache.size();
        o->cache.clear();
        o->cache.shrink_to_fit();
        o->cached = false;
    }
    auto start = nic_now_ns();
    if (!write(address, input.data(), input.size(), r.lines)) {
        r.status = 4;
        return r;
    }
    r.read_ns = nic_now_ns() - start;
    o->bytes = input.size();
    o->ready = true; // Publication follows all cacheline writes.
    r.input_bytes = input.size();
    r.epoch = epoch;
    return r;
}

NicResult NicExecutor::execute(uint64_t address, uint64_t bytes, uint64_t epoch, uint64_t op, uint64_t parameter,
                               uint64_t flags, uint64_t output_limit, const NicRead &read) {
    NicResult r;
    if (address % NIC_SLOT_BYTES || !nic_kernel_valid(op, bytes, parameter) || flags > 1 || !output_limit ||
        output_limit > NIC_OUTPUT_BYTES) {
        r.status = 1;
        return r;
    }
    auto o = object(address, false);
    if (!o) {
        r.status = 3;
        return r;
    }
    std::shared_lock pin(o->mutex); // PUT waits until the source snapshot is finished.
    if (!o->ready || o->epoch != epoch || o->bytes != bytes) {
        r.status = 2;
        return r;
    }
    r.input_bytes = bytes;
    r.epoch = epoch;
    std::unique_lock cache(o->cache_mutex, std::defer_lock);
    if (flags) {
        cache.lock();
        if (o->cached && o->cache_op == op && o->cache_parameter == parameter) {
            if (o->cache.size() > output_limit) {
                r.status = 5;
                return r;
            }
            r.output = o->cache;
            r.scalar = o->cache_scalar;
            r.cache_hit = 1;
            return r;
        }
    }
    uint64_t bound = op == NIC_ZLIB ? compressBound(bytes) : (op == NIC_SUM64 ? 8 : bytes);
    if (bound > output_limit) {
        r.status = 5;
        return r;
    }
    std::vector<uint8_t> input(bytes);
    auto start = nic_now_ns();
    if (!read(address, input.data(), bytes, r.lines)) {
        r.status = 4;
        return r;
    }
    r.read_ns = nic_now_ns() - start;
    r.output.resize(bound);
    uint64_t actual = 0;
    start = nic_now_ns();
    r.status = nic_transform(op, input.data(), bytes, parameter, r.output.data(), bound, &actual, &r.scalar);
    r.kernel_ns = nic_now_ns() - start;
    if (r.status) {
        r.output.clear();
        return r;
    }
    r.output.resize(actual);
    if (flags) {
        std::lock_guard budget(budget_mutex_);
        if (cache_bytes_ - o->cache.size() + actual > cache_budget_) {
            r.status = 7;
            r.output.clear();
            return r;
        }
        cache_bytes_ = cache_bytes_ - o->cache.size() + actual;
        // Replacing a large result with a small one must release its capacity.
        std::vector<uint8_t>(r.output).swap(o->cache);
        o->cache_op = op;
        o->cache_parameter = parameter;
        o->cache_scalar = r.scalar;
        o->cached = true;
    }
    return r;
}
