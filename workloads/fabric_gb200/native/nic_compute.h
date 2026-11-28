// Functional computational-NIC executor; wall time is not hardware timing.
#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <vector>

constexpr uint8_t OP_NIC_PUT = 64;
constexpr uint8_t OP_NIC_EXEC = 65;
constexpr uint64_t NIC_SLOT_BYTES = 8ULL << 20;
constexpr uint64_t NIC_OUTPUT_BYTES = 9ULL << 20;
enum NicKernel : uint32_t { NIC_MOVE, NIC_ZLIB, NIC_CRC32, NIC_SUM64, NIC_FILTER32 };
struct NicResult {
    uint8_t status = 0;
    uint64_t input_bytes = 0, lines = 0, read_ns = 0, kernel_ns = 0;
    uint64_t scalar = 0, epoch = 0, cache_hit = 0;
    std::vector<uint8_t> output;
};
using NicRead = std::function<bool(uint64_t, uint8_t *, size_t, uint64_t &)>;
using NicWrite = std::function<bool(uint64_t, const uint8_t *, size_t, uint64_t &)>;
uint64_t nic_now_ns();
bool nic_kernel_valid(uint64_t op, uint64_t bytes, uint64_t parameter);

// This same function is linked into the server and the host-reference library.
extern "C" int nic_transform(uint32_t op, const uint8_t *input, uint64_t bytes, uint64_t parameter, uint8_t *output,
                             uint64_t capacity, uint64_t *output_bytes, uint64_t *scalar);

class NicExecutor {
    struct Object {
        std::shared_mutex mutex;
        std::mutex cache_mutex;
        uint64_t epoch = 0, bytes = 0;
        bool ready = false, cached = false;
        uint64_t cache_op = 0, cache_parameter = 0, cache_scalar = 0;
        std::vector<uint8_t> cache;
    };
    std::mutex registry_mutex_, budget_mutex_;
    std::map<uint64_t, std::shared_ptr<Object>> objects_;
    uint64_t cache_bytes_ = 0;
    static constexpr uint64_t cache_budget_ = 32ULL << 20;
    std::shared_ptr<Object> object(uint64_t address, bool create);

public:
    NicResult put(uint64_t address, uint64_t epoch, const std::vector<uint8_t> &input, const NicWrite &write);
    NicResult execute(uint64_t address, uint64_t bytes, uint64_t epoch, uint64_t op, uint64_t parameter, uint64_t flags,
                      uint64_t output_limit, const NicRead &read);
};
