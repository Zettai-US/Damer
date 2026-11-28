#include "nic_compute.h"
#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <vector>

static void require(bool value, const char *message) {
    if (!value) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

int main() {
    NicExecutor executor;
    std::vector<uint8_t> backing(NIC_SLOT_BYTES, 7);
    int reads = 0;
    auto read = [&](uint64_t, uint8_t *p, size_t n, uint64_t &lines) {
        ++reads;
        std::copy_n(backing.data(), n, p);
        lines = (n + 63) / 64;
        return true;
    };
    auto write = [&](uint64_t, const uint8_t *p, size_t n, uint64_t &lines) {
        std::copy_n(p, n, backing.data());
        lines = (n + 63) / 64;
        return true;
    };
    std::vector<uint8_t> input(1024, 3);
    require(executor.put(0, 1, input, write).status == 0, "publish");
    require(executor.execute(0, 1024, 1, NIC_MOVE, 0, 1, 1024, read).status == 0, "fill");
    require(executor.execute(0, 1024, 1, NIC_MOVE, 0, 1, 1024, read).cache_hit == 1, "hit");
    require(reads == 1, "hit reread source");
    auto fail_write = [](uint64_t, const uint8_t *, size_t, uint64_t &) { return false; };
    require(executor.put(0, 2, input, fail_write).status == 4, "failed publication");
    require(executor.execute(0, 1024, 1, NIC_MOVE, 0, 1, 1024, read).status == 2, "old version visible");
    require(executor.execute(0, 1024, 2, NIC_MOVE, 0, 1, 1024, read).status == 2, "failed version visible");
    require(executor.put(0, 2, input, write).status == 2, "poisoned epoch reused");
    require(executor.put(0, 3, input, write).status == 0, "recovery publication");
    auto fail_read = [](uint64_t, uint8_t *, size_t, uint64_t &) { return false; };
    require(executor.execute(0, 1024, 3, NIC_MOVE, 0, 1, 1024, fail_read).status == 4, "read failure");
    require(executor.execute(0, 1024, 3, NIC_MOVE, 0, 1, 1024, read).cache_hit == 0, "failed read cached");
    input.resize(NIC_SLOT_BYTES, 3);
    for (uint64_t i = 0; i < 4; ++i) {
        require(executor.put(i * NIC_SLOT_BYTES, 4, input, write).status == 0, "budget publication");
        require(executor.execute(i * NIC_SLOT_BYTES, input.size(), 4, NIC_MOVE, 0, 1, NIC_OUTPUT_BYTES, read).status ==
                    0,
                "budget fill");
    }
    require(executor.put(4 * NIC_SLOT_BYTES, 4, input, write).status == 0, "fifth publication");
    require(executor.execute(4 * NIC_SLOT_BYTES, input.size(), 4, NIC_MOVE, 0, 1, NIC_OUTPUT_BYTES, read).status == 7,
            "unbounded cache");
    require(executor.execute(0, input.size(), 4, NIC_SUM64, 0, 1, NIC_OUTPUT_BYTES, read).status == 0, "shrink cache");
    require(executor.execute(NIC_SLOT_BYTES, input.size(), 4, NIC_SUM64, 0, 1, NIC_OUTPUT_BYTES, read).status == 0,
            "shrink second cache");
    require(executor.execute(4 * NIC_SLOT_BYTES, input.size(), 4, NIC_MOVE, 0, 1, NIC_OUTPUT_BYTES, read).status == 0,
            "reuse cache budget");
    std::cout << "NIC executor failure, version, and cache-budget tests passed\n";
}
