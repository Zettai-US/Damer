// Process memory bound to one NUMA node, with the kernel's report of where it landed.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <vector>

// Reports where the kernel actually placed a mapping; -1 counts unqueryable pages.
inline std::map<int, uint64_t> tier_placement(uint8_t *base, uint64_t bytes) {
    uint64_t page = sysconf(_SC_PAGESIZE), count = bytes / page;
    std::vector<void *> pages(count);
    std::vector<int> status(count, -1);
    for (uint64_t i = 0; i < count; ++i)
        pages[i] = base + i * page;
    std::map<int, uint64_t> nodes;
    if (syscall(SYS_move_pages, 0, count, pages.data(), nullptr, status.data(), 0) != 0) {
        nodes[-1] = count;
        return nodes;
    }
    for (int s : status)
        ++nodes[s < 0 ? -1 : s];
    return nodes;
}

// Maps and faults in `bytes` on `node` (any node when negative). Fails closed:
// a tier label must describe where the bytes are.
inline uint8_t *tier_map(uint64_t bytes, int node, std::map<int, uint64_t> &nodes) {
    constexpr int bind_policy = 2;  // MPOL_BIND
    constexpr unsigned strict = 1;  // MPOL_MF_STRICT
    void *mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mapping == MAP_FAILED || node >= 1024) {
        perror("mmap");
        return nullptr;
    }
    auto *base = static_cast<uint8_t *>(mapping);
    if (node >= 0) {
        unsigned long mask[16] = {};
        mask[node / (8 * sizeof(long))] = 1UL << (node % (8 * sizeof(long)));
        if (syscall(SYS_mbind, base, bytes, bind_policy, mask, 8 * sizeof(mask) + 1, strict) != 0) {
            perror("mbind");
            return nullptr;
        }
    }
    memset(base, 0, bytes); // Fault every page in under the binding.
    nodes = tier_placement(base, bytes);
    if (node >= 0 && (nodes.size() != 1 || nodes.begin()->first != node)) {
        fprintf(stderr, "mapping is not resident on NUMA node %d\n", node);
        return nullptr;
    }
    return base;
}

inline std::string tier_placement_json(const std::map<int, uint64_t> &nodes) {
    std::string out;
    for (auto &[n, pages] : nodes)
        out += (out.empty() ? "" : ",") + ("\"" + std::to_string(n) + "\":" + std::to_string(pages));
    return "{" + out + "}";
}
