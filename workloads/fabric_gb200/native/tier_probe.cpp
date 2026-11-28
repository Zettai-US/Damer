// Device-level cost of reading and writing one object in each memory tier.
// A cold access follows an explicit cache-line flush of the object, so it is
// served by the memory device; a warm access immediately repeats it. Tiers are
// interleaved within every repetition so that they share ambient load.
#include "tier_memory.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <random>

#if defined(__x86_64__)
#include <emmintrin.h>
static void flush(const uint8_t *p, uint64_t n) {
    for (uint64_t i = 0; i < n; i += 64)
        _mm_clflush(p + i);
    _mm_mfence();
}
#elif defined(__aarch64__)
static void flush(const uint8_t *p, uint64_t n) {
    for (uint64_t i = 0; i < n; i += 64)
        asm volatile("dc civac, %0" : : "r"(p + i) : "memory");
    asm volatile("dsb ish" : : : "memory");
}
#else
#error "tier_probe needs a user-level cache-line flush for this architecture"
#endif

static uint64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}
static void quantiles(std::vector<uint64_t> v, const char *name, bool last) {
    std::sort(v.begin(), v.end());
    auto at = [&](double q) { return static_cast<unsigned long long>(v[static_cast<size_t>(q * (v.size() - 1))]); };
    printf("\"%s\":[%llu,%llu,%llu]%s", name, at(.5), at(.1), at(.9), last ? "" : ",");
}

int main(int argc, char **argv) {
    std::vector<int> nodes;
    uint64_t capacity = 64ULL << 20;
    int repeats = 200;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a.rfind("--numa-nodes=", 0) == 0) {
            for (size_t at = 13; at < a.size(); at = a.find(',', at) == std::string::npos ? a.size() : a.find(',', at) + 1)
                nodes.push_back(atoi(a.c_str() + at));
        } else if (a.rfind("--repeats=", 0) == 0) {
            repeats = atoi(a.c_str() + 10);
        } else {
            fprintf(stderr, "usage: tier_probe --numa-nodes=A,B [--repeats=N]\n");
            return 2;
        }
    }
    if (nodes.empty() || repeats < 1)
        return 2;
    std::vector<uint8_t *> stores;
    std::vector<std::map<int, uint64_t>> placed(nodes.size());
    for (size_t t = 0; t < nodes.size(); ++t) {
        uint8_t *base = tier_map(capacity, nodes[t], placed[t]);
        if (!base)
            return 1;
        stores.push_back(base);
    }
    const uint64_t sizes[] = {4096, 65536, 1 << 20, 8 << 20};
    std::vector<uint8_t> local(8 << 20);
    std::mt19937_64 rng(20261128);
    for (auto &b : local)
        b = rng();
    printf("{\"capacity\":%llu,\"repeats\":%d,\"quantiles\":\"median,p10,p90 in ns\",\"tiers\":[",
           static_cast<unsigned long long>(capacity), repeats);
    for (size_t t = 0; t < nodes.size(); ++t)
        printf("{\"node\":%d,\"pages_by_node\":%s}%s", nodes[t], tier_placement_json(placed[t]).c_str(),
               t + 1 < nodes.size() ? "," : "");
    printf("],\"sizes\":{");
    for (size_t s = 0; s < 4; ++s) {
        uint64_t n = sizes[s];
        // [tier][metric]: cold read, warm read, cold write, warm write.
        std::vector<std::vector<std::vector<uint64_t>>> ns(nodes.size(), std::vector<std::vector<uint64_t>>(4));
        std::vector<size_t> order(nodes.size());
        for (size_t t = 0; t < order.size(); ++t)
            order[t] = t;
        uint64_t sink = 0;
        for (int r = -8; r < repeats; ++r) { // Negative repetitions warm up and are dropped.
            std::shuffle(order.begin(), order.end(), rng);
            uint64_t offset = (rng() % (capacity / n)) * n;
            for (size_t t : order) {
                uint8_t *object = stores[t] + offset;
                uint64_t sample[4];
                flush(object, n);
                uint64_t start = now_ns();
                memcpy(object, local.data(), n);
                sample[2] = now_ns() - start;
                start = now_ns();
                memcpy(object, local.data(), n);
                sample[3] = now_ns() - start;
                flush(object, n);
                start = now_ns();
                memcpy(local.data(), object, n);
                sample[0] = now_ns() - start;
                start = now_ns();
                memcpy(local.data(), object, n);
                sample[1] = now_ns() - start;
                sink += local[n / 2];
                if (r >= 0)
                    for (int m = 0; m < 4; ++m)
                        ns[t][m].push_back(sample[m]);
            }
        }
        printf("\"%llu\":[", static_cast<unsigned long long>(n));
        for (size_t t = 0; t < nodes.size(); ++t) {
            printf("{\"node\":%d,", nodes[t]);
            const char *names[] = {"cold_read_ns", "warm_read_ns", "cold_write_ns", "warm_write_ns"};
            for (int m = 0; m < 4; ++m)
                quantiles(ns[t][m], names[m], m == 3);
            printf("}%s", t + 1 < nodes.size() ? "," : "");
        }
        printf("]%s", s < 3 ? "," : "");
        if (sink == ~0ULL) // Keep the copies observable.
            fprintf(stderr, "\n");
    }
    printf("}}\n");
}
