// Hardware memory-tier executor. It speaks the bulk frames of the CXLMemSim NIC
// extension, but its backing store is ordinary process memory bound to one NUMA
// node, with no simulator cacheline or coherency bookkeeping.
#include "nic_compute.h"
#include "tier_memory.h"

#include <arpa/inet.h>
#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/prctl.h>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>

#pragma pack(push, 1)
struct Request {
    uint8_t op;
    uint64_t addr, size, timestamp, value, expected;
    uint8_t data[64];
};
struct Response {
    uint8_t status;
    uint64_t latency_ns, old_value;
    uint8_t data[64];
};
struct Info {
    uint8_t status;
    uint64_t base, size, lines;
    char name[256];
};
#pragma pack(pop)
static_assert(sizeof(Request) == 105 && sizeof(Response) == 81 && sizeof(Info) == 281, "wire layout");

constexpr uint8_t OP_INFO = 2;

static uint8_t *store = nullptr;
static uint64_t capacity = 0;
static int node = -1;
static NicExecutor executor;

static bool receive_exact(int fd, void *buffer, size_t bytes) {
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = recv(fd, static_cast<uint8_t *>(buffer) + done, bytes - done, 0);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return false;
        done += n;
    }
    return true;
}
static bool send_exact(int fd, const void *buffer, size_t bytes) {
    size_t done = 0;
    while (done < bytes) {
        ssize_t n = send(fd, static_cast<const uint8_t *>(buffer) + done, bytes - done, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0)
            return false;
        done += n;
    }
    return true;
}

static bool handle(int fd, const Request &req) {
    if (req.op == OP_INFO) {
        Info info{};
        info.size = capacity;
        info.lines = capacity / 64;
        snprintf(info.name, sizeof(info.name), "damer-tier node=%d", node);
        return send_exact(fd, &info, sizeof(info));
    }
    // Reject invalid framing by closing: do not reinterpret leftover PUT bytes.
    if ((req.op != OP_NIC_PUT && req.op != OP_NIC_EXEC) || !req.size || req.size > NIC_SLOT_BYTES)
        return false;
    std::vector<uint8_t> incoming;
    if (req.op == OP_NIC_PUT) {
        incoming.resize(req.size);
        if (!receive_exact(fd, incoming.data(), incoming.size()))
            return false;
    }
    NicResult r;
    if (req.addr >= capacity || req.size > capacity - req.addr || req.addr % NIC_SLOT_BYTES) {
        r.status = 1;
    } else if (req.op == OP_NIC_PUT) {
        r = executor.put(req.addr, req.expected, incoming, [](uint64_t a, const uint8_t *p, size_t n, uint64_t &lines) {
            memcpy(store + a, p, n);
            lines = (n + 63) / 64;
            return true;
        });
    } else {
        uint64_t args[8];
        memcpy(args, req.data, sizeof(args));
        r = executor.execute(req.addr, req.size, req.expected, req.value, args[0], args[1], args[2],
                             [](uint64_t a, uint8_t *p, size_t n, uint64_t &lines) {
                                 memcpy(p, store + a, n);
                                 lines = (n + 63) / 64;
                                 return true;
                             });
    }
    Response resp{};
    resp.status = r.status;
    resp.old_value = r.output.size();
    uint64_t fields[8] = {r.input_bytes, r.output.size(), r.lines, r.read_ns,
                          r.kernel_ns,   r.scalar,        r.epoch, r.cache_hit};
    memcpy(resp.data, fields, sizeof(fields));
    return send_exact(fd, &resp, sizeof(resp)) && (r.output.empty() || send_exact(fd, r.output.data(), r.output.size()));
}

static void serve(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    Request req;
    while (receive_exact(fd, &req, sizeof(req)) && handle(fd, req)) {
    }
    close(fd);
}

int main(int argc, char **argv) {
    std::string bind_address = "127.0.0.1";
    int port = 0;
    uint64_t capacity_mib = 64;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto value = [&](const char *name) -> const char * {
            size_t n = strlen(name);
            return a.compare(0, n, name) == 0 && a.size() > n && a[n] == '=' ? a.c_str() + n + 1 : nullptr;
        };
        if (auto v = value("--port"))
            port = atoi(v);
        else if (auto v = value("--bind"))
            bind_address = v;
        else if (auto v = value("--capacity-mib"))
            capacity_mib = strtoull(v, nullptr, 10);
        else if (auto v = value("--numa-node"))
            node = atoi(v);
        else {
            fprintf(stderr, "usage: tier_server [--bind=ADDR] [--port=N] [--capacity-mib=N] [--numa-node=N]\n");
            return 2;
        }
    }
    capacity = capacity_mib << 20;
    if (!capacity || capacity % NIC_SLOT_BYTES) {
        fprintf(stderr, "capacity must be a positive multiple of 8 MiB\n");
        return 2;
    }
    prctl(PR_SET_PDEATHSIG, SIGTERM); // Never outlive the owning experiment driver.
    std::map<int, uint64_t> nodes;
    store = tier_map(capacity, node, nodes);
    if (!store)
        return 1;
    int listener = socket(AF_INET, SOCK_STREAM, 0);
    int one = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    if (inet_pton(AF_INET, bind_address.c_str(), &address.sin_addr) != 1 ||
        bind(listener, reinterpret_cast<sockaddr *>(&address), sizeof(address)) != 0 || listen(listener, 64) != 0) {
        perror("listen");
        return 1;
    }
    socklen_t length = sizeof(address);
    getsockname(listener, reinterpret_cast<sockaddr *>(&address), &length);
    printf("{\"port\":%d,\"capacity\":%llu,\"requested_node\":%d,\"page_size\":%ld,\"pages_by_node\":%s}\n",
           ntohs(address.sin_port), static_cast<unsigned long long>(capacity), node, sysconf(_SC_PAGESIZE),
           tier_placement_json(nodes).c_str());
    fflush(stdout);
    for (;;) {
        int fd = accept(listener, nullptr, nullptr);
        if (fd < 0) {
            if (errno == EINTR)
                continue;
            perror("accept");
            return 1;
        }
        std::thread(serve, fd).detach();
    }
}
