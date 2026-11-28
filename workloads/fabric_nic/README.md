# Functional CXL NIC and computational CXL NIC experiments

This artifact binds one verified Relay/Damer movement-plan edge to a bounded
TCP executor in CXLMemSim. It moves actual bytes through the simulator's CXL
backing store and cacheline/coherency helpers. The computational path executes
real lossless zlib level-1 compression, CRC32, unsigned 64-bit modular sum, or
unsigned 32-bit filtering before returning the result.

**These are functional CPU/TCP measurements, not physical CXL NIC, RDMA, FPGA,
GPU, or token-serving performance.** The simulator's modeled nanoseconds are
not added to measured wall time. No physical device programming is required.

## Implementation and boundaries

The simulator changes are in `/root/CXLMemSim`:

- `include/nic_compute.h`, `src/nic_compute.cpp`: shared native kernels and a
  versioned object executor with a 32 MiB result-content cache budget.
- `src/nic_server.inc` and `src/main_server.cc`: TCP bulk framing and binding
  to existing cacheline reads/writes. The baseline uses the same bulk framing.
- `tests/test_nic_compute.cpp`: partial publication/read failure, stale version,
  cache admission, and capacity-reclamation checks.
- `CMakeLists.txt`: kernel library, zlib dependency, and test target.

`cxlmemsim-nic.patch` records only this extension against the simulator revision
listed in `source_manifest.json`. Existing unrelated simulator edits are excluded.

The Python adapter consumes the compiler's verified JSON plan directly; it does
not execute generated eBPF instructions or consume the RTL handshake. It accepts
one CXL-to-host, contiguous, destination-owned edge with program order and at
most one supported transform. An unsupported ordered action list is rejected.
The source descriptor additionally binds an aligned object address, length,
version, kernel parameter, cache flag, and output limit. Filter retains uint32
words below the bound (256 in the experiments). Sum is modulo 2^64. The current
experimental descriptor and integer-kernel ABI requires little-endian hosts.

Source objects occupy disjoint 8 MiB slots, with at most 64 registered objects.
The server validates the actual backing extent without modulo wraparound and
limits response allocation to 9 MiB. Each object uses an in-process shared
mutex: execution pins its source version; a higher-epoch publication takes the
exclusive lock, invalidates old results, writes all bytes, then marks the version
ready. A failed write poisons that epoch. Cache keys include source version,
size, operation, and parameter. Cache capacity covers result contents, excluding
allocator/object metadata and transient per-request buffers. Budget exhaustion
returns an error; this prototype does not evict or retry automatically.

This ownership contract requires all writes to registered objects to use this
managed API. Legacy writes, direct SHM writes, and external writers can bypass it
and are outside the experiment. These locks are simulator process locks, not
hardware cross-host CXL locks. No `flock` is used. Publication is volatile and
has no persistence, replay, tenant authentication, or distributed recovery claim.

## Baselines and measurement

Every case fixes payload, plan, native kernel source, bulk TCP framing, validation,
and object freshness across four policies:

| Policy | First consumer read | Subsequent reads of that version |
|---|---|---|
| Bulk + host | Full object, then necessary host operation | Fetch and process again |
| Compute NIC | Server transforms, transfers actual result | Recompute each time |
| NIC result cache | Transform and retain result at server | Transfer retained result |
| Host result cache | Full object, then necessary host operation | Consume local result |

For compression tasks, the host baseline consumes raw bytes directly. It is not
charged an unnecessary compression pass. The computational paths decompress at
the consumer before the same SHA-256 validation. The host operation uses the
same C++ source as the server; independent NumPy/struct/zlib oracles check results.
Remote libraries are rebuilt on their respective host CPUs and use local zlib.

An E2E campaign starts immediately before uploading a fresh version and ends
after the last consumer result has been validated. This includes publication,
barrier release, all dependent requests, transport, transform/decompression,
cache filling, and validation. Connections, native buffers, plan compilation,
synthetic input generation, and the independent oracle are prepared beforehand.
The driver acts as producer and fresh consumer roles; the consumer may not read
the driver's producer/oracle buffer. This is a publish-and-consume transaction,
not an application discovery loop or LLM inference request. A colocated application
that can retain the producer's own data could avoid the first consumer fetch too.

Each campaign's first read is cold in the result cache; updates invalidate it.
The host cache is a strong reuse baseline, not an implementation of the compiler's
placement selector. Policies are fixed experimentally. No adaptive selector,
SSD prefetching, HBM pressure, cross-host coherent CPU load/store, or physical
CXL NIC speedup is established by this experiment.

The final design uses eight paired blocks per cell. A randomly relabeled
Williams square balances policy position and immediate predecessor over each
four-block cycle; case order is shuffled. All observations are retained. Plots
show campaign medians and 95% percentile bootstrap intervals (10,000 resamples,
seed 427). Speedups are medians of paired per-block ratios, not ratios of displayed
medians. Repeated requests within a campaign are not independent replicates.
Intervals characterize this run under ambient load, not variation across clusters.

Local sweeps cover 4 KiB/64 KiB/1 MiB, six kernels/data cases, one/four clients
with distinct source objects, and 1/4/16 reads per version. Synthetic low-entropy
data is 90% zero bytes followed by random bytes. High-entropy data is entirely
random. Filter input is uniform over 0..1023. These are not captured KV tensors.
Remote sweeps use banana and gpu01 concurrently against the same simulator,
64 KiB/1 MiB, five cases, and four reads/version. Their measured times remain
separate. SSH is only the control channel; payloads use direct TCP to the server.
Only client/kernel code is deployed to remote `/tmp` directories, never paper files.

## Reproduce

Dependencies include a C++20 toolchain, zlib development headers, CXLMemSim's
normal dependencies, Python, NumPy, and Matplotlib. Use the system CMake if a
vendor toolchain overrides `PATH`.

```bash
/usr/bin/cmake -S /root/CXLMemSim -B /root/CXLMemSim/build-relay-nic-20261127 \
  -DCMAKE_BUILD_TYPE=Release -DCXLMEMSIM_BUILD_MICROBENCHMARKS=OFF \
  -DCXLMEMSIM_ENABLE_RDMA=OFF -DCXLMEMSIM_ENABLE_SLUGALLOCATOR=OFF
/usr/bin/cmake --build /root/CXLMemSim/build-relay-nic-20261127 \
  --target cxlmemsim_server test_nic_compute test_switch_runtime -j 6
/usr/bin/ctest --test-dir /root/CXLMemSim/build-relay-nic-20261127 \
  -R 'test_(nic_compute|switch_runtime)$' --output-on-failure
python3 workloads/fabric_nic/test_nic.py
python3 workloads/fabric_nic/benchmark.py --output /tmp/nic-local-new --repetitions 8
python3 workloads/fabric_nic/remote_benchmark.py --output /tmp/nic-remote-new \
  --server-address 128.114.59.92 --repetitions 8
python3 workloads/fabric_nic/analyze.py --local /tmp/nic-local-new \
  --remote /tmp/nic-remote-new --output /tmp/nic-analysis-new
```

Remote aliases `bana` and `6787p` must be reachable and able to connect directly
to the simulator's selected TCP port. A run owns a unique backing file and
simulator process. It only stops its own process and removes its own backing.
Use a fresh output directory; records are not overwritten.

## Evidence files

The paper uses `results/local-balanced-20261127` and
`results/remote-balanced-20261127`. Earlier `local-20261127`, `local-final-20261127`,
and `remote-final-20261127` are exploratory runs with unbalanced policy orders;
they are retained but excluded from the paper's statistics.

Each campaign record contains every request's timing, result digest, version,
cache state, actual output length, cacheline count, and application-protocol byte
count. Metadata records source/binary hashes and machine configuration. Analysis
checks completeness, duplicates, paired input/plan identity, byte accounting,
freshness/cache behavior, and all consumer results before drawing figures.
“TCP application bytes” includes the upload and request/response headers; it
excludes Ethernet/TCP headers and retransmissions. Read/kernel phase sums across
concurrent workers are not additive components of elapsed E2E time.
