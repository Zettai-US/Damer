# Hardware replication of the functional NIC campaigns, with a GB200 profile

`../fabric_nic` runs paired publish-and-consume campaigns against CXLMemSim: the
source object lives in a simulated backing store and the consumer is a CPU. This
directory runs the same campaigns on hardware. The source object lives in
process memory bound to a NUMA node, and the consumer may be a GPU that must end
up holding the result in device memory.

**No measurement in this directory was taken on a GB200.** We did not have one.
Every committed result was measured on the machine recorded in its
`metadata.json`: a Threadripper 7960X host with one RTX 5090 and a Montage CXL
2.0 memory expander, plus two remote Xeon clients. `profiles/gb200.json`
describes a GB200 node so that the same harness can be run there; what was
established about that target without the hardware is listed under
[GB200 readiness](#gb200-readiness).

## What replaces the simulator

| Simulator campaign | Here |
|---|---|
| CXLMemSim backing store in `/dev/shm`, with cacheline/coherency bookkeeping | `tier_server`: anonymous memory under `mbind(MPOL_BIND)` to one NUMA node, no bookkeeping |
| CPU consumer, result in host memory | CPU consumer, or `libdamer_gpu_consumer`: result in GPU device memory |
| Host kernels for the bulk baseline | Same C++ kernels on a CPU consumer; CUDA sum/filter kernels on a GPU consumer |

`tier_server` speaks the simulator extension's bulk frames and links the same
`nic_compute.cpp` (the hashes in `native/` equal those in
`../fabric_nic/source_manifest.json`), so `../fabric_nic`'s client, payloads,
oracles, policies, and block design are reused unchanged. It reports where the
kernel placed its store and exits if any page is off the requested node.
`hardware.py` names a CPU-less node `cxl` only when all of its memory blocks lie
inside a firmware `CXL Window` in `/proc/iomem`; otherwise it is `cpuless`.

The four policies keep their keys in the records. On this path they mean:

| Key | Figure label | First read | Later reads of that version |
|---|---|---|---|
| `host` | Bulk + consumer | Full object, then the consumer's operation | Fetch and process again |
| `compute` | Compute at tier | Tier executor transforms, sends the result | Recompute |
| `nic_cache` | Tier result cache | Transform and retain at the tier | Send the retained result |
| `host_cache` | Consumer result cache | As `host` | Reuse the consumer's result |

For a GPU consumer the response is received into pinned memory and copied to the
device. Under `host`, sum and filter then run as CUDA kernels; under
`host_cache` the retained result stays in device memory. Every request's result
is copied back from the device and compared with the independent SHA-256 oracle,
inside the measured interval. There is no device CRC32 kernel, so `checksum`
runs only with CPU consumers. There is no device inflate either: under the two
tier-compute policies the consumer's CPU decompresses before the device copy.

## Boundaries

- The tier executor is a set of host CPU threads beside the memory. Nothing here
  is a NIC offload, DPU, RDMA transfer, or FPGA. The policy keys retain `nic_`
  only for compatibility with the simulator records.
- GPU consumers run on the tier's own host and are reached over loopback TCP.
  The remote campaign has CPU consumers only.
- Objects are read shortly after they are published, so the executor reads them
  from CPU caches. The campaigns therefore do not measure CXL device latency.
  `tier_probe` measures it separately: a cold access follows a `clflush` (x86) or
  `dc civac` (arm64) of the object.
- Payloads are synthetic, as in `../fabric_nic`. These are publish-and-consume
  transactions, not serving requests.
- The host was shared: other tenants held CPU load of about 11 and 27 GB of the
  GPU's memory during the runs. Within-run intervals do not cover variation
  between runs; see `results/analysis-20261128/run_to_run.json`.

## Reproduce

A C++20 compiler, zlib, CMake >= 3.24, Python with NumPy and Matplotlib, and for
GPU consumers a CUDA toolkit that supports the device.

```bash
cmake -S workloads/fabric_gb200 -B build/fabric-gb200-sm120 \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-13.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/fabric-gb200-sm120 -j
python3 workloads/fabric_gb200/test_hw.py
python3 workloads/fabric_gb200/campaign.py \
  --profile workloads/fabric_gb200/profiles/rtx5090-cxl.json \
  --build build/fabric-gb200-sm120 --output /tmp/tier-local \
  --simulator-build /root/CXLMemSim/build-relay-nic-20261127
python3 workloads/fabric_gb200/remote_campaign.py --build build/fabric-gb200-sm120 \
  --output /tmp/tier-remote --server-address <SERVER_ADDRESS> --clients <ALIAS_A>,<ALIAS_B> \
  --simulator-build /root/CXLMemSim/build-relay-nic-20261127
python3 workloads/fabric_gb200/probe.py --build build/fabric-gb200-sm120 --output /tmp/tier-probe.json
python3 workloads/fabric_gb200/analyze_hw.py --local /tmp/tier-local --remote /tmp/tier-remote \
  --probe /tmp/tier-probe.json --output /tmp/tier-analysis
```

`--simulator-build` is optional. It adds CXLMemSim as one more source in the same
randomized blocks, which is what makes the simulator-versus-hardware comparison
paired. The remote campaign binds `tier_server` to `--server-address` for the
duration of the run, deploys only client and kernel code to a fresh `/tmp`
directory on each client, and removes that directory afterwards.

### On a GB200 node

```bash
cmake -S workloads/fabric_gb200 -B build/fabric-gb200 -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build build/fabric-gb200 -j && FABRIC_BUILD=build/fabric-gb200 python3 workloads/fabric_gb200/test_hw.py
python3 workloads/fabric_gb200/campaign.py --profile workloads/fabric_gb200/profiles/gb200.json \
  --build build/fabric-gb200 --output results/gb200-first-run
```

The default device architecture is `100` (B200). Source tiers are the node's NUMA
nodes; workers are assigned to the visible GPUs round-robin. A profile names a
machine: `campaign.py` compares it with the detected CPU architecture, GPU names,
and compute capability, and refuses to run on anything else, so a run cannot be
recorded under the wrong platform. Figure labels are taken from that detection,
never from the profile name.

### Reported read cost

`read_cost.py` prints the 1 MiB read cost per source for the block the paper's
simulator comparison uses (size suite, 1 MiB object, host consumer, bulk
policy), reading the two sealed campaigns directly:

```bash
python3 workloads/fabric_gb200/read_cost.py
```

```text
source       campaigns  requests    campaign    pooled       p10  (us)
simulator           48       192     1282.13   1284.42   1256.89
cxl-node1           48       192       21.73     20.76     17.81
dram-node0          48       192       19.23     18.62     17.32
```

`campaign` is the median over campaigns of each campaign's median request read,
`pooled` is the median over all served requests, and `p10` is the median over
campaigns of each campaign's 10th-percentile read. Across the three summaries
the DRAM value spans 1.9 us, the expander value 3.9 us, and the simulator value
27.5 us (2.1 percent of its 1.28 ms). The paper's 1 MiB read costs for the two
hardware tiers fall inside that spread; its simulator value is within 1.1
percent of the campaign median.

## GB200 readiness

`check_gb200_readiness.sh` records what can be shown without the hardware
(`checks/gb200-readiness-20261128/readiness.json`):

- The tier executor, kernels, and probe cross-compile for aarch64. Under
  `qemu-aarch64` the native executor test passes, and an x86-64 client with
  x86-64 reference kernels passes the ten protocol tests against the aarch64
  server, including byte-identical compressed output.
- The CUDA consumer compiles for compute capability 10.0.

Not established: no instruction ran on a Grace CPU or a B200; qemu-user gives no
timing and does not exercise NUMA binding; the B200 device image was compiled,
not executed; the aarch64 CUDA consumer was not built.

## Evidence files

| Path | Content |
|---|---|
| `results/rtx5090-cxl-20261128` | Local campaign used by the paper: 4,608 campaigns; DRAM and CXL tiers with CPU and GPU consumers, plus the simulator |
| `results/remote-20261128` | Remote campaign used by the paper: 1,920 campaigns; two clients against both tiers and the simulator |
| `results/tier-probe-20261128` | Cold and warm object access per tier |
| `results/analysis-20261128` | Validation report, aggregates, figures, `run_to_run.json` |
| `results/pilot2-20261128` | Earlier complete run of the local campaign, before the server source was refactored |
| `results/pilot1-summary-20261128` | Aggregates of the first run; its raw records were not retained |
| `checks/` | Test log and GB200 readiness logs |

The two pilot runs are excluded from the paper's statistics and kept to show how
much one cell can move between runs on this shared host. Records are sealed as
`campaigns.jsonl.gz`; `campaigns_sha256` in `metadata.json` is the hash of the
uncompressed records. `analyze_hw.py` checks completeness, pairing, identical
inputs across sources, byte accounting, cache behavior, store placement, and
policy-order balance before drawing anything.
