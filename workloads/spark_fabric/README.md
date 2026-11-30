# Spark fabric experiments

The sequence is P0, E0, EP=2 decode (E1/E1b), then the four-stage physical
ring (E2). Runs use the Sparks only. Each request records its source commit,
container image digest, host, driver, raw JSONL, logs and exit codes. Failed
runs remain evidence. P0 has a negative hardware outcome. E0 has validated native timing results.

The [combined measured report](results/summary-20261130T134100Z/README.md)
collects P0's outcome, E0 launch costs, clean and interference E1 results,
and E2's same-RC baseline. It includes latency and CPU tables, ratio figures,
and an evidence inventory with SHA256 hashes. E1's large-batch regressions,
E1b timeouts and the failed E2 NCCL/Mesh baselines remain explicit.
The report also includes all five completed steps, observed ranges and
matched-route comparisons; small median differences are not treated as
evidence of statistical significance.

## P0: direct GPU submission

`p0_probe` creates one RC queue pair per host on the adjacent 10.100.0.0/30
link, with GID index 3. A custom mlx5 allocator supplies SQ and CQ storage
through `cudaHostAlloc`; the probe verifies that both queue ranges belong to
those allocations. The payload is also pinned and registered with verbs.
The probe attempts to register the mlx5 doorbell page using
`cudaHostRegisterIoMemory | cudaHostRegisterMapped`. On success, one GPU
thread constructs an RDMA-write WQE, advances its doorbell record, performs
a system MMIO store, polls its CQ and verifies the peer's incoming marker.
There is no host send or receive progress in this tested path.

A successful run requires both a successful send CQE and the exact incoming
peer marker at both hosts. A failed mapping establishes failure of this
mapping path on the tested configuration; it does not prove every possible
mapping method impossible. A setup failure or timeout is recorded separately
and cannot establish either a working direct path or its impossibility.
The initial request uses the standard RDMA container permissions, without
privileged mode. The single-thread descriptor proxy is the fallback if P0
cannot establish a usable direct path.

The image pins NCCL 2.28.9 for CUDA 13.0, a version present in NVIDIA's
Ubuntu 24.04 SBSA package index. The index does not provide NCCL 2.29.7
for CUDA 13.0. No GIN or low-latency EP result is implied by this dependency.

Implementation references: the upstream
[mlx5 direct-verbs interfaces](https://github.com/linux-rdma/rdma-core/blob/master/providers/mlx5/mlx5dv.h),
[send posting implementation](https://github.com/linux-rdma/rdma-core/blob/master/providers/mlx5/qp.c),
and [CUDA 13.0 pinned memory guidance](https://docs.nvidia.com/cuda/archive/13.0.3/cuda-for-tegra-appnote/index.html).

## Analysis

`analyze.py RESULT_DIRECTORY` reads only collected JSONL. For P0 it produces
an explicit capability report; for timing runs it will group measured trials
and draw per-task GPU and process CPU times. Missing or failed measurements
are never replaced by estimates.

P0 request `001-p0` (source `ffb064b`) failed native compilation on both
hosts because CUDA 13 removed `cudaDeviceProp::clockRate`. Its build logs
are retained in `results/p0-20261130T105600Z`. This request never launched
the probe and supplies no evidence about doorbell mapping. The timeout now
uses `%globaltimer` directly, with no clock-frequency conversion.

Request `002-p0-globaltimer` compiled P0 on both GB10 hosts, but the inventory
step exited 127 because `iproute2` was missing. No probe ran. Both manifests
and the failure logs are retained in `results/p0-20261130T110200Z`; the image
now explicitly includes `iproute2`.

## Descriptor transport contract

`transport_probe` exercises the fallback transport independently of expert
arithmetic: 64 rounds of 8 KiB GPU-produced data, a GPU-polled arrival flag,
complete element validation, and a receiver acknowledgement before reuse.
One descriptor proxy thread is pinned to the first CPU in its allowed mask.
It executes one signalled verbs RDMA write per GPU descriptor and records its
own thread CPU clock separately from total process CPU time. The same RC QP
orders each payload before its arrival flag. GPU/CPU descriptors use system
scope release/acquire atomics; payload flags are polled by the GPU. Queue
posting and arrival waits have finite time bounds. There is no CPU receive
progress loop. These are transport correctness checks, not E1 timings.

`rdma_payload_bytes` counts the actual lengths passed to verbs; it excludes
Ethernet, IP, UDP and RDMA protocol overhead. Physical bytes on the wire require
NIC counter evidence and are not inferred from descriptor lengths.

## E1 arithmetic and routing preparation

`moe.cuh` defines BF16 expert gate/up/down matrices with hidden size 4096,
intermediate size 1024, 512 routed experts, top-10 routing, 256 experts per
EP rank, and one replicated shared expert. A token belongs to rank `token % 2`;
batch denotes the global number of tokens. Routes use a Zipf distribution
with exponent 1.2 and are regenerated from the step, layer and token index.
No top-10 expert appears twice for one token. CPU and GPU implement the same
seeded sampling rule. Rank-local expert lists are built from actual counts.

Synthetic dense matrices use constant, expert-specific BF16 coefficients;
the kernels execute full dot products rather than substituting an analytical
result. The coefficients permit an independent CPU reference without reading
the multi-gigabyte weight arrays back. These weights are reused across the
60 MoE layers. Each layer applies gate/up, SiLU multiplication, down projection,
shared-expert contribution, a uniform top-10 average and a scaled residual.
This measures the specified MoE shapes and transport, not attention, router
matrix multiplication, trained weights, full parameter residency, sampling,
or the accuracy or latency of a complete language-generation application.
The fixed synthetic matrices have limited numerical diversity; correctness
claims are limited to these inputs and this arithmetic.

The prepared D path chooses an executable expert graph indexed by its live
count. Both projection grids have exactly that many token rows. GPU-written
descriptors carry dispatch and combine writes, and GPU-polled flags detect
arrival. The descriptor proxy is the measured fallback after P0 failed with
host resets. Expert and layer control remains on the GPU. The small paired
checks and full-layer observations below validate this path only for the
documented synthetic arithmetic.

Request `003-p0-inventory` lost both execution connections after native
compilation (rc=255). Its available logs are retained in `results/p0-20261130T110643Z`.
The coordinator subsequently confirmed host resets, as recorded below.

## P0 result: no — host reset

Request `003-p0-inventory` rebooted both spark-9773 and spark-d5fe while
`p0_probe` ran. Both execution connections reset around 11:04 UTC; the
coordinator observed uptime of zero minutes at 11:06 UTC and closed P0.
The tested GPU-visible mlx5 doorbell path is unusable on this configuration.
The exact instruction causing the reset was not isolated; no successful CQ
or payload-validation result was recovered. This outcome does not identify
a driver defect or prove every other hardware configuration behaves the same.

The coordinator observation and rejected recovery request are retained in
`results/p0-20261130T110938Z`. Original execution logs remain in
`results/p0-20261130T110643Z`. E1 and E2 use the one-core descriptor proxy.
No further GPU mapping or access to NIC UAR, doorbell or device MMIO is run.

## E0 bring-up

Request `005-e0-launch-paths` failed compilation before contracts or timings
because CUDA 13 adds an edge-data argument to `cudaGraphAddNode`. Its native
log and manifest are retained in `results/e0-20261130T111342Z`.
The calls now supply that argument. CUDA 13.0.88 is installed in the Workspace
container, and every target compiled locally with `sm_121` device code. This
is an x86 host compilation check; it is not an ARM64 build or a GB10 run.
No direct-submission probe is executed again.

## E1/E1b execution and analysis

`moe_decode --mode b1|b2|d --rank R --local IP --peer IP --device HCA
--batch B --layers 60 --samples 5` implements the following prepared paths:

- B1 reads routes/counts back, posts grouped NCCL send/recv for crossing
  token/expert assignments, and issues actual-count expert kernels from the host.
- B2 captures all 60 layers in one graph per batch, including NCCL sends and
  receives. Transport and expert grids use worst-case capacity of B tokens
  for every expert. Only routed outputs enter the result. This capacity is
  sufficient even when all tokens select the same expert.
- D selects per-count uploaded expert graphs on the GPU, including their
  exact token-row grid size. GPU-written descriptors request individual
  dispatch/combine writes from the pinned proxy core; only the GPU detects
  receive flags. Tail launches advance both experts and layers.

All three paths use the same projection kernels, BF16 expert coefficients,
Zipf routes and reference. B1/B2 allocate payload with `cudaMalloc` for NCCL;
D uses verbs-registered `cudaHostAlloc` storage. These allocations use the
same Spark physical memory system but have different CUDA memory attributes.
Request 008 used scalar dense dot-product projections and is retained as
hand-written-kernel evidence. Requests 010 onward use the cuBLAS BF16
implementation described below; these backends are analyzed separately.
B3 is not implemented; no NCCL EP
low-latency or GIN performance is claimed. The descriptor executor currently
posts writes directly; compiled eBPF/bpftime policy evaluation and its cost
remain unimplemented and unmeasured.

`run_e1.py` first validates the proxy transport, then all paths at one and
four global tokens with two layers. These shortened cases are labelled
`e1-smoke` and excluded from E1 figures. Full cases use all 60 layers, global
batches 1 through 256 and five observed decode samples. Every sample checks
each owned token's full output against the independent CPU reference.
Reference checks and pair synchronization occur outside the measured region.
Host submissions and route readbacks count actual timed calls. Graph replay
has one timed submission; its captured NCCL nodes still execute on replay.

E1b starts 20 `stress-ng` CPU workers before the same full cases. The paired
runner keeps both hosts on an identical case sequence and uses rank 0's
request-budget decision on both hosts. A timeout, invalid result or missing
case remains recorded. Cases not started before the request budget expires
are listed separately in `pending.jsonl`. Each case retains stdout, stderr
and raw NIC counter snapshots around the whole process; these snapshots
include setup and warmup and are not presented as timed wire bytes.

`plot_e1.py RESULT_DIRECTORY` pairs both ranks' validated observations and
reports the maximum observed rank duration, tokens/s, summed process CPU
per global token, and proxy CPU separately. It records sample counts and
observed p50/p99, plus matched clean/stress latency ratios. Five samples do
not characterize a stable latency tail. NIC payload lengths are reported
for the descriptor path only; physical wire bytes remain unmeasured.
The full-layer clean, isolated-core and shared-core results are recorded
below, including shared-core timeouts and budget-pending cases.

## E0 result

Request `006-e0-cuda13` completed on spark-9773: all 600 observations (120
configurations, five trials each), launch contracts and eight conditional/tail
sanitizer runs passed. Measured figures, raw JSONL, manifest, logs, analysis
scope and per-path values are in
[results/e0-20261130T111451Z](results/e0-20261130T111451Z/README.md).
The dynamic branch is selected from device data. The fixed graph path uses
generic kernels that read this branch; conditional and tail paths choose
explicit branch bodies. These one-block integer microbenchmarks do not
measure expert GEMM, networking or full decode.

Request `007-e1-paired-smoke` passed both hosts' descriptor transport and all
B1/B2/D reference checks at global batches 1 and 4 with two layers (twelve
decode samples per host). Evidence is in
[results/e1-20261130T112200Z](results/e1-20261130T112200Z/README.md).
These shortened cases are excluded from full-layer figures. New runner
outputs also retain whole-case elapsed time and validity, while analysis
pairs ranks within each request and reports ambiguous duplicate records.

## B3 eligibility review

The optional NCCL EP low-latency path was not run. NVIDIA's
[GIN requirements for NCCL 2.29.7](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2297/user-guide/docs/usage/deviceapi.html#requirements)
require DMA-BUF or nvidia-peermem even for the host proxy. The supplied GB10
configuration supports neither GPUDirect RDMA path. The installed image
contains NCCL 2.28.9 for CUDA 13.0, as recorded in both native manifests.
[The 2.28.9 documentation](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2289/user-guide/docs/usage/deviceapi.html)
does expose experimental GIN; the version alone does not establish that
Spark supports its required memory registration. This is a documented
compatibility limit, not an observed NCCL EP build or runtime failure.
No B3 timing, correctness or build-success claim is made. The B1/B2 host
NCCL paths and D's registered pinned-memory proxy passed the small paired
checks independently of GIN.

## E1 clean result and bounded continuation

Request `008-e1-clean` retained 240 valid full-layer rank observations,
including samples from two B2 cases killed at the 150-second timeout.
Only 230 observations from completed paired cases enter primary figures
(23 configurations, five trials). B1 completed batches 1..256, B2 1..32,
and D 1..128. B2 64/128 timed out and B2/D 256 were not attempted before
the request budget. Evidence and regenerated figures are in
[results/e1-20261130T114031Z](results/e1-20261130T114031Z/README.md).
Case timeouts and selectable modes now allow the remaining larger cases
to run in bounded requests. Failed process samples remain separate from
completed-case comparisons.

## cuBLAS revision

Request 009's stress sweep was rejected before execution: the hand-written
projection kernels dominate request 008 and hide launch/dispatch effects.
Those raw timings remain labelled `hand-written`. The revised paths use
cuBLAS BF16 batched GEMMs for gate, up and down projections, including the
shared expert. Activation is rounded to BF16 before down projection; the
CPU reference applies the same rounding. B1 selects actual-count GEMMs
from the host. B2 captures capacity-padded strided-batched GEMMs for all
local experts. D selects count-specific captured cuBLAS graphs with
GPU-written matrix-pointer arrays, preserving device tail scheduling.
User-provided cuBLAS workspace avoids captured allocation nodes, as
required for device graph launch by the
[cuBLAS graph support documentation](https://docs.nvidia.com/cuda/cublas/#cuda-graphs-support).
Request 010 validated native batches 1..64 in all three modes; larger
batches exposed a reference accumulation problem, documented below.

Raw `logical_weight_bytes` counts one full BF16 gate/up/down matrix set
per executed expert per layer; `effective_weight_gbs` divides that count
by the measured GPU step nanoseconds. It is logical weight throughput,
not a hardware measurement of DRAM traffic: cache reuse, repeated reads
and non-GEMM time affect it. The raw backend and cuBLAS version distinguish
this revision from the hand-written results. Analysis groups by backend
and never mixes the two when computing interference ratios.

`run_e1.py --plan-only --output /out ...` prints cases without execution.
`--interference isolated` loads CPUs except the proxy's first allowed CPU;
`--interference stress` also loads that CPU. Both keep the proxy pinned.
Placement and stress process status are recorded. Process CPU time includes
host threads spinning while waiting, as measured; proxy time is listed
separately and is already included in process CPU. A failed case makes the
revised runner exit nonzero after preserving subsequent attempted cases.
Use `plot_e1.py OUTPUT --include OTHER_DIRECTORY` to combine measured runs
without copying raw evidence; duplicate input paths are read only once.

Request `010-e1-cublas-clean` completed 105 valid paired full-layer samples
(three modes, seven batches, five trials). Batches 128/256 failed the same
reference rounding check in every mode. Raw failures, manifests, valid-only
figures and a CPU reduction diagnostic are in
[results/e1-20261130T115600Z](results/e1-20261130T115600Z/README.md).
Failed cases are retained and excluded from the main comparison.

The revised CPU reference sums gate/up inputs in FP64 then rounds to FP32
for activation. This removes sequential FP32 reduction drift at a BF16
activation rounding boundary. The output tolerance remains unchanged
(`1e-6 + 1e-3 * abs(reference)`). Request 011 passed the native reruns
of the previously failing batches. `reference_reduction` records the revision
in each new sample.
`OUTPUT_DIR` selects a separate artifact directory for multiple sweep
placements within one bounded request.

## E2 pipeline preparation

`pipeline_decode` implements a two-stage correctness configuration and the
four-stage ring `9773 -> d1d8 -> 44d7 -> d5fe -> 9773`. Every stage executes
15 synthetic MoE layers, including all 512 routed experts and a shared
expert at the same 4096/1024 dimensions. Routes are redrawn from step,
global layer and token data. Weights are BF16 and reused across layers;
this measures MoE stage work, transport and feedback, with the attention
and full-parameter-residency exclusions already stated for E1.

Four microbatches have independent buffers, CUDA streams and library
handles. Batch means tokens per microbatch; one loop completes four times
that many tokens. Feedback is retained for the next decode round. Stage
zero normalizes each returned token to RMS 1/256 before the next round;
the first round keeps the specified synthetic input. This timed operation
keeps repeated positive synthetic residuals finite. Every mode applies the
same operation, and the CPU reference applies it too. This is a synthetic
feedback normalization, not a full attention or trained normalization layer. All
stage outputs are checked against a CPU reference, including the complete
returned loop at stage zero. Two-stage checks execute 30 layers in total;
they are excluded from PP=4 figures.

B1 uses four host submission threads and actual expert counts. The original
NCCL hop path is retained with its failed four-stage evidence; the
`--transport rc` variant below uses direct host-driven RC writes.
B2 is a **static graph, capacity-padded** baseline: it executes the full
expert capacity and captures NCCL receive/send with stage work. It is not
the primary performance comparison. D uses device tail scheduling,
actual-count cuBLAS expert graphs, GPU-written descriptors and GPU-polled
arrival flags. One outgoing descriptor proxy thread per host services all
four streams; a system-scope lock serializes descriptor publication.
The incoming RDMA endpoint has no CPU receive progress thread. Transfers
use only the configured adjacent edge. NCCL data requires its IB backend;
its bootstrap uses the host management interface for the four-stage run.

Only stage zero supplies loop latency: one GPU globaltimer spans submission
of all four microbatches through completion of every returned buffer. No
cross-host clock subtraction is used. Process CPU is measured across all
stages and proxy CPU is listed separately. Setup, reference validation and
cross-stage agreement are outside timing. Five trials provide observed
percentiles, not a stable tail characterization. `run_e2.py` archives each
case and inventories exact HCA/IP choices; `plot_e2.py` pairs all stages
within a request, excludes failed or incomplete processes and plots only
measured full-ring observations. Request 013 passed native two-stage validation;
four-stage D results and the baseline transport failures are recorded below.

E1 primary figures compare B1 with D; separate all-path figures explicitly
label B2's capacity padding. Raw `weight_gbps` is an alias of measured
`effective_weight_gbs` (decimal GB/s), retained for consumers using that
field name. Neither field measures hardware DRAM traffic.

Request `011-e1-reference-isolated` passed every corrected large-batch clean case and the full isolated-core sweep: 30 clean and 135 isolated paired observations. Combined with request 010, clean and isolated each cover all nine batches 1..256 in B1/B2/D, five trials. Proxy CPU 0 is excluded from the 20 stress workers' CPU 1..19 affinity. Shared-core stress is reported below, including its timed-out and budget-pending cases. Raw evidence, valid-only figures and limitations are in [results/e1-20261130T122100Z](results/e1-20261130T122100Z/README.md).

## E1b shared-core result

Request 012 preserves 75 completed shared-core paired observations and the
B1 batch-16/32 timeouts in `results/e1b-20261130T123600Z`. D batch 32
was budget-pending. Combined measured-data figures there include the clean
and isolated-core results, with failed/partial processes excluded. The native
reference passed every emitted sample. See that directory's README for
placement, measured ratios and scope. E2 follows this committed result.

## E2 two-stage native validation

Request 013 passed all 24 stage observations (12 paired checks) in B1/B2/D,
batches 1/4, two feedback rounds, 15 layers per stage and four microbatches.
Every state and numerical reference passed with zero maximum absolute error.
Both request processes and all case processes exited zero.
[Native evidence](results/e2-20261130T124000Z/README.md) is retained;
two-stage observations are excluded from PP=4 figures.

The pipeline runner also accepts `--interference isolated` and
`--interference stress` for a bounded optional four-stage sweep. It records
stress placement and shutdown status per host. Analysis keeps placements
separate and computes degradation only against measured clean cases.
This option is prepared; it has not yet produced a four-stage result.

`plot_e2.py` also exports `e2-summary.csv` with observed p50/p99 and sample
counts, and JSON primary B1/D latency ratios only where both modes have
completed full-ring observations at the same batch and placement. Host
submission and aggregate logical weight-throughput figures use those same
validated stage-zero-timed loops. Missing or two-stage cases supply no
full-ring values.

## E2 four-stage startup failure

Request 014 failed before any measured case: sudo on the cold-start hosts
removed Docker pass-through environment values, so those containers could
not write their manifests. The warm hosts timed out waiting for control
connections. Both cold image builds completed. The
[failure evidence](results/e2-20261130T125800Z/README.md) preserves every
available native log and inventory. The retry supplies explicit environment
values to Docker. This startup failure supplies no PP=4 performance value.


## E2 four-stage descriptor result and NCCL routing repair

[Request 015 evidence](results/e2-20261130T131500Z/README.md) contains
25 complete four-stage D observations at batches 1..16, five trials each,
with zero state errors and maximum absolute numerical error
`1.05053186417e-6`, within the reference tolerance. Its B1 cases failed because
NCCL's merged network device connected GIDs on unrelated physical edges.
No B1/D performance ratio follows from these observations.

The four-stage NCCL retry uses the subnet-aware Mesh plugin specified in
the experiment design. `build_mesh.py` downloads its exact dependency files
at upstream revision `19924dcc7c571d6e260953724d394ae50bad82cf`, verifies
SHA256 checksums and builds one shared library in the existing build tree.
The upstream MIT license is retained with that source dependency. No
additional checkout or host installation is required. The request records
the dependency revision, source and library hashes and explicitly selects
`NCCL_NET=Mesh`; native logs must establish the chosen RDMA connections.
The dependency built natively in request 016, but the attempted Mesh
cases produced no complete validated four-stage loop. Failed and partial
records are retained; there is no successful Mesh performance claim.


## E2 same-transport host baseline

Request 016 completed all remaining D batches 32/64/128 with five trials and
valid references on all stages. Together with request 015, D has 40 complete
four-stage loops across all eight batches. Mesh NCCL did not provide a
completed four-stage baseline; its failed and partial records are preserved
in [request 016 evidence](results/e2-20261130T133300Z/README.md).

`run_e2.py --transport rc --modes b1,d` selects B1 **host-driven, same
transport**: four host workers poll incoming flags, launch actual-count
cuBLAS stage work, synchronize their streams, then directly post the payload
and flag through the same RC endpoint used by D. Both paths allocate payload
in verbs-registered `cudaHostAlloc` memory and use identical adjacent-link
QP setup and synchronous write completion. B1 has no descriptor proxy
thread; its direct posts are `host_rdma_writes`, while D retains one pinned
proxy thread and reports `proxy_descriptors` and proxy CPU separately.
Host worker arrival spinning is included in process CPU. D makes decisions
through device tail graphs, GPU-written descriptors and GPU flag polling.
The baseline still reads expert counts to the host and submits expert GEMMs
individually; D groups actual counts through device graph selection. These
execution differences are part of the comparison. Request 017 validated this path natively; its result is recorded below.


## E2 final same-transport result

[Request 017 evidence](results/e2-20261130T134100Z/README.md) contains
80 complete four-stage observations for B1 and D across all eight batches
1..128, five trials each. All 320 stage references passed the tolerance and all
64 case processes exited zero. Maximum absolute numerical error was
`1.05053186417e-6`; state errors were zero. There are no failed, partial or pending
cases. These same-revision comparisons use only request 017: B1/D median
loop ratios are 1.086 at batch 1, 1.040 at 2, and 1.008–1.024 at 4..128.
B1 is labelled **host-driven, same transport**. Its four host workers and
D's one pinned proxy are included in measured process CPU; proxy CPU is
also listed separately. Expert submission organization differs too, so
the modest observed gap is not an isolated scheduling-cost measurement.

The four-Spark window was released at 13:41 UTC, within 60 minutes of
12:47 readiness. No more Spark execution follows. Four-stage B2, E2
interference, count-skipping graph and compiled descriptor-policy results
remain unavailable; their absence is not replaced by estimates.

## Phase 2: live-count static graphs

`--mode b2s` captures a fixed graph with fixed WMMA kernel grids. Each CTA
reads the current expert count before any matrix tile load; empty row tiles
return immediately. The last active 16-row tensor-core tile masks rows beyond
the actual count. Only active tiles compute. Buffers reserve capacity, while
expert arithmetic and transport use actual counts; there is no worst-case
expert-capacity execution or dense transport. Both projections are BF16
tensor-core products with FP32 accumulation and BF16 activation rounding.

`--expert-backend wmma --modes b2s,d` runs static and device-selected count
graphs using the same arithmetic implementation and registered-memory RC
transport. Both use the same forwarding core and GPU arrival polling.
`up_tiles` and `down_tiles` record executed nonempty CTAs; they permit matched
work checks. D's default cuBLAS path and all phase-1 measurements are retained.
A comparison against default D also changes the arithmetic backend and must
say so. E2 reports reject pooling unlike expert backends. Native validation and the matched WMMA comparison are recorded below; the
same-run default-cuBLAS and interference comparison is queued as request 022.

The paper's phase-1 tables and figure are exported by `export_paper.py`. The
Overleaf update builds with 12 body pages, references starting on page 13.

Pinned serving weights are downloaded directly to `~/damer-exp/models` on
the four Sparks by `download_weights.py`, without a duplicate cache. The
397B revision is `12b28061efd8145b11226e4fab2528ee4f39ef09`; the 35B revision
is `2508b2437e382c605eb0fc52b83f5545960f6b4a`. Request 018 launches detached
CPU-only downloads and records per-file sizes and SHA256 hashes. Launching
those containers supplies no serving or completed-download result.

## Compiled descriptor policies

`prepare_bpftime.py` fetches bpftime v0.9.0 at
`6bde654abce3649fe8e6943b16419dfdf71ebf38`, with exact submodule revisions
and archive hashes, into the existing build tree. No clone is made. Configure
with `-DDAMER_ENABLE_BPFTIME=ON` and build `damer_policy policy_probe`.
`build_policy.sh size-tiered` and `build_policy.sh direct` invoke
`tools/damer_compile.py --emit bpf-c`, then `clang -target bpf`, retaining
C, BPF object, raw section, plan and hashes in one build directory. Helper
IDs 1/2 are explicit compile-time bindings of the existing helper ABI.

`DAMER_DESCRIPTOR_POLICY=build/spark-fabric/policies/size-tiered.bin` enables
the pinned bpftime interpreter in the forwarding thread. Every descriptor
binds its current addresses and length before execution. The byte-size rule
returns priority 10 through 8192 bytes and 2 above that, selecting direct RC
or 8192-byte chunked RC. The direct variant keeps those priorities and
selects direct RC for both classes. Both paths retain RC ordering, payload
bytes, completion-before-reuse, and the final arrival flag. Splitting changes
the number of actual verbs writes; `verbs_writes` records that difference.

This is a byte-size policy demonstration, not a measured hot-fetch/cold-evict
workload. One descriptor is outstanding at a time, so returned priority is
recorded but does not establish reordering between queued requests.
`policy_calls`, `policy_ns`, direct/chunked counts and priority sums are timed
interval deltas; two monotonic clock reads surround each interpreter call.
The total loop cost also includes those clock reads and counter updates.
The CPU-only probe reports raw totals for both costs. E1/E2 retain whole-step
time and forwarding CPU. Local compilation and functional rule checks pass;
[Native per-descriptor and EP=2 whole-step measurements](results/policy-20261130T194659Z/README.md)
now pass; four-stage policy effects remain pending.

## NCCL EP preparation

`prepare_nccl.py` pins NCCL v2.30.3-1 at
`6da422082f910a8dd230f7e42e26ece4dc37bccc`, including `contrib/nccl_ep`.
`build_nccl_ep.sh` builds sm_121 NCCL and the EP library/test inside the
container, without a source clone or host installation. Build logs and
library hashes must establish readiness before an EP=2 run. No NCCL EP
execution or performance result is claimed by this preparation.

`bench_serving.py` prepares closed-loop streaming client measurements at
explicit concurrency and output-length settings. Raw SSE responses and client
timestamps are retained, including errors. TTFT ends at the first nonempty
content/reasoning delta; TPOT uses the server-reported completion token count
and the first-to-last generation interval. Missing usage leaves TPOT
unavailable; chunks are never counted as tokens. Warmup is separate. The
client does not export router traces; those require a separate engine
instrumentation pass outside the timed serving campaign. No serving
measurement has been produced by this client yet.

Request 019 natively validates live-count static graphs and the matched WMMA
D variant. [Measured comparison](results/b2s-20261130T194302Z/README.md):
90 complete paired EP observations, 45 equal-tile/weight/payload matched steps,
and 12 two-stage pipeline checks. Static graphs are 2.530--4.023 times faster
than WMMA D in this run. Default cuBLAS D is a separate, unmeasured comparison
within that request. Background downloads were active; fixed-order five-step
measurements establish neither significance nor stable tails.

Request 021 records 80 descriptor probe blocks, 60 completed paired EP=2
steps and 18 two-stage loops, with no invalid emitted samples. The direct
and size-tiered policies return equal priorities on matched descriptors;
the latter changes actual write counts while preserving payload lengths.
Its [native report](results/policy-20261130T194659Z/README.md) retains the
clock-bracketed and whole-loop costs separately, plus fixed-order caveats.

Request 020 confirms that the existing aarch64 serving image contains Qwen3.5
MoE and ModelOpt NVFP4 classes. [Readiness evidence](results/serving-preflight-20261130T194538Z/README.md)
records package versions and source/image identities, with no inference
claim. Downloads are incomplete. Request 023 starts the pinned NCCL EP
source build in a detached CPU-only container, under the same checkout/build
lock as request 022 so it cannot contaminate the timing run. A successful
launch is not a successful build or an EP=2 result.

Request 022 completes the static-live-count WMMA versus default cuBLAS D
comparison, with 210 paired EP observations and 105 equal-logical-work,
equal-payload matched steps. [Native results](results/b2s-default-20261130T200100Z/README.md)
cover clean/isolated batches 1..256 and shared-core batches 1/4/16. Default
cuBLAS D is 1.095--1.409 times faster in the clean run; shared-core batch 1
instead favors static WMMA. Arithmetic backends differ, so these ratios do
not isolate scheduling. All 122 statuses pass. Downloads were paused during
timing, and the two-Spark window was released before result analysis.

`prepare_e2_phase2.sh` prepares the four-host pipeline and both compiled
descriptor policies with CUDA 13, then runs CPU-only interpreter probes.
`run_e2_phase2.sh --plan-only` prints every group without GPU access. The
measurement batch uses physical order 9773,d1d8,44d7,d5fe, identical cuBLAS
expert arithmetic and RC transport: B1/D clean and isolated batches
1/4/16/64, shared-core 1/4/16, then D with direct and size-tiered policies
at 1/4/16/64. Each uses five successive steps. Group budgets total 1500
seconds, leaving setup/cleanup within a 30-minute request. Native failures
and unstarted cases remain evidence; a failed group does not cancel later
independent groups. Preparation is not a four-stage measurement result.

## Production serving scope

The coordinator's 2026-11-30 20:25 UTC instruction cancels the Qwen tiers.
Real serving now uses the existing DeepSeek-V4.1-Flash SGLang TP4 deployment
through `damer-deepseek`. Earlier Qwen inventory/download snapshots remain
historical evidence; no further Qwen work is queued. The coordinator stopped
request 023's build containers while restoring production, so NCCL EP build
success remains unestablished and needs a later freed window.

`bench_serving.py` accepts the gateway URL and bearer credential from the
Workspace environment; the credential value never enters output. Each
request uses a fresh connection and a unique prefix. Summaries retain TTFT,
usage-based TPOT, end-to-end duration, per-request output tokens/s and whole
point output throughput. Stream errors remain invalid even with HTTP 200.
The [first short alias attempt](results/deepseek-smoke-20261130T200800Z/README.md)
failed with a stream-start error during restoration and supplies no serving
latency. A successful short clean point is required before the four-host
serving window. Installed SGLang source and production affinities are being
collected read-only before the interference and GPU-control work.

`run_serving_campaign.py` prepares the prescribed input targets and runs one
placement at a time: 1k/8k/32k approximate inputs, concurrency 1/4/16/32,
32 requests per point and an output limit of 256. Actual input/output token
counts come only from response usage; padding length is not a tokenizer
measurement. `--plan-only` writes no campaign output and makes no request.
`--server-evidence` hashes returned host configuration/placement evidence.
This client does not start or stop host stress or reserve the serving
window; those remain explicit Spark requests. Tests cover unique prefixes,
fresh connections, usage accounting, missing usage, stream errors and
missing stream termination. These functional tests supply no benchmark data.

[Request 025](results/serving-source-20261130T201100Z/README.md) inspected
installed images while production was absent. No SGLang package/source was
found in those selected legacy images; their identity differs across hosts
and does not establish the engine restored by the coordinator. The common
current overlay/live inspection script (026) is prepared but was not run
after execution transferred to the local environment. This snapshot also
retains interrupted request-023 CUDA compilation logs, without completion or
EP artifacts. Neither source presence nor successful inspection is a serving
or NCCL EP performance result.


## Measured production serving

[The full production campaign](results/deepseek-serving-20261130T202502Z/README.md) contains 36 completed points and 1,152 successful measured DeepSeek-V4.1-Flash responses through the gateway, plus nine separate warmups. Clean, CPU10-19 partial stress and CPU0-19 all-core stress each cover all three input targets and four offered concurrencies. The native serving configuration and checked source remain unchanged. The affinity-excluding condition has an empty CPU set under production affinity and is retained as unexecuted; partial stress is explicitly distinct.

`analyze_serving.py` recomputes client-visible TTFT, standard/delta TPOT, end-to-end duration and point-wide output throughput from raw streaming records. The installed source supports the primary completion count despite an inconsistent pre-clipping reasoning subcounter; both fields remain raw. The campaign README, complete summaries, figures and independent recomputation describe exact scope and the cleanup-delay incident. `export_paper.py --serving-source ... --output ...` produces the complete serving table from those verified summaries.
