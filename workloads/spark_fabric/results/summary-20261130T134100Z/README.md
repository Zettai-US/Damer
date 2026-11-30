# Measured Spark results, 2026-11-30

P0 ended with host resets. E0 passed its launch contracts and sanitizer checks. E1/E1b established the synthetic expert-parallel paths, including host interference and retained failures. E2 completed a same-RC comparison after NCCL and Mesh baseline attempts failed. These results measure synthetic MoE work and control paths; they exclude attention, trained weights, full parameter residency and complete application decode.

Native evidence: [P0 observation](../p0-20261130T110938Z/coordinator-observation.md), [E0](../e0-20261130T111451Z/README.md), [E1/E1b](../e1b-20261130T123600Z/README.md), [E2 same RC](../e2-20261130T134100Z/README.md).

![Measured median latency and CPU ratios](primary-ratios.png)

Ratios divide B1’s observed median by D’s observed median. Values above one mean D uses less time or CPU. Only completed valid cases enter the figure; lines connect measured batches.

## Evidence and scope

| Experiment | Completed measured coverage | Missing or failed coverage |
|---|---|---|
| P0 | No usable direct path; both hosts reset in request 003 | No successful CQ/payload result; exact reset instruction not isolated |
| E0 | 600 trials / 120 configurations; static/dynamic, five paths | One-block integer tasks only |
| E1 clean | B1/B2/D, global batches 1..256, five trials, 60 layers | Earlier reference failures retained; corrected large batches rerun |
| E1b isolated proxy core | B1/B2/D, global batches 1..256, five trials | Twenty workers share CPUs 1..19; proxy uses CPU 0 |
| E1b shared proxy core | B1 1..8; D 1..16; B2 1..32, five trials | B1 16/32 timed out; D32 not started; larger batches not requested |
| E2 same RC | B1/D, per-microbatch batches 1..128, five trials; 80 complete loops / 320 valid stage records | No complete NCCL/Mesh/B2 baseline; no E2 interference result |

All full E1 samples are paired within one request and must come from completed valid processes. E2 requires all four valid completed stages in the same request and uses only stage zero’s loop timer. Failed and partial runs remain in their original evidence directories. B2 is a static graph, capacity-padded baseline and is separated from the primary B1/D comparisons. B3, count-skipping static graphs and compiled descriptor-policy execution remain unmeasured.

## E0: local launch control

The following point uses a dynamic DAG, 256 elements and 256 tasks per submission. Units are microseconds per task. Graph replay uses generic kernels that read the device branch; conditional and tail launch choose explicit branch bodies. This does not isolate identical control overhead or reproduce expert arithmetic.

| Path | CUDA event p50 (us/task) | Process CPU p50 (us/task) |
|---|---:|---:|
| conditional | 9.487150 | 0.139013 |
| graph | 1.299062 | 0.061744 |
| host | 18.597813 | 20.633369 |
| persistent | 0.265938 | 0.062650 |
| tail | 5.195788 | 0.080581 |

At this point graph replay is faster than conditional and tail launch. The measured result supplies no general speed advantage for those new paths.

## E1: clean cuBLAS comparison

Batch is global tokens per EP=2 step. B1 uses host-controlled NCCL; D uses GPU control and RC writes through a pinned descriptor proxy. Transport, allocation attributes and expert submission organization differ. The latency gap therefore cannot be attributed entirely to GPU scheduling.

| Global batch | B1 p50 (ms) | D p50 (ms) | B1 / D latency | B1 process CPU (ms/token) | D process CPU (ms/token) | D proxy CPU (ms/token) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 133.194 | 81.393 | 1.636 | 181.018 | 164.101 | 163.619 |
| 2 | 214.293 | 143.088 | 1.498 | 186.359 | 143.713 | 143.463 |
| 4 | 316.467 | 241.421 | 1.311 | 145.367 | 121.044 | 120.907 |
| 8 | 464.363 | 397.856 | 1.167 | 113.601 | 99.602 | 99.514 |
| 16 | 733.566 | 645.182 | 1.137 | 90.331 | 80.736 | 80.681 |
| 32 | 1154.260 | 1069.688 | 1.079 | 72.202 | 66.914 | 66.862 |
| 64 | 1772.435 | 1743.838 | 1.016 | 55.945 | 54.532 | 54.504 |
| 128 | 2712.599 | 2866.638 | 0.946 | 44.221 | 44.464 | 44.440 |
| 256 | 4177.245 | 4758.134 | 0.878 | 34.932 | 36.499 | 36.476 |

D is faster at the smaller clean batches and slower at 128/256. Its descriptor proxy consumes substantial CPU throughout the timed interval; this is not CPU-free execution. Logical weight GB/s is executed BF16 matrix bytes divided by full-step time, not measured DRAM traffic. Submission counters cover selected explicit work kernel/graph calls; cuBLAS, route readbacks and communication counters are separate. No complete host API trace was collected. Timing, event, synchronization and library-internal calls are excluded from those submission counters.

## E1b: interference

Values below divide each interference p50 by that mode’s measured clean p50. Isolated placement excludes proxy CPU 0 from the twenty stress workers; shared placement uses all CPUs 0..19. Worker CPU is outside the measured decode process CPU. Missing values stay unavailable, including samples from timed-out processes.

| Placement | Global batch | B1 / clean latency | D / clean latency | B1 / D latency |
|---|---:|---:|---:|---:|
| isolated | 1 | 2.287 | 1.225 | 3.055 |
| isolated | 2 | 1.505 | 1.044 | 2.159 |
| isolated | 4 | 1.033 | 1.082 | 1.251 |
| isolated | 8 | 1.546 | 1.016 | 1.775 |
| isolated | 16 | 2.660 | 1.071 | 2.824 |
| isolated | 32 | 2.271 | 1.050 | 2.335 |
| isolated | 64 | 1.508 | 1.039 | 1.475 |
| isolated | 128 | 2.311 | 0.989 | 2.212 |
| isolated | 256 | 1.304 | 0.985 | 1.162 |
| stress | 1 | 3.874 | 1.024 | 6.191 |
| stress | 2 | 30.561 | 1.047 | 43.732 |
| stress | 4 | 41.031 | 2.735 | 19.663 |
| stress | 8 | 42.184 | 1.969 | 25.011 |

D16 under shared-core stress completed without a completed B1 counterpart and remains visible in the full E1 summary. B2 is also retained there. Shared-core B1 batch 1 records longer wall time and less process CPU than D; a smaller process CPU value alone does not imply faster service. No scheduler trace was collected to attribute that off-CPU interval. Five trials do not establish stable latency tails.

## E2: physical-ring same-RC comparison

The physical order is 9773 → d1d8 → 44d7 → d5fe → 9773. Each stage executes 15 MoE layers with four microbatches in flight. One loop completes four times the per-microbatch batch. Stage zero’s GPU globaltimer spans all four returns without cross-host clock subtraction. Feedback is normalized to RMS 1/256 from the second round, identically in every mode and reference.

B1 is **host-driven, same transport**: four workers poll arrivals, launch actual-count work, synchronize and post RC writes. D uses device tail graphs, GPU-polled arrivals and one pinned descriptor proxy per host. Both use the same registered pinned-memory payload and RC post implementation. Expert submission organization also differs. CPU sums each stage’s local timed interval and includes arrival spinning; it excludes setup and reference validation.

| Batch per microbatch | B1 loop p50 (ms) | D loop p50 (ms) | B1 / D latency | B1 process CPU (ms/token) | D process CPU (ms/token) | D proxy CPU (ms/token) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 296.388 | 272.928 | 1.086 | 698.419 | 222.720 | 222.400 |
| 2 | 465.624 | 447.682 | 1.040 | 549.506 | 182.727 | 182.525 |
| 4 | 763.765 | 745.949 | 1.024 | 443.305 | 152.101 | 151.982 |
| 8 | 1222.658 | 1213.319 | 1.008 | 354.387 | 124.024 | 123.945 |
| 16 | 1955.855 | 1936.755 | 1.010 | 283.930 | 99.191 | 99.112 |
| 32 | 3140.708 | 3079.378 | 1.020 | 227.165 | 78.393 | 78.349 |
| 64 | 4879.607 | 4779.490 | 1.021 | 180.052 | 60.835 | 60.804 |
| 128 | 7058.151 | 6943.867 | 1.016 | 145.314 | 44.334 | 44.307 |

All 320 stage records passed the unchanged numerical reference tolerance; maximum absolute error was `1.05053186417e-06` and state errors were zero. Passing tolerance does not imply bitwise identity. The same-transport result shows modest latency gains and a larger reduction in measured process CPU. Both modes record the same RDMA payload lengths. Payload lengths include arrival flags and exclude protocol overhead. NIC snapshots include initialization and warmup; timed physical wire bytes remain unmeasured.

Original host-driven NCCL B1 attempts failed before any complete four-stage comparison. The Mesh retry also supplied no complete validated baseline. Those failures remain separate evidence and cannot be treated as slow timings. Only request 017 supplies the B1/D ratios above; older D-only requests are not pooled into them.

## Observed steps and variation

Each full case records five successive steps with newly drawn routes, rather than five repetitions of an identical route. In E2 the first measured round uses the original input; later rounds use normalized feedback. Matching the trial index compares the same synthetic route/input sequence across modes. E1 and E2 run the modes in fixed B1, B2 when requested, D order within each batch; they do not randomize treatment order. No inference about statistical significance or thermal-order effects follows from these five steps.

![Observed step ranges](observed-ranges.png)

Dots show every completed step; lines show medians; bars show the observed minimum and maximum. Missing and timed-out cases contribute no points. The CSV retains the individual matched-step durations and request/commit provenance.

| E2 batch/microbatch | Minimum matched B1/D latency | Maximum matched B1/D latency | Steps with lower D latency |
|---:|---:|---:|---:|
| 1 | 1.072 | 1.098 | 5/5 |
| 2 | 0.980 | 1.078 | 3/5 |
| 4 | 1.001 | 1.030 | 5/5 |
| 8 | 1.004 | 1.044 | 5/5 |
| 16 | 0.995 | 1.019 | 4/5 |
| 32 | 1.009 | 1.029 | 5/5 |
| 64 | 0.990 | 1.047 | 4/5 |
| 128 | 1.006 | 1.017 | 5/5 |

Some E2 matched-step ratios cross one despite the lower D median. The small median gaps should be read together with this variation. Every matched step has equal logical expert weight bytes between B1 and D; this count measures executed work, not physical memory traffic.

## Provenance and reproduction

E0 source: `workloads/spark_fabric/results/e0-20261130T111451Z`. Combined E1 source: `workloads/spark_fabric/results/e1b-20261130T123600Z`. E2 source: `workloads/spark_fabric/results/e2-20261130T134100Z`. `report.json` lists request and commit provenance for every comparison and SHA256 hashes of raw JSONL, manifests, case statuses, pending cases and stress placement/shutdown evidence. Raw files are never rewritten by this script.

The combined E1 summary includes 345 completed paired observations, 9 excluded partial pairs and 6 unpaired records. Final E2 has 80 completed loops and no exclusions. See each result directory’s README for its source-specific failures and native manifests.

The four-Spark window was released after request 017, before 13:47 UTC. No later Spark execution is part of this result. P0 is closed; no further GPU-visible NIC MMIO probe is run. E3 is excluded. The paper is unchanged.

```sh
python3 workloads/spark_fabric/report_results.py --e0 workloads/spark_fabric/results/e0-20261130T111451Z --e1 workloads/spark_fabric/results/e1b-20261130T123600Z --e2 workloads/spark_fabric/results/e2-20261130T134100Z --output workloads/spark_fabric/results/summary-20261130T134100Z
```
