# Production serving under host interference

The production DeepSeek-V4.1-Flash SGLang TP4/EP1 endpoint completed all 36 points in the revised clean/partial/all-core matrix: 32 successful measured requests per point, 1,152 in total, each reporting 256 emitted completion tokens. Nine warmups are separate. Every measured and warmup request has a unique nonce and fresh HTTP connection.

Actual prompt ranges are 1,015-1,027, 8,015-8,028 and 32,015-32,029 tokens. Offered concurrency is 1/4/16/32; the serving admission limit is 16. Actual full/SWA capacities are 97,280/84,480 tokens. TTFT ends at the first nonempty reasoning or content delta. Standard TPOT is (end-to-end duration - TTFT)/(primary completion tokens - 1). Output throughput divides successful primary completion tokens by the complete point wall interval. The first-to-last-delta metric is also retained.

| Placement | TTFT / clean | TPOT / clean | End-to-end / clean | Output throughput / clean |
|---|---:|---:|---:|---:|
| 20 workers, CPUs 10-19 | 0.945-1.327 | 0.915-1.050 | 0.948-1.136 | 0.915-1.052 |
| 20 workers, CPUs 0-19 | 0.981-1.538 | 1.006-1.447 | 1.001-1.355 | 0.724-0.947 |

Ranges cover ratios of the twelve point medians, or whole-point throughput. They are descriptive observations from one fixed clean/partial/all-core order. Worker method is matrixprod, stress-ng 0.17.06, with 512 MiB per container; observed worker memory is about 32-40 MiB. All four hosts have driver 580.173.02. Worker placement, engagement, native logs and cleanup receipts are in host-evidence/028-serving-stress. CPU-mask selection also changes available capacity, core selection and contention. These endpoint results support production host-interference sensitivity; they do not isolate scheduler cost or establish a Damer serving speedup.

![Client-visible measured serving metrics](serving-metrics.png)

## Token accounting and authoritative summaries

There are 798 reasoning-detail counters exceeding primary completion count. The installed output-streamer source reports completion as clipped emitted token-ID length; reasoning can count an accepted speculative run before output clipping. See the separate live-source evidence README and its original file hashes. Subdivisions are diagnostic, never substituted for completion count or added to it. The client conservatively withheld token metrics on those responses. serving-summary.json and serving-summary.csv are the authoritative offline recomputation from primary usage and retained timestamps. All 1,152 primary records have valid integer counts within the ceiling and total=prompt+completion. SSE chunks are not counted as tokens.

Run from the repository root:

```sh
python3 workloads/spark_fabric/analyze_serving.py workloads/spark_fabric/results/deepseek-serving-20261130T202502Z
python3 workloads/spark_fabric/export_paper.py --serving-source workloads/spark_fabric/results/deepseek-serving-20261130T202502Z/serving-summary.json --output /workspaces/paper/generated
```

Raw per-request SSE, timing, usage and request bodies remain under clean/, partial/ and stress/. Bench manifests retain exact client SHA-256 and Git revision; the two client hashes differ only in accepted placement choices. Point wall checkpoints preserve throughput denominators. No stream failed and no point is partial in the revised matrix. The original affinity-excluding condition is unexecutable because every production thread permits all CPUs 0-19. The coordinator supplied CPU10-19 as an explicitly labelled partial placement; it is never labelled isolated.

## Source, condition and cleanup receipts

Before/after process arguments, checked source hashes, affinities and selected serving settings agree on all four hosts; server-comparison.json and host-evidence/029-serving-after retain the comparison. Host-evidence/030-serving-metrics includes a live production counter snapshot. Host-evidence/031-serving-runtime captures actual runtime mounts and nonsecret process environment. The mounted runtime library file is named libnccl.so.2.30.7 and has the archived per-file hash; the NCCL_VERSION environment string says 2.28.3-1 and is not used as runtime version evidence. Native runtime tar archives remain on the four hosts at the recorded results/031-serving-runtime paths, with SHA-256 receipts; weights were not copied.

Two startup failures occurred before affected timing: the first partial stress start used a read-only working directory, corrected to the writable /tmp; the first all-core transition attempted a root-owned build directory, corrected to the existing user-owned results directory. Their failed-start records remain under host evidence. Neither failure supplies a benchmark sample.

The laptop control route failed while the independent all-core client continued. Its entire matrix finished at 21:54:10 UTC. Direct tailnet access remained unavailable; the existing public jump and intermediate host restored control. All stress containers were stopped/removed at 22:20:41-43 UTC. Read-only after snapshots followed, and window-done was written at 22:21:17 UTC before packaging. Cleanup was delayed relative to the intended immediate-release procedure. Complete native stress intervals enclose every timed request; successful stressor exits and empty remaining-container receipts are preserved. No production service, affinity, network or gateway setting was changed by this run.
