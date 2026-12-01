# Result audit

Independent recomputation from raw stage records confirms 600 valid records, 150 complete four-stage loops, and zero duplicate, partial, incomplete, pending, or excluded observations. Every recorded process returns zero, every state-error counter is zero, and maximum absolute error is 1.05053186417e-6 under the original absolute-plus-relative tolerance. All 55 paired B1/D trials have equal aggregate logical weight bytes and RDMA payload lengths.

Ratios of median B1 latency to median D latency:

| Placement | Batch 1 | Batch 4 | Batch 16 | Batch 64 |
|---|---:|---:|---:|---:|
| Clean | 1.039210 | 0.993741 | 1.004172 | 1.012072 |
| CPUs 1–19 stressed | 1.019208 | 1.001630 | 1.008199 | 1.018437 |
| CPUs 0–19 stressed | 0.990222 | 1.000401 | 1.006155 | |

D's median latency reduction ranges from -0.987% to +3.773%. Median B1/D process-CPU ratios are 2.854–3.021 under clean placement, 1.499–2.217 with CPUs 1–19 stressed, and 1.540–3.461 with CPUs 0–19 stressed. Process CPU sums all four stages and includes forwarding CPU; stress-worker CPU is separate.

All-core latency relative to the corresponding clean point is 0.984–1.024 for B1 and 1.007–1.032 for D. This longer four-stage compute/movement path remains near its clean latency under both controls. It is separate evidence from the larger host-control slowdowns in the shaped EP step campaign.

Every stress log establishes twenty matrix-product workers on the recorded CPU set. All eight invocations pass all twenty workers, exit zero, report zero failed workers and zero untrustworthy metrics, and enclose the corresponding measured group.

Each compiled policy makes eight calls per stage per loop, totaling 640 calls. Direct makes eight direct actions per stage; size-tiered makes four direct and four chunked actions. At batches 1, 4, 16, and 64, writes per stage are respectively 8, 8, 8, 8 for direct and 12, 36, 132, 516 for size-tiered. All 80 stage/trial comparisons per policy preserve disabled-policy logical bytes and payload lengths. Policy bytecode and shared-library hashes match across hosts.

Median bracketed time per policy call ranges from 413 to 1398 ns for direct and 510 to 1208 ns for size-tiered, by batch. Median whole-loop duration relative to disabled is 0.99865–1.02075 for direct and 0.99011–1.01846 for size-tiered. Fixed group order and five trials per cell support descriptive medians; small differences are complete-path observations. Priority ordering and physical wire-byte counts are outside these counters.

Existing CPU jobs were present on the two endpoint hosts. Container image IDs differ across hosts, while recorded relevant packages and GPU/driver versions match. Each host executes both modes from its same binary. These records support process-CPU savings and end-to-end policy engagement, with small mixed latency differences.

The corrected upstream EP attempt builds successfully, selects the physical-pair NICs and CPU-proxy GIN backend, and connects both rings. It then fails at ep_test.cu:290 with unsupported Device API; both ranks report cuMemGdrSupport=0, globalGinSupport=0, and unsupported symmetric memory. No dispatch/combine correctness or performance follows from that attempt.
