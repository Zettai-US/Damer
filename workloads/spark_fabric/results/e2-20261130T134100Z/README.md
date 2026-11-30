# E2 same-transport four-stage result, request 017

All four request processes and all 64 case processes exited zero. All 320 stage records passed the numerical reference tolerance. State errors were zero; the maximum absolute numerical error was `1.05053186417e-6`. There are 80 complete four-stage observations: B1 and D, eight batches 1..128, five trials each. No failed, partial, duplicate, unpaired or budget-pending case is present.

B1 is **host-driven, same transport**: four host workers poll arrivals, submit actual-count cuBLAS stage work, synchronize their streams and post RC writes directly. D uses GPU control, GPU-written descriptors, GPU arrival polling and one pinned descriptor proxy per host. Both use the same registered pinned-memory payload, adjacent physical links and RC write implementation. B1 has no proxy; D proxy CPU is included in process CPU and also reported separately. The expert submission organization also differs, as documented in the main README.

Only request 017 enters these comparisons; previous D measurements and failed NCCL/Mesh attempts remain in their original directories. Both modes use source `bdc0242b27e9b99c479e951146865e47ac538965`. The manifest records each host’s image digest, CUDA, driver and libraries.

| Tokens per microbatch | B1 loop p50 (ms) | D loop p50 (ms) | B1 / D |
|---:|---:|---:|---:|
| 1 | 296.388 | 272.928 | 1.086 |
| 2 | 465.624 | 447.682 | 1.040 |
| 4 | 763.765 | 745.949 | 1.024 |
| 8 | 1222.658 | 1213.319 | 1.008 |
| 16 | 1955.855 | 1936.755 | 1.010 |
| 32 | 3140.708 | 3079.378 | 1.020 |
| 64 | 4879.607 | 4779.490 | 1.021 |
| 128 | 7058.151 | 6943.867 | 1.016 |

Loop latency uses stage zero’s GPU timer over four microbatches, 15 MoE layers per stage and one returned feedback round. Batch is per microbatch, so one loop completes four times that many tokens. The comparison shows a modest latency reduction that narrows as batch grows; it does not isolate scheduling alone. Five trials provide observed percentiles, not a stable latency-tail estimate. Synthetic BF16 weights are reused across layers; attention, trained-weight residency and complete application decode are not measured. Logical weight throughput is not hardware memory traffic. NIC snapshots cover setup/warmup as well as timing and do not establish timed physical wire bytes.

No four-stage B2, interference, count-skipping graph or compiled descriptor-policy performance result is available. Native NCCL and Mesh failures remain retained. P0 remains closed with host resets; this run uses only the descriptor fallback.

The four-Spark window was released via `done-4spark` at 13:41 UTC immediately after this final request returned. No further Spark request is submitted.

Reproduce the summary and figures from this directory:

```sh
python3 workloads/spark_fabric/plot_e2.py workloads/spark_fabric/results/e2-20261130T134100Z
```
