# E2 two-stage native validation, request 013

Source e77e64662e4299150b6db7b1c6f031587478c37f. Both Spark request processes exited zero. B1, B2 and D each passed batches 1 and 4, two feedback rounds, 15 layers per stage and four concurrent microbatches. All 24 stage observations passed both state and numerical references; the maximum absolute error was zero. All 12 native case processes exited zero. The summary pairs these into 12 complete two-stage checks, with no failed, partial, unpaired or duplicate records.

The topology is spark-9773 -> spark-d5fe -> spark-9773 on the adjacent 10.100.0.0/30 link. D uses GPU-written descriptors, GPU arrival polling and one pinned outgoing descriptor proxy per host. No device MMIO mapping is used. B2 is the static graph, capacity-padded baseline. Raw observations, manifests, native stdout/stderr, case statuses, NIC counter snapshots, topology inventory and the submitted request are preserved here.

These checks execute 30 synthetic BF16 MoE layers per loop, not the 60-layer PP=4 experiment. Stage-zero GPU timing is retained in raw data but excluded from four-stage performance figures. Attention, trained weights, full parameter residency, descriptor-policy evaluation and physical wire-byte measurements are not covered. The next experiment uses the physical four-stage ring after this committed correctness result.

```sh
python3 workloads/spark_fabric/plot_e2.py workloads/spark_fabric/results/e2-20261130T124000Z
```
