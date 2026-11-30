# E1b shared-core interference, request 012

Source 0c99ec7039b19a2d87374a8e9ff0635bb28cf141. Both request processes exited 1 because B1 at batches 16 and 32 reached the 150-second per-case timeout. Every emitted reference sample passed, with maximum absolute error 2.53319740295e-7. All full cases use 60 layers and five requested trials. Transport and two-layer smoke checks passed.

The completed shared-core cases provide 75 paired observations: B1 batches 1,2,4,8; D batches 1,2,4,8,16; and B2 batches 1,2,4,8,16,32. B1 16/32 emitted three paired samples before timeout; these remain in the raw evidence and are excluded from the figures. D batch 32 was not started because the request budget was reached. These missing cases are not assigned values.

Twenty stress-ng matrixprod workers share CPUs 0..19 with the descriptor proxy pinned to CPU 0. Both stress processes exited zero after shutdown. Placement and native stress logs are retained. The combined figures contain 345 completed paired observations: 135 clean, 135 isolated-core and 75 shared-core. They also disclose nine partial paired observations and six unpaired records across all source requests; none enter primary figures.

At batch 1, shared-core p50 durations are B1 515.980 ms and D 83.343 ms, or 3.874x and 1.024x the respective measured clean p50. At batch 8 they are 19588.798 ms and 783.213 ms, or 42.184x and 1.969x clean. Five trials do not establish stable tail latency. CPU time includes host spinning; proxy CPU is listed separately. Logical weight GB/s is executed matrix bytes divided by measured full-step time, not hardware DRAM traffic.

B2 is a static graph, capacity-padded baseline; primary figures compare B1/D. Synthetic BF16 MoE-only work excludes attention, trained weights, full parameter residency, descriptor-policy execution and physical wire-byte measurements. These limits and the timed-out B1 cases remain part of the result.

```sh
python3 workloads/spark_fabric/plot_e1.py workloads/spark_fabric/results/e1b-20261130T123600Z --include workloads/spark_fabric/results/e1-20261130T115600Z --include workloads/spark_fabric/results/e1-20261130T122100Z
```
