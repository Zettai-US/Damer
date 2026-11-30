# E1 corrected large batches and isolated-core interference, request 011

Source d1997b70ccbb59212365b5f075602cd86399cef5. Both hosts exited zero. The corrected reference passed all 30 paired clean observations at batches 128/256, and all 135 paired isolated-core stress observations at batches 1,2,4,8,16,32,64,128,256. Every case runs 60 layers and five trials in B1, B2 and D. No case was pending. Transport and shortened checks also passed. The maximum absolute error across all new rank observations was 2.53319740295e-7, with the original tolerance unchanged.

Twenty stress-ng matrixprod workers ran on CPUs 1..19; the descriptor proxy remained pinned to CPU 0. Both stress processes exited zero after explicit shutdown at the end of the sweep; their placement, logs and status are retained. Process CPU includes the proxy, also reported apart. This is isolated proxy placement, not the shared-core variant.

The combined figures include request 010's completed valid clean batches 1..64 without modifying its raw evidence. They contain 270 completed paired observations: 135 clean and 135 isolated. Request 010's six partial paired samples, six unpaired records and failed case records remain disclosed in the summary and excluded from figures. The corrected reference does not retroactively validate those failures. The native clean rerun independently validates 128/256.

At batch 1, the paired p50 is 133.194 ms for clean B1 and 81.393 ms for clean D; isolated values are 304.580 and 99.701 ms (2.287x and 1.225x their measured clean values). At batch 32 the corresponding interference ratios are 2.271x and 1.050x. These are observations from five trials, not stable tail estimates. Logical weight throughput is calculated from executed matrix bytes divided by measured full-step time; it is not measured DRAM bandwidth. Raw weight_gbps is now the nonzero alias of effective_weight_gbs.

B2 remains labelled static graph, capacity-padded and is excluded from the primary B1/D comparison. These synthetic BF16 MoE-only runs exclude attention, trained weights, full parameter residency, descriptor-policy execution and physical wire-byte measurement. Manifests record source, image, CUDA, host and driver. Reproduce the combined measured-data figures with:

```sh
python3 workloads/spark_fabric/plot_e1.py workloads/spark_fabric/results/e1-20261130T122100Z --include workloads/spark_fabric/results/e1-20261130T115600Z
```
