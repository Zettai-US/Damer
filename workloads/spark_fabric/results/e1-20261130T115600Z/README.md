# E1 cuBLAS clean run, request 010

Source bddc2dc5037e10c139fdd55d076164442706a624. Both hosts returned 1 because six paired large-batch cases failed their reference checks. All raw logs, manifests, image replacement logs and observations are retained.

Transport contracts and all two-layer checks passed. Full 60-layer B1/B2/D completed batches 1,2,4,8,16,32,64 with five trials each: 105 completed valid paired observations. Each mode failed batch 128 on trial 2 at rank 0, and batch 256 on trial 0 at rank 1; both ranks terminated each failed case. Failed process samples are excluded from primary figures even if a particular rank/sample passed.

The maximum absolute discrepancies were identical in all three modes: 0.0000424552708864 at batch 128/trial 2/rank 0 and 0.0000153891742229 at batch 256/trial 0/rank 1. A separate CPU arithmetic diagnostic replaced sequential FP32 reference gate/up accumulation with FP64 accumulation followed by the original FP32 activation. It reproduced those exact two discrepancies at token 92 and token 255, respectively. The diagnostic output is retained here. This identifies a reference reduction rounding problem; it does not retroactively validate failed native samples. A corrected reference must be rerun natively with the same tolerance.

Figures report only measured valid completed cases, separate cuBLAS from scalar kernels, and report summed process CPU with proxy CPU apart. Logical weight GB/s is matrix bytes divided by full step duration, not measured DRAM traffic. Zipf imbalance produces unequal rank throughput. No wire-traffic, complete inference, B3 or descriptor-policy result is claimed.
