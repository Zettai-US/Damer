# E1 clean sweep, hand-written kernels: request 008-e1-clean

Both hosts exited zero, but the case-level results are incomplete. Source:
`e6621ac4863fce23df80d76131bfd9d665383b5d`. Native manifests record the
image digest, driver, CUDA version and host. All raw outputs are retained.

All 240 full-layer rank observations passed the CPU reference. Of these,
230 belong to cases that completed on both ranks (115 paired observations,
23 configurations, five trials each). Ten rank observations belong to B2
processes killed at the 150-second case timeout: four samples at batch 64
and one at batch 128 per rank. These samples remain in raw JSONL and the
analysis `partial_process_observations`, and are excluded from primary
figures. B2 and D at batch 256 were not started before the request budget.
The outer request exit code does not mean every case completed.

`python3 workloads/spark_fabric/plot_e1.py DIRECTORY` regenerates the summary
and figures from paired measured data. B1 covers batches 1..256; completed
B2 covers 1..32; D covers 1..128. Every completed configuration has five
observed samples. GPU duration is the larger per-rank globaltimer interval;
CPU time sums both ranks, with proxy time also listed separately. Five
samples do not establish a stable p99. Setup, warmup and validation are
outside the timed region. NIC snapshots cover the whole process and are
not a timed wire-byte measurement.

These are full 60-layer synthetic MoE shape/transport runs using scalar
BF16 dot-product kernels, reused expert-specific constant matrices, seeded
Zipf routes and simplified residual arithmetic. They exclude attention,
trained weight residency, learned router GEMM and generation. B2 computes
all experts at worst-case capacity; B1/D compute actual counts. This is not
an optimized grouped-GEMM comparison. B3 and compiled descriptor policy
execution are unimplemented/unmeasured. Interference has not yet run.

The coordinator reviewed these timings and required cuBLAS projections
before further E1 comparisons: scalar kernel cost hides launch/dispatch
effects. These figures remain evidence of the hand-written implementation.
