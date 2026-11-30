# E0: GB10 launch paths, 2026-11-30

Request `006-e0-cuda13`, source `0c8b40da93af7cf95de8dd0d6d0dd2e0370327ce`,
completed on spark-9773 with exit code 0. The manifest records image digest,
driver and CUDA versions. All 600 observations validated against the integer
reference: two DAGs, three element counts (256, 4096, 65536), four task counts
(1, 8, 64, 256), five paths, five randomized trials. Every submission was
replayed ten times. All six contract cases passed across every path. All eight
conditional/tail memcheck and synccheck runs reported zero errors.

Figures and analysis come from `../../plot_e0.py`. Raw JSONL retains original
units: `gpu_ms` and `process_cpu_ms` are milliseconds for ten submissions;
`device_task_ns` is the accumulated device interval in nanoseconds. Every
figure divides by tasks times repeats and displays microseconds per task.
Both summaries preserve raw-field names although their values have already
been converted to microseconds per task. The top-level summary includes an
explicit units map; the native Spark summary is retained unchanged.
CUDA event intervals include submission gaps; globaltimer spans initialization
through the final task of each submission. Setup, graph construction and
warmup are outside the measured region. CPU values use the process CPU clock,
with blocking CUDA synchronization.

For the dynamic DAG at 256 elements and 256 tasks per submission:

| Path | Median event us/task | Median process CPU us/task |
| --- | ---: | ---: |
| Host | 18.597813 | 20.633369 |
| Graph | 1.299062 | 0.061744 |
| Conditional | 9.487150 | 0.139012 |
| Tail | 5.195788 | 0.080581 |
| Persistent | 0.265938 | 0.062650 |

These are launch/control microbenchmarks using one 256-thread block and
integer transforms, not dense expert arithmetic or distributed decode.
The dynamic next transform depends on device data; graph replay uses a
fixed sequence of generic kernels that read the route on the GPU, whereas
conditional and tail paths select explicit branch bodies. Five trials show
observed spread, not a stable tail-latency estimate. Only spark-9773 was timed.
No communication, host interference, trained weights or full application
performance is measured here. Future transport/decode targets also compiled
on this host; their compilation does not establish correctness.
