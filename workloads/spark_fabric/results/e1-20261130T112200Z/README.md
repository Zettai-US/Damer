# E1 paired correctness bring-up

Request `007-e1-paired-smoke`, source `7bec651`, exited zero on spark-9773
and spark-d5fe. Both manifests, raw JSONL, process outputs and NIC counter
snapshots are retained. The descriptor transport passed 64 bidirectional
rounds on each host: 192 descriptors, no payload mismatch or proxy error.
The proxy was pinned to one allowed core and reports its thread CPU clock.

All twelve decode samples per host passed: B1, B2 and D at global batches
1 and 4, two layers, two samples per configuration. The largest absolute
reference error was zero on every checked sample. The reference checks
all owned output elements. These runs use the specified 4096 hidden size,
1024 intermediate size, 512 experts and top-10 routing, with the documented
constant BF16 synthetic weights. They establish correctness for these
small cases only. They do not establish 60-layer correctness, larger-batch
correctness or E1/E1b performance. Smoke observations are excluded from
full-layer figures. Physical wire bytes are unmeasured; raw NIC counters
cover whole processes, including setup and warmup.

`../../plot_e1.py` produces an empty full-layer summary for this directory,
as intended. Full-layer clean and host-interference sweeps follow separately.
