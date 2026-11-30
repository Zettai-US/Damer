# Compiled descriptor policy, request 021

The pinned bpftime runtime built natively on both Sparks. Every emitted EP and two-stage pipeline sample passed the unchanged reference. Per-descriptor probes execute the compiled BPF through the userspace interpreter, not a native replacement. Five blocks average 100,000 calls per descriptor size and policy; warmup is separate. Clock-bracketed interpreter intervals and whole-loop costs remain separate.

| Host | Policy | Bytes | Interpreter ns/call | Whole loop ns/call |
|---|---|---:|---:|---:|
| spark-9773 | direct | 4 | 214.4 | 259.3 |
| spark-9773 | direct | 8192 | 214.3 | 259.0 |
| spark-9773 | direct | 16384 | 216.7 | 261.5 |
| spark-9773 | direct | 65536 | 217.0 | 261.8 |
| spark-9773 | size-tiered | 4 | 224.6 | 269.8 |
| spark-9773 | size-tiered | 8192 | 224.5 | 269.5 |
| spark-9773 | size-tiered | 16384 | 219.9 | 264.9 |
| spark-9773 | size-tiered | 65536 | 219.9 | 265.1 |
| spark-d5fe | direct | 4 | 214.9 | 257.6 |
| spark-d5fe | direct | 8192 | 214.7 | 257.8 |
| spark-d5fe | direct | 16384 | 217.0 | 259.8 |
| spark-d5fe | direct | 65536 | 216.9 | 259.7 |
| spark-d5fe | size-tiered | 4 | 223.6 | 268.2 |
| spark-d5fe | size-tiered | 8192 | 221.8 | 266.5 |
| spark-d5fe | size-tiered | 16384 | 218.6 | 263.1 |
| spark-d5fe | size-tiered | 65536 | 217.6 | 262.0 |

## Whole-step EP=2 effects

| Global batch | Disabled ms | Direct policy ms | Size-tiered ms | Direct / disabled | Tiered / disabled |
|---:|---:|---:|---:|---:|---:|
| 1 | 85.458 | 85.900 | 85.452 | 1.0052 | 0.9999 |
| 4 | 248.434 | 249.914 | 251.373 | 1.0060 | 1.0118 |
| 16 | 657.422 | 658.517 | 670.633 | 1.0017 | 1.0201 |
| 64 | 1777.720 | 1768.346 | 1841.590 | 0.9947 | 1.0359 |

![Measured policy effects](policy-effect.png)

Direct and size-tiered execute the same policy structure and priorities. Size-tiered selects direct RC through 8192 bytes and 8192-byte chunks above it; direct selects one write for every payload. The compiled path change changes actual verbs-write counts. Every timed policy call corresponds to one descriptor; matched policy variants have equal logical matrix work, RC payload bytes and returned-priority sums. E1 chunked descriptors use two writes; arrival flags stay ordered after completed payload chunks.

Returned priority is recorded, but one descriptor is outstanding at a time, so this is not evidence of hot-fetch/cold-eviction queue ordering. The demonstration classifies descriptor lengths. Process CPU includes the forwarding thread. Owned downloads were paused during these measurements and resumed by cleanup; pause/resume logs are retained. Modes run in fixed disabled/direct/size-tiered order, with five steps; small median differences do not establish statistical significance.

The two-stage pipeline has 18 completed loops / 36 stage records over three batches and three policies, two steps each. Its timings and counters are retained in comparison.json and summary.csv as `e2-smoke`; they supply no PP=4 performance claim. Full four-stage policy effects and interference remain unmeasured here. No attention, trained weights, full parameter residency or complete serving run is measured.

`python3 analyze.py` regenerates figures, CSV and matched-work/path checks. Raw JSONL, source/build logs, policy plans and object hashes, manifests, case outcomes and exact request script stay unchanged. evidence-manifest.json hashes the archived native files.
