# Live-count static graphs, request 019

Every emitted transport, EP and two-stage pipeline check passed. The full EP=2 sweep contains 90 completed paired observations (B2-strong and D, nine batches, five steps). Both use BF16 WMMA arithmetic, actual-count transport and the same pinned descriptor forwarding core. All 45 matched steps have identical executed up/down tile counts, logical weight bytes and RC payload lengths.

| Global batch | Static p50 ms | Device-selected p50 ms | Device / static | Static CPU ms/token | Device CPU ms/token |
|---:|---:|---:|---:|---:|---:|
| 1 | 120.880 | 486.252 | 4.023 | 242.439 | 971.464 |
| 2 | 207.552 | 800.892 | 3.859 | 206.934 | 795.713 |
| 4 | 339.992 | 1293.365 | 3.804 | 170.034 | 646.001 |
| 8 | 555.954 | 2072.620 | 3.728 | 139.076 | 518.308 |
| 16 | 903.556 | 3226.421 | 3.571 | 110.822 | 401.857 |
| 32 | 1411.801 | 4934.547 | 3.495 | 87.807 | 304.760 |
| 64 | 2238.171 | 7197.762 | 3.216 | 68.523 | 223.122 |
| 128 | 3464.725 | 10043.895 | 2.899 | 52.847 | 155.118 |
| 256 | 5273.133 | 13341.827 | 2.530 | 40.744 | 103.772 |

The matched comparison favors static graphs. It does not establish the ranking against the default cuBLAS D path, because changing the arithmetic backend is a separate treatment. WMMA D selects one expert/count graph at a time; static B2-strong groups expert tiles in fixed launch grids and skips empty tiles from live counts. Partial last tensor-core tiles mask unused rows. Buffers reserve capacity but empty capacity tiles execute no matrix arithmetic.

Maximum absolute reference error over emitted EP/pipeline rows: `2.53319740295e-07`. Tolerance is unchanged. There are no invalid emitted rows; every native case-status file exited zero. EP and pipeline checks at batches 1/4/17 cover a partial 16-row tile. Two-stage pipeline checks total 12 completed loops / 24 stage rows and are excluded from PP=4 analysis.

![Measured EP latency](e1-latency_us.png)

## Scope and reproduction

- Synthetic BF16 constant matrices; no attention, trained parameters or application decode
- Both paths use the WMMA backend; default cuBLAS D was not measured in this request
- Fixed case order; five successive routed steps, no significance or stable-tail claim
- Clean means no stress workers; owned downloads ran in the background
- Pipeline evidence is two stages only; no PP=4 observation in this request

Process CPU includes forwarding; its separate counter is not added again. Raw JSONL, manifests, native logs, NIC snapshots, case statuses and the exact request script remain unchanged. `evidence-manifest.json` hashes the archived native files. `python3 analyze.py` regenerates summaries, figures and matched-work checks from those files. No other request supplies these ratios.
