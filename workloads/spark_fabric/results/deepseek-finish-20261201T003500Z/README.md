# Private DeepSeek finish-control comparison

This archive retains the production-derived private serving runtime, correctness checks, calibration measurements, failed startup preflights, and matched comparison inputs. The HTTP client runs in a container on the head node against loopback; the gateway and production deployment are separate coordinator-managed resources.

The checkpoint is production DeepSeek-V4.1-Flash, TP4/EP1 with DSPARK block size five. Both measured paths source the complete bundled production environment and its attention, expert, confidence-cutoff, synchronization and ownership adapters. Weights and packed Engram input are read-only. Mesh NCCL is the preserved production library. Each arm caps the full-token pool at 97,280, uses static allocation fraction 0.82, and uses a 2 GB startup staging limit. The original 0.78 allowance failed pool admission beside the existing CPU jobs; its diagnostic is retained. Cache/output files are experiment-owned. No host or production configuration changed.

The finish-control image adds device EOS/cap/continuation decisions after accepted-token finalization. Fresh result-owned tensors travel through the existing async copy/event. Host priority, invalid-vocabulary sanitization and unsupported features retain their original path. CPU batch selection, dispatch and streaming remain part of the measured server. See `docs/serving-control.md` and the checked-in image/patch source.

The initial `054-serving-stock` arm is capture-inspected stock. It uses the ordinary serving graph replay but retains the raw graph and inspects capture node types. It is calibration evidence. The strict primary comparison uses the official unmodified base (`066-serving-stock-exact`) and the GPU finish-control copy (`059-serving-gpu-finish`); the analysis keeps calibration separate.

The strict comparison contains 20 matched cells and 1,280 successful measured requests (640 per arm). Input target 1k covers clean, 20 matrix-product workers per host on CPUs 10–19, and the same workers on CPUs 0–19; clean 8k and 32k complete the matrix. Each group uses offered concurrency 1/4/16/32 with 32 requests and 256 emitted output tokens per cell. Measured concurrency matches every label; C=32 includes queueing above admission 16. Each request and warmup uses a unique prefix. Primary arms run in fixed order: GPU copy, then official stock. The earlier capture-inspected stock contributes 384 calibration requests and remains separate.

Corrected native validation returns exact output IDs and finish reasons. Eight cases cover short caps, natural EOS, and forced EOS. Eleven GPU boundary cases in 051 match the installed CPU finish oracle, including EOS/cap precedence, ignored EOS, padded tokens and invalid vocabulary. Initial rejected native requests used the wrong seed field; their separate logs remain in the archive. Earlier startup attempts retain parser, rendezvous, missing-adapter and pool-admission diagnostics.

Private startup logs are published as sanitized copies; original logs remain protected on the hosts, and 062 records original/sanitized hashes. Credentials are absent from request records and published metadata. Benchmark `authorization` fields contain a fixed description of environment-based credential handling.

Run `python3 workloads/spark_fabric/compare_serving_finish.py workloads/spark_fabric/results/deepseek-finish-20261201T003500Z` to regenerate the summary. It checks point completion, emitted-token accounting, observed client concurrency and unique prefixes, then joins only complete valid matched cells. TPOT uses end-to-end duration minus first delta, divided by emitted tokens minus one. Reasoning-token detail remains diagnostic because its pre-clipping count can exceed emitted output. Whole-point throughput uses emitted output divided by the recorded point wall interval. The strict comparison source directories and calibration source are explicit in the script.

## Matched measurements

Ratios below divide GPU finish-control by official stock. Latencies are cell medians; output rate uses all emitted tokens divided by the whole-point wall interval. Ranges describe the cells of this fixed-order campaign.

| Input | Cells | TTFT | TPOT | End-to-end | Output tokens/s |
|---|---:|---:|---:|---:|---:|
| 1000 | 12 | 0.801384–1.457106 | 0.729094–1.108017 | 0.747292–1.103005 | 0.910218–1.353650 |
| 8000 | 4 | 1.015947–1.039788 | 1.028344–1.071650 | 1.019914–1.051757 | 0.952528–0.996284 |
| 32000 | 4 | 1.006462–1.096467 | 1.002553–1.104645 | 1.010398–1.043803 | 0.959807–0.987144 |

All four hosts record positive GPU continuation, EOS and length decisions, and zero generated-count mismatches. Snapshots include activity through their recorded timestamps, including validation and warmups; they establish execution engagement. Eight native cases match exact output IDs and finish reasons against official stock. The full GPU/CPU boundary oracle covers eleven cases.

All primary stress request intervals are enclosed by the four hosts' native stress intervals. Stock all-core requests finish at 01:46:13 UTC within stress 01:40–02:00; the local stop controller resumes at 02:14 after native stress had already ended. Resource closure verifies zero owned active containers on all four at 02:42:41, and window-done is posted before import/analysis. Existing unrelated CPU jobs remain on two hosts.

### The 1k dose response

| Placement | TTFT | TPOT | End-to-end | Output tokens/s |
|---|---:|---:|---:|---:|
| clean | 0.952321–1.115882 | 0.981178–1.108017 | 1.061808–1.103005 | 0.910218–0.936980 |
| partial | 1.016478–1.457106 | 1.011077–1.036799 | 1.035898–1.075158 | 0.916957–0.964555 |
| stress | 0.801384–1.030241 | 0.729094–0.826547 | 0.747292–0.843255 | 1.177537–1.353650 |

## Raw recomputation audit

Recomputation from both the native archives and imported files agrees on all 52 arm cells, 20 primary pairs,1,664 measured requests including calibration, and 1,677 unique prefixes including 13 warmups. Every primary stream completes; emitted output is 256 tokens; client/templated-prompt hashes, settings and actual concurrency match. Point intervals enclose requests, and all-host stress intervals enclose the relevant warmups and measurements. Clean long-input runs follow completed stress lifecycles. Eight native official-stock cases match exact output IDs and finish dictionaries.

Each GPU worker snapshot records 47,200 continuations, four EOS decisions, 648 length decisions, two ineligible fallbacks and zero count mismatches. Published sanitized logs match redaction receipts; protected originals are excluded. The complete imported delta is 1,932,678 bytes, SHA256 37a37f6a3ad4c9bd5cfc9fe2f1f2276a70a04343599ec6e598e590754d9eb33a. The separate inventory lists every retained file and hash.
