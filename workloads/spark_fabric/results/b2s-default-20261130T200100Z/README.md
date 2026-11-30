# Static live-count WMMA versus default cuBLAS D, request 022

The request produced 210 completed paired EP=2 observations and 105 matched static/D steps. Clean and isolated-core runs cover global batches 1..256; shared-core stress covers 1/4/16. All 122 native case statuses are zero. No emitted sample failed validation; maximum absolute reference error is `2.53319740295e-07` with unchanged tolerance.

**The expert arithmetic backends differ:** B2-strong uses fixed captured WMMA grids that read live counts and skip empty tiles; default D uses cuBLAS BF16 count-selected graphs. These ratios measure the complete implementations and cannot isolate scheduling cost. The matched-WMMA comparison is separately retained in request 019. Both paths use actual-count RC payloads and a pinned forwarding thread. Logical matrix bytes, descriptor counts and RC payload lengths agree for every matched rank/step; tensor-core tile counts are specific to WMMA and are not compared to cuBLAS.

| Placement | Global batch | Static WMMA p50 ms | cuBLAS D p50 ms | Static / D | Static / clean | D / clean |
|---|---:|---:|---:|---:|---:|---:|
| clean | 1 | 119.001 | 84.465 | 1.409 | 1.000 | 1.000 |
| clean | 2 | 202.219 | 146.949 | 1.376 | 1.000 | 1.000 |
| clean | 4 | 334.928 | 250.052 | 1.339 | 1.000 | 1.000 |
| clean | 8 | 546.317 | 403.825 | 1.353 | 1.000 | 1.000 |
| clean | 16 | 875.008 | 660.094 | 1.326 | 1.000 | 1.000 |
| clean | 32 | 1384.628 | 1084.503 | 1.277 | 1.000 | 1.000 |
| clean | 64 | 2164.804 | 1763.010 | 1.228 | 1.000 | 1.000 |
| clean | 128 | 3346.945 | 2853.944 | 1.173 | 1.000 | 1.000 |
| clean | 256 | 5152.363 | 4705.288 | 1.095 | 1.000 | 1.000 |
| isolated | 1 | 119.971 | 85.560 | 1.402 | 1.008 | 1.013 |
| isolated | 2 | 206.375 | 147.619 | 1.398 | 1.021 | 1.005 |
| isolated | 4 | 341.238 | 248.280 | 1.374 | 1.019 | 0.993 |
| isolated | 8 | 551.709 | 410.855 | 1.343 | 1.010 | 1.017 |
| isolated | 16 | 878.131 | 661.925 | 1.327 | 1.004 | 1.003 |
| isolated | 32 | 1392.155 | 1088.916 | 1.278 | 1.005 | 1.004 |
| isolated | 64 | 2182.451 | 1778.174 | 1.227 | 1.008 | 1.009 |
| isolated | 128 | 3365.453 | 2851.794 | 1.180 | 1.006 | 0.999 |
| isolated | 256 | 5177.585 | 4725.256 | 1.096 | 1.005 | 1.004 |
| stress | 1 | 123.147 | 485.584 | 0.254 | 1.035 | 5.749 |
| stress | 4 | 434.362 | 253.120 | 1.716 | 1.297 | 1.012 |
| stress | 16 | 2054.240 | 1362.346 | 1.508 | 2.348 | 2.064 |

![Measured full-step latency](e1-latency_us.png)

## Placement, scope and reproduction

Twenty matrix-product stress workers use CPUs 1..19 for isolated placement and 0..19 for shared placement; the forwarding thread uses CPU 0. Placement and worker shutdown evidence are retained per host. Owned weight-download containers were paused before the request and resumed on exit. Clean means no stress workers; it does not establish an otherwise idle operating system.

Each case measures five successive 60-layer routed steps in fixed static-then-D order. These are synthetic BF16 constant expert matrices, without attention, trained parameter residency or end-to-end serving. No significance or stable-tail claim follows from five steps. Process CPU includes forwarding and its separate counter must not be added twice. Physical timed wire bytes and a full host API trace were not measured. No PP=4, NCCL EP or serving result belongs to this request.

There are 0 incomplete static/D matches and 0 unstarted cases in the archived rows. Failed/partial records, if any, stay in the summaries and never supply timings. The two-Spark window was released immediately after completion, before analysis. Raw JSONL, manifests, logs, native statuses, NIC snapshots, request script and pause/resume evidence remain unchanged. Run `python3 analyze.py` to regenerate summaries, figures and matched-work comparisons. `evidence-manifest.json` hashes all archived native evidence.
