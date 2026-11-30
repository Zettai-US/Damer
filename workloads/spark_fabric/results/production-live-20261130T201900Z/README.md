# Live production source and placement

Read-only inspection identifies SGLang `0.0.0.dev1+gda64c5cbb`, Torch `2.13.0+cu130`, Triton `3.7.1`, FlashInfer `0.6.18`, Transformers `5.12.1`, and Tokenizers `0.22.2`. Production uses DeepSeek-V4.1-Flash, four TP ranks, EP=1, DSPARK speculation, max-running-requests 16, and an actual full/SWA capacity of 97,280/84,480 tokens. Configured max-total-tokens is a different ceiling and does not establish resident capacity.

The initial 15 source hashes agree across all four hosts. Rank-zero source text and supplemental speculative/streaming source are retained with individual hashes. Configuration endpoints on worker hosts returned 404; their process arguments and all-thread affinities remain captured. Every serving thread permits CPUs 0-19. This union covers all host CPUs, so a stress placement excluding production affinities has an empty CPU set. The production placement was unchanged.

The production containers use the k3s runtime rather than the experiment Docker daemon. Source collection ran read-only Python with bytecode writing disabled, followed by extraction in a one-CPU/512-MiB Docker container. It neither loaded weights nor changed the running deployment. Earlier installed-image snapshots do not replace this live identity.

## Completion-token accounting

The normal successful output path keeps completion count separate from reasoning count:

- `srt/managers/scheduler_components/batch_result_processor.py`, lines 1015-1018: append an accepted speculative run, update reasoning count, then check completion.
- `srt/managers/schedule_batch.py`, lines 2075-2094: reasoning accounts the accepted run. Lines 1874-1878 set the output-cap finish position. Lines 1367-1371 expose output IDs sliced at that position.
- `srt/managers/scheduler_components/output_streamer.py`, lines 459-461 and 489-494: emit deltas from the clipped prefix, report reasoning separately, and use the clipped prefix length as completion count.
- `srt/managers/detokenizer_manager.py`, lines 466-469, and `tokenizer_manager.py`, lines 2350-2354 and 2427-2431: forward cumulative counts and accumulate the clipped ID deltas.
- `srt/entrypoints/openai/serving_chat.py`, lines 1903-1907 and 2149-2167, and `usage_processor.py`, lines 73-87 and 120-125: emit final usage preserving the primary completion count.

This supports the primary completion count as the emitted token denominator. Reasoning may count a speculative run before clipping and exceed that denominator. The exact accepted runtime ID sequence for the short request was not captured; speculative overshoot is a source-grounded explanation rather than a traced runtime event. Reasoning/text subdivisions are excluded from token-rate analysis. Never substitute reasoning count, sum the counters or treat SSE chunks as tokens. Gateway primary-count passthrough was not independently source-audited; the campaign uses the authorized production alias and records its responses unchanged.

The first client's consistency guard conservatively leaves token-normalized metrics empty when reasoning exceeds completion. `analyze_serving.py` recomputes them offline from primary completion usage using the source chain above, retaining the discrepancy count. It additionally requires positive completion within the request ceiling and total=prompt+completion. TTFT and end-to-end latency depend only on complete valid streams and client timestamps.
