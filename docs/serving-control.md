# GPU control in the production decode path

The inspected deployment runs DeepSeek-V4.1-Flash with SGLang `0.0.0.dev1+gda64c5cbb`, Torch `2.13.0+cu130`, FlashInfer `0.6.18`, TP=4, EP=1 and DSPARK speculation. Its configured block size is five; effective draft-token count is six. Admission is 16 requests. Actual full/SWA token capacities are 97,280/84,480, separately from the configured maximum token ceiling. The four hosts have identical hashes for the initially collected source files. The [live snapshot](../workloads/spark_fabric/results/production-live-20261130T201900Z/) contains configuration, thread affinity, source hashes and original source text.

## Decisions on each serving step

| Decision | Installed implementation | State and placement |
|---|---|---|
| Receive requests and select prefill versus decode | `Scheduler.event_loop_overlap`, `get_next_batch_to_run`, `update_running_batch` | CPU request queues, admission, KV availability, active request list, chunked-prefill policy |
| Prepare and launch the selected batch | `Scheduler.run_batch`, worker forward and CUDA graph runner | CPU selects execution path and graph shape; GPU executes attention, expert arithmetic and collectives |
| Generate draft tokens and confidence | `DSparkWorkerV2._forward_decode`, proposer | GPU tensors, draft graph and confidence head |
| Select speculative verification work | `DSparkVerifyPlanner.resolve_verify_token_budget`, `schedule_layout` | Static/verify-all paths coexist with a CPU confidence-budget planner; the configured path must be recorded before interpreting an intervention |
| Select per-request verification lengths | `schedule_verify_lens_topk_triton` | Existing GPU implementation reads confidence and constructs lengths |
| Accept target tokens and advance device state | `accept_and_finalize`, `make_next_draft_input`, KV/hidden-state commit | GPU accepted lengths, output IDs and sequence lengths; CPU still chooses and submits the next batch |
| Finish requests and publish output | result processor, output streamer, tokenizer and chat endpoint | CPU consumes accepted runs, applies stop/output caps, manages the active set and serializes the stream |

The TP4 deployment uses EP=1. Expert routing and local expert work already run on the GPUs, so this experiment concerns decode-step selection, active-request state and inter-step launch. A replacement of the optional host confidence-budget planner alone would answer a different question when production uses a static or verify-all path.

The overlap scheduler explicitly ingests requests, chooses a batch, invokes `run_batch`, queues the result and processes the preceding result. CUDA graph replay reduces a submitted step's launches. It retains a CPU decision between submitted batches. The optional budget planner resolves confidence to CPU, sorts candidate survival probabilities, selects an integer budget and may construct the verification layout from CPU lengths. The same source also contains GPU top-k scheduling and a device-resident layout path; those are existing controls in a matched comparison.

## Experimental executor

Use a separate image derived from the exact installed serving source and the same mounted production weights. Both comparison paths execute the same attention, expert kernels, precision, TP collectives, speculation policy and output processing. The host-controlled path submits each decode step. The device-controlled path reads accepted token counts, sequence lengths, EOS/output caps and task readiness from device state, selects the next ready decode task, and publishes any required movement through descriptors. Host handling of arrivals and stream delivery remains explicit.

A first implementation can hand a stable admitted cohort to a device executor and return control at cohort membership changes or completed output. The executor must update KV positions and device sampling/verification state for every step and preserve collective order across TP ranks. Capture and upload must use graph node types supported for device launch. Output publication must preserve streaming timing rather than delay all tokens until a whole request finishes. These are implementation correctness requirements, not performance assumptions.

Validate exact token IDs and stop positions against the matched host path, including speculative runs that reach the output cap. Preserve actual backend engagement, graph-launch counters, forwarding CPU and per-request raw streaming records. Run the same clean/shared-core/affinity-excluding matrix using the same client; report the actual feasible placements. Production-affinity union currently covers every CPU on every host, leaving an empty complement for the requested affinity-excluding condition.

The tier-1 campaign measures the production scheduler under CPU interference. It supplies production sensitivity evidence. A serving speedup for the experimental executor requires execution and a matched result; the synthetic EP/pipeline timings have separate provenance.


## Capture integration

The installed graph runner is `srt/model_executor/runner/decode_cuda_graph_runner.py`. `capture_one_shape` builds a forward closure with in-graph attention metadata preparation and capture-tail hooks, then delegates to a graph backend. `execute` calls `load_batch` before backend replay; that host-side input staging must be replaced by device state updates for repeated device-selected steps. Existing DSpark capture-tail epilogues already accept tokens and commit hidden state inside target graphs when their eligibility conditions hold. Those hooks are a concrete integration point, rather than evidence that the outer decode loop is already device-controlled.

CUDA device-launch graphs require explicit device-launch instantiation and upload and permit kernel, memcpy, memset and child-graph nodes on one device. Device graph launch and conditional-loop bodies have different restrictions. In particular, external event nodes in the production shared-read fences require inspection before wrapping captured graphs. Preserve the buffer ownership/fence contract when selecting an execution form. See the [CUDA graph requirements](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html#device-graph-requirements) and the archived graph runner/verification source. The inspected environment explicitly sets NCCL Ring; an unset ragged-mode variable alone does not establish the resolved policy.

## Complete production runtime

The image Git revision is `da64c5cbb8cf6bfd39be19da43573fdfd484c43a`. Its live launcher sources `/opt/dsv41/production.env` before starting Python and sets `DSV41_SOURCE`, which enables the adapter import finder. Those adapters implement the deployed TP4 expert kernels, packed Engram input, fast loading, attention, confidence cutoff, folded-result ownership and synchronization behavior. Image defaults and the visible SGLang argv alone omit these active settings. The read-only runtime archive includes the environment, launcher and adapter source with hashes.

The base planner resolves ragged verification to `static`. The production adapter additionally enables `DSV41_VERIFY_CAP=conf:0.1`, `DSV41_SPEC_SYNC_FREE=all` and `DSV41_FOLDED_FENCE=1`. The cutoff modifies accepted draft counts before the existing finalization kernel. Folded fencing returns fresh accepted-state tensors, including output IDs, committed counts and sequence lengths. These adapters remain enabled in both private comparison arms.

The private run mounts production weights and packed Engram files read-only, copies compilation caches to its output directory, binds HTTP to loopback, and uses the preserved mesh NCCL library. Both arms cap full-token capacity at the production pool's 97,280 tokens. Static allocation fraction is 0.82, after the original 0.78 fraction failed pool admission beside existing CPU work. Loading uses a 2 GB in-flight setting; this bounds temporary loader staging. These settings are shared by the two measured arms and retained with the run scripts.

## Device finish decisions

The private finish-control image adds a Triton epilogue after DSpark acceptance and before result publication. It reads the accepted token IDs, committed counts and next sequence lengths. For an ordinary text request, generated count after the step is next sequence length minus original prompt length plus one: the sampled bonus token is ahead of committed KV state. Per-row immutable request metadata supplies EOS/stop IDs, vocabulary size and output cap.

The epilogue selects continuation, earliest EOS, or length completion. EOS exactly at the cap retains its token finish; EOS beyond the cap becomes a length finish. Invalid vocabulary flags delegate to the original sanitization path. Host aborts and requests using strings, regex, grammar, beams, embeddings, multimodal data or sampling masks retain their original handling. A count or shape mismatch also preserves the original finish path and increments a diagnostic counter.

Each result owns a fresh decision tensor. The existing asynchronous pinned-memory copy and completion event transport it with the accepted output. CPU result processing appends tokens and performs reasoning accounting, then consumes the device decision. Eleven GPU boundary cases match the installed request-finish implementation, including cap overshoot, EOS at and beyond the cap, padded tokens, additional/request stop IDs, ignored EOS and invalid vocabulary. The real-serving check records exact output IDs and finish reasons for matched requests.

This executor moves stop/continuation decisions inside the existing host-scheduled serving loop. The CPU continues batch selection, launches and streaming. Capture inspection found event-record, wait-event and host-function nodes in the actual serving graph; a 16-row capture contains 1,942 kernel nodes, nine memcpy nodes, 253 event-record nodes, two wait-event nodes and 128 host nodes. Device-launch instantiation returns `cudaErrorInvalidValue` for that capture. The finish epilogue executes alongside the existing graph and preserves its ownership and Engram callback contracts.
