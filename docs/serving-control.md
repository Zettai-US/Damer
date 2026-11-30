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
