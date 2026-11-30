# Installed serving source and interrupted build snapshot, request 025

All four read-only request processes exited zero. No production serving
container was live, so the request inspected installed images in temporary
CPU-only, read-only containers. These are not observations of a running
production server. Image names and content identities are retained per host;
selection differed across hosts and does not identify the restored engine.

9773 selected the named DeepSeek overlay image; d5fe, d1d8 and 44d7 selected
the older `vllm/vllm-openai:deepseekv41-flash-0909-arm64`. All report no
installed SGLang distribution or importable source. No SGLang scheduler
excerpt was produced. Requests to the candidate local server ports failed.
This evidence does not establish which engine production will restore.
Request 026 was prepared to inspect the common current overlay or live
deployment and both engine identities, but was not run after execution
transferred to the local environment. Its script and rejection are retained.
A design note must cite
that actual source rather than attribute unavailable code to SGLang.

The snapshot also returns interrupted request-023 logs on 9773/d5fe.
NCCL source identity is pinned to `6da422082f910a8dd230f7e42e26ece4dc37bccc`;
compilation used CUDA `compute_121/sm_121`. The first native build start is
`2026-11-30T20:01:23Z` on 9773. Logs end during device collective compilation.
There is no worker completion status, NCCL EP build log, EP test result or
artifact hash file. The coordinator stopped the workers before production
restoration; this is an interrupted build, not a compiler failure or a
successful library build. Further bounded effort belongs in a freed window.
No GIN backend, dispatch/combine latency or serving performance was measured.

Raw package/source responses, selected image identities, logs, memory
snapshots, source pin, request and completion statuses remain unchanged.
`python3 analyze.py` regenerates the availability report and hashes each
native evidence file. No figure is produced because this request supplies
no performance observations.
