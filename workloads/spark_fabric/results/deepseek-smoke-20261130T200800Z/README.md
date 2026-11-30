# Production gateway smoke attempt

One short clean request to `damer-deepseek`, concurrency 1, output limit
16, no warmup. The client used the Workspace gateway environment credential
without recording it, a fresh HTTP connection, and a unique prompt prefix.

HTTP status was 200, followed by a stream error with code `500` and message
`Error processing stream start`, then `[DONE]`. There was no content or
reasoning delta, finish reason or usage. The request failed; TTFT, TPOT and
output throughput are unavailable. Its end-to-end wait is failure evidence,
not a serving performance observation. Production restoration and alias
setup were in progress according to the coordinator. The exact server-side
cause is not established by this response.

`raw.jsonl` retains the full request, error event and client timestamps;
`bench-manifest.json` retains parameters and metric definitions;
`summary.json` contains zero successful observations. No server affinity,
router trace, interference condition or successful inference was measured.
`analyze.py` verifies the retained outcome and reproduces the evidence hash
manifest. The producing client changes are committed with this result.
