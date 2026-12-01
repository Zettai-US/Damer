# P0 request 003-p0-inventory: connection reset

Source commit `d4a0a0e`. Both hosts lost their execution connection while
`p0_probe` ran; the probe had compiled and the runner had begun executing it.

- Hosts: spark-9773, spark-d5fe. Both returned rc=255
  (`client_loop: send disconnect: Connection reset`).
- No run result was recovered: remote result directories were unreachable
  after the reset, so the outcome for this request is "connection lost", not a
  pass or a fail.
- Records: `raw.jsonl` (status `connection_lost`), `manifest.json` with
  `missing_provenance_reason`, and the two runner logs.

The coordinator's observation of the same event is in
`p0-20261130T110938Z/coordinator-observation.md`: both hosts were observed
with zero uptime at 11:06 UTC.