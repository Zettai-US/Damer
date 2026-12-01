# P0 request 003-p0-inventory: coordinator observation, and rejected 004

This directory holds no probe output. It records what closed P0 and why the
recovery request was refused.

- `coordinator-observation.md`: the coordinator's note of 2026-11-30 11:07 UTC.
  Both spark-9773 and spark-d5fe were observed with uptime zero at 11:06 UTC,
  the SSH connections having reset around 11:04 while `p0_probe` ran. P0 is
  closed with the answer "no, host reset" for the tested path; any further
  probe mapping the NIC doorbell/UAR or device MMIO into GPU-visible memory was
  rejected, and the descriptor proxy thread serves the D path in E1 and E2.
- `004-rejected.txt`: the rejection text for request 004.
- `raw.jsonl`: one row per host with status `host_reset` and the observation
  that produced it.
- `manifest.json`: commit `d4a0a0e`, hosts, status, and the reason the image
  digest and driver are absent from this directory.

Execution logs for the same request are in `p0-20261130T110643Z`. The
directory has no `done` file because no request script ran from it.