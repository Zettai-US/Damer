# P0 request 001-p0: native build failure

Source commit `ffb064b`. The probe did not compile on either host, so no GPU
code ran and this directory carries no doorbell-mapping evidence.

- Hosts: spark-9773, spark-d5fe. Both returned rc=1 from the request script.
- Cause: the source used `cudaDeviceProp::clockRate`, removed in CUDA 13.
- Records: `raw.jsonl` (one row per host, status `build_failed`),
  `manifest.json` (commit, request, hosts, status, and the reason the image
  digest and driver are absent), per-host runner logs, and the per-host
  container build directories under `spark-9773/` and `spark-d5fe/`.
- `analysis.json`: `analyze.py` capability report over `raw.jsonl`.

The retry with `%globaltimer` is request 002 in `p0-20261130T110200Z`.