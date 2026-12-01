# P0 request 002-p0-globaltimer: inventory failure

Source commit `9e481d6`. The probe compiled natively on both hosts; the run
script then failed its RDMA inventory step because `rdma` (iproute2) was absent
in the container. The probe itself did not execute.

- Hosts: spark-9773, spark-d5fe. Both returned rc=127.
- Recorded status: `inventory_failed`; `gpu_post_tested` false.
- Records: `raw.jsonl`, `analysis.json` (capability report over the two rows),
  per-host runner logs, and per-host container inventory under `spark-9773/`
  and `spark-d5fe/` (`ibv-devinfo.txt`, `rdma-link.txt`, `manifest.json`).
- No `manifest.json` at the directory top level: the run stopped before the
  runner wrote one. The per-host manifests under each host directory record
  commit, image and driver for that host.

The next request, 003, added the inventory step and is recorded in
`p0-20261130T110643Z`.