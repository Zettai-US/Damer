# E0 request 005-e0-launch-paths: compile failure before contracts

The E0 launch-path harness did not compile under CUDA 13, so this request
produced no contracts and no timings.

- Host: spark-9773 only (the request ran on one host). rc=1.
- Cause: `cudaGraphAddNode` in CUDA 13 takes an additional edge-data
  argument. `workloads/gpu_runtime/launch_paths.cu` called the older
  signature; five compile errors, first at line 86.
- Records: `raw.jsonl` (status `build_failed`, `valid` false),
  `run-spark-9773.log` with the full compiler output, `spark-9773/manifest.json`
  (host, commit, image), and `compile-preflight/` with the configure, build,
  rebuild logs and manifest used to confirm the failure locally before the
  request.

The corrected calls are in the source that E0 then ran; those results are in
`e0-20261130T111451Z`.