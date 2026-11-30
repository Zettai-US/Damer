# Serving asset preparation, request 018

All four bounded request processes exited successfully and started detached CPU-only download containers against code 523e53f. Both repository revisions were public and ungated when checked. The first 397B shard started on every host; these launch-time logs do not establish completion. The two adjacent hosts will fetch 35B after 397B. No GPU window or inference execution was used.

The manifests retain pinned revision, remote file metadata, byte sizes and available LFS hashes. download.jsonl retains completed hashes and progress at collection time; it is a launch-time snapshot, not a continuing stream. Inventory records Docker image identities, running containers, free memory and disk. Download worker status and later progress must be collected by subsequent requests. No TTFT, TPOT, router trace or application accuracy is measured.

`python3 analyze.py` summarizes the retained launch snapshot only. `evidence-manifest.json` records source commit, request id and SHA256 hashes of every archived file. This directory records preparation, with no inferred download throughput or serving performance.
