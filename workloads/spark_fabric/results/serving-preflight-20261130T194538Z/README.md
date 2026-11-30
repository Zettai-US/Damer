# Serving preflight, request 020

All four CPU-only inventory requests completed. The existing aarch64 serving image reports vLLM `0.1.dev20904+g179dd0fa9`, PyTorch `2.13.0+cu130`, Transformers `5.17.0`, FlashInfer `0.7.0rc1` and Triton `3.7.1`; Ray is absent. All four retain identical inspected Qwen3.5 and ModelOpt source hashes. The image identities are host-local and retained separately.

The image contains Qwen3.5 MoE architecture classes and ModelOpt NVFP4 classes. Source names and textual matches do not establish that the kernels run on sm_121, that these weights load, or that distributed serving works. No GPU was exposed to these containers and no generation was attempted.

The 397B download has started its second shard on all hosts. The snapshot contains partial file sizes as well as verified file hashes; no repository-complete record exists. The 35B download is queued behind 397B on the adjacent pair. There are no TTFT, TPOT, router-trace or application-quality measurements.

`python3 analyze.py` summarizes this retained snapshot. Native request logs, exact package/source inventory, download JSONL and manifests remain unchanged. `evidence-manifest.json` hashes those files. No throughput or completion time is extrapolated from partial downloads.
