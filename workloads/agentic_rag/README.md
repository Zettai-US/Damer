# Agentic RAG Dataflow Backend

This workload models an Agentic RAG pipeline as an arVM backend contract and
verifies its CXL data movement with Damer's software and hardware passes.

The generated backend has nine stages:

- query embedding
- retrieval index probe
- document fetch
- rerank
- context pack
- planner decode
- arVM tool dispatch
- tool result ingest
- answer synthesis

Run the verifier:

```bash
tools/verify_agentic_rag_dataflow.py
```

It emits:

- `generated/agentic_rag_arvm_backend.json`: backend ABI, semantic movement
  graph, JIT schedule policy, stage inventory, and Concordia row-dataflow
  compiler hook.
- `generated/agentic_rag_arvm_software.mlir`: software-visible CXL command
  and response FLIT traffic.
- `generated/agentic_rag_arvm.circt-trace.mlir`: CIRCT HW trace with
  host/CXL/device role boundaries for retrieval, arVM dispatch, and Qwen
  row-dataflow stages.
- `generated/agentic_rag_dataflow_verify.json`: verifier output from
  `cxl-data-movement-opt`.

Current expected pass result:

- Software: 11 request FLIT stores, 20 response FLIT loads, 1984 static bytes.
- Hardware: 21 CXL/arVM transactions and 46 host/CXL/device boundaries.

The backend spec follows the semantic-movement-graph base used by fabric-style
GPU-CXL policy systems: edges carry bytes, stride, reuse distance,
read/write ratio, source/destination, ordering, alias set, ownership, and a
movement transform. arVM uses that graph for JIT scheduling over retrieval
fanout, tool calls, CXL queue pressure, and decode loop length.

Run the experiment sweep:

```bash
tools/run_agentic_rag_experiments.py
```

It writes `experiments/results.{json,csv}` and `experiments/EXPERIMENTS.md`.

Run the arVM JIT scheduler over the generated semantic movement graph:

```bash
tools/arvm_jit_schedule.py --markdown workloads/agentic_rag/schedules/baseline_schedule.md
```

It writes `schedules/baseline_schedule.json` and, with `--markdown`, a
reader-facing schedule report. The report compares host-mediated movement with
arVM's graph-aware placement, context packing, passage prefetch, tool-call
batching, and Concordia row-dataflow routing.

The backend records Concordia's row-dataflow compiler entry point:

```bash
/root/Concordia/fpga/qwen35_iq1s_fused_batch/build_row_dataflow.sh
```

The default verifier does not launch the Xilinx/Vitis build. To run the
compile-only row-dataflow flow as part of verification, use a fresh snapshot
directory:

```bash
tools/verify_agentic_rag_dataflow.py \
  --run-dataflow-compiler \
  --dataflow-build-dir /tmp/damer-agentic-rag-row-dataflow-build
```

That path sets `QWEN35_IQ1S_COMPILE_ONLY=1` and delegates to Concordia's
`build_row_dataflow.sh`. Routed image qualification and board-rate validation
remain separate from this MLIR/CIRCT traffic verification.
