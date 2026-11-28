# Agentic RAG Experiment Sweep

This sweep varies the agent retrieval fanout, arVM tool calls, and decode loop length.
Each scenario is generated as software MLIR plus CIRCT HW trace and verified with Damer's CXL data movement passes.

## Summary

| Metric | Value |
| --- | ---: |
| Scenarios | 36 |
| Passed | 36 |
| Failed | 0 |
| Hardware boundaries min/median/max | 34 / 69.0 / 136 |
| Software bytes min/median/max | 1600 / 2752.0 / 5312 |
| Modeled JIT speedup min/median/max | 1.945x / 2.4085x / 3.16x |

## Lowest Boundary Cases

| Scenario | top-k | tool calls | decode rounds | software bytes | boundaries | JIT speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| k2_tools0_decode1 | 2 | 0 | 1 | 1600 | 34 | 2.326x |
| k2_tools1_decode1 | 2 | 1 | 1 | 1600 | 36 | 2.052x |
| k2_tools0_decode2 | 2 | 0 | 2 | 1856 | 42 | 2.53x |
| k2_tools2_decode1 | 2 | 2 | 1 | 1856 | 42 | 2.952x |
| k2_tools1_decode2 | 2 | 1 | 2 | 1856 | 44 | 2.17x |
| k4_tools0_decode1 | 4 | 0 | 1 | 1984 | 44 | 2.362x |

## Highest Boundary Cases

| Scenario | top-k | tool calls | decode rounds | software bytes | boundaries | JIT speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| k16_tools2_decode4 | 16 | 2 | 4 | 5312 | 136 | 2.806x |
| k16_tools1_decode4 | 16 | 1 | 4 | 5056 | 130 | 2.034x |
| k16_tools0_decode4 | 16 | 0 | 4 | 5056 | 128 | 2.252x |
| k16_tools2_decode2 | 16 | 2 | 2 | 4800 | 120 | 2.834x |
| k16_tools1_decode2 | 16 | 1 | 2 | 4544 | 114 | 2.041x |
| k16_tools0_decode2 | 16 | 0 | 2 | 4544 | 112 | 2.269x |

## Interpretation

- Retrieval fanout drives document-cache CXL reads and context-pack writes.
- arVM tool calls add explicit host/CXL/device call-response boundaries.
- Longer planner and answer decode loops stress the Concordia row-dataflow backend through repeated read/write stages.
- JIT schedule speedups are model estimates from semantic movement graph costs, not board or end-to-end latency measurements.
- These are compiler/pass-level traffic experiments; routed FPGA timing and board-rate qualification remain separate.
