# arVM JIT Schedule

- Baseline modeled cost: 29.8 us
- arVM modeled cost: 14.354 us
- Modeled speedup: 2.076x
- Actions: pack_context_before_decode, prefetch_passages_to_cxl, solidify_repeated_tool_templates, route_decode_to_concordia_row_dataflow

| Edge | Stage | Transform | Bytes | Baseline us | arVM us | Resource |
| --- | --- | --- | ---: | ---: | ---: | --- |
| e0 | query_embedding | Move | 64 | 1.63 | 0.65 | cxl_memory |
| e1 | retrieval_index_probe | Move | 256 | 1.87 | 0.89 | cxl_memory |
| e2 | document_fetch | Move | 384 | 2.03 | 0.906 | cxl_memory |
| e3 | rerank | Move | 64 | 1.63 | 0.65 | cxl_memory |
| e4 | context_pack | Persist | 128 | 1.81 | 0.704 | cxl_memory |
| e5 | planner_decode | Move | 64 | 2.43 | 1.062 | row_dataflow |
| e6 | planner_decode | Persist | 64 | 2.53 | 1.162 | row_dataflow |
| e7 | tool_dispatch | Call | 64 | 7.55 | 4.933 | tool_gateway |
| e8 | tool_result_ingest | Move | 64 | 1.63 | 0.65 | cxl_memory |
| e9 | tool_result_ingest | Persist | 64 | 1.73 | 0.75 | cxl_memory |
| e10 | answer_synthesis | Move | 64 | 2.43 | 1.062 | row_dataflow |
| e11 | answer_synthesis | Persist | 64 | 2.53 | 1.162 | row_dataflow |

Modeled scheduler cost only; not FPGA routed timing or end-to-end answer latency.