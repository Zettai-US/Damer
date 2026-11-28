module attributes {
  agentic.schema = "damer-agentic-rag-backend-v1",
  agentic.backend = "agentic_rag_arvm",
  agentic.backend_kind = "arVM-dataflow-backend",
  agentic.stages = 9 : i64,
  agentic.request_flits = 11 : i64,
  agentic.response_flits = 20 : i64,
  agentic.expected_static_bytes = 1984 : i64
} {
  func.func @agentic_rag_arvm_software(
      %cmd: memref<11xvector<8xi64>, "cxl">,
      %rsp: memref<20xvector<8xi64>, "cxl">,
      %host_shadow: memref<20xvector<8xi64>>) {
    %zero = arith.constant dense<0> : vector<8xi64>
    %req0 = arith.constant 0 : index
    memref.store %zero, %cmd[%req0] {agentic.stage = "query_embedding", agentic.op = "embed_query", agentic.backend = "arvm.embedding", agentic.direction = "request"} : memref<11xvector<8xi64>, "cxl">
    %rsp0 = arith.constant 0 : index
    %r0 = memref.load %rsp[%rsp0] {agentic.stage = "query_embedding", agentic.op = "embed_query", agentic.backend = "arvm.embedding", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r0, %host_shadow[%rsp0] : memref<20xvector<8xi64>>
    %req1 = arith.constant 1 : index
    memref.store %zero, %cmd[%req1] {agentic.stage = "retrieval_index_probe", agentic.op = "vector_search", agentic.backend = "arvm.vector_index", agentic.direction = "request"} : memref<11xvector<8xi64>, "cxl">
    %req2 = arith.constant 2 : index
    memref.store %zero, %cmd[%req2] {agentic.stage = "retrieval_index_probe", agentic.op = "vector_search", agentic.backend = "arvm.vector_index", agentic.direction = "request"} : memref<11xvector<8xi64>, "cxl">
    %rsp1 = arith.constant 1 : index
    %r1 = memref.load %rsp[%rsp1] {agentic.stage = "retrieval_index_probe", agentic.op = "vector_search", agentic.backend = "arvm.vector_index", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r1, %host_shadow[%rsp1] : memref<20xvector<8xi64>>
    %rsp2 = arith.constant 2 : index
    %r2 = memref.load %rsp[%rsp2] {agentic.stage = "retrieval_index_probe", agentic.op = "vector_search", agentic.backend = "arvm.vector_index", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r2, %host_shadow[%rsp2] : memref<20xvector<8xi64>>
    %rsp3 = arith.constant 3 : index
    %r3 = memref.load %rsp[%rsp3] {agentic.stage = "retrieval_index_probe", agentic.op = "vector_search", agentic.backend = "arvm.vector_index", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r3, %host_shadow[%rsp3] : memref<20xvector<8xi64>>
    %rsp4 = arith.constant 4 : index
    %r4 = memref.load %rsp[%rsp4] {agentic.stage = "retrieval_index_probe", agentic.op = "vector_search", agentic.backend = "arvm.vector_index", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r4, %host_shadow[%rsp4] : memref<20xvector<8xi64>>
    %req3 = arith.constant 3 : index
    memref.store %zero, %cmd[%req3] {agentic.stage = "document_fetch", agentic.op = "fetch_passages", agentic.backend = "arvm.document_cache", agentic.direction = "request"} : memref<11xvector<8xi64>, "cxl">
    %rsp5 = arith.constant 5 : index
    %r5 = memref.load %rsp[%rsp5] {agentic.stage = "document_fetch", agentic.op = "fetch_passages", agentic.backend = "arvm.document_cache", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r5, %host_shadow[%rsp5] : memref<20xvector<8xi64>>
    %rsp6 = arith.constant 6 : index
    %r6 = memref.load %rsp[%rsp6] {agentic.stage = "document_fetch", agentic.op = "fetch_passages", agentic.backend = "arvm.document_cache", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r6, %host_shadow[%rsp6] : memref<20xvector<8xi64>>
    %rsp7 = arith.constant 7 : index
    %r7 = memref.load %rsp[%rsp7] {agentic.stage = "document_fetch", agentic.op = "fetch_passages", agentic.backend = "arvm.document_cache", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r7, %host_shadow[%rsp7] : memref<20xvector<8xi64>>
    %rsp8 = arith.constant 8 : index
    %r8 = memref.load %rsp[%rsp8] {agentic.stage = "document_fetch", agentic.op = "fetch_passages", agentic.backend = "arvm.document_cache", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r8, %host_shadow[%rsp8] : memref<20xvector<8xi64>>
    %rsp9 = arith.constant 9 : index
    %r9 = memref.load %rsp[%rsp9] {agentic.stage = "document_fetch", agentic.op = "fetch_passages", agentic.backend = "arvm.document_cache", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r9, %host_shadow[%rsp9] : memref<20xvector<8xi64>>
    %rsp10 = arith.constant 10 : index
    %r10 = memref.load %rsp[%rsp10] {agentic.stage = "document_fetch", agentic.op = "fetch_passages", agentic.backend = "arvm.document_cache", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r10, %host_shadow[%rsp10] : memref<20xvector<8xi64>>
    %req4 = arith.constant 4 : index
    memref.store %zero, %cmd[%req4] {agentic.stage = "rerank", agentic.op = "cross_encoder_rerank", agentic.backend = "systolic_array_16x16", agentic.direction = "request"} : memref<11xvector<8xi64>, "cxl">
    %rsp11 = arith.constant 11 : index
    %r11 = memref.load %rsp[%rsp11] {agentic.stage = "rerank", agentic.op = "cross_encoder_rerank", agentic.backend = "systolic_array_16x16", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r11, %host_shadow[%rsp11] : memref<20xvector<8xi64>>
    %req5 = arith.constant 5 : index
    memref.store %zero, %cmd[%req5] {agentic.stage = "context_pack", agentic.op = "pack_context_window", agentic.backend = "arvm.context_packer", agentic.direction = "request"} : memref<11xvector<8xi64>, "cxl">
    %req6 = arith.constant 6 : index
    memref.store %zero, %cmd[%req6] {agentic.stage = "context_pack", agentic.op = "pack_context_window", agentic.backend = "arvm.context_packer", agentic.direction = "request"} : memref<11xvector<8xi64>, "cxl">
    %rsp12 = arith.constant 12 : index
    %r12 = memref.load %rsp[%rsp12] {agentic.stage = "context_pack", agentic.op = "pack_context_window", agentic.backend = "arvm.context_packer", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r12, %host_shadow[%rsp12] : memref<20xvector<8xi64>>
    %req7 = arith.constant 7 : index
    memref.store %zero, %cmd[%req7] {agentic.stage = "planner_decode", agentic.op = "plan_next_action", agentic.backend = "concordia_row_dataflow_qwen35", agentic.direction = "request"} : memref<11xvector<8xi64>, "cxl">
    %rsp13 = arith.constant 13 : index
    %r13 = memref.load %rsp[%rsp13] {agentic.stage = "planner_decode", agentic.op = "plan_next_action", agentic.backend = "concordia_row_dataflow_qwen35", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r13, %host_shadow[%rsp13] : memref<20xvector<8xi64>>
    %rsp14 = arith.constant 14 : index
    %r14 = memref.load %rsp[%rsp14] {agentic.stage = "planner_decode", agentic.op = "plan_next_action", agentic.backend = "concordia_row_dataflow_qwen35", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r14, %host_shadow[%rsp14] : memref<20xvector<8xi64>>
    %req8 = arith.constant 8 : index
    memref.store %zero, %cmd[%req8] {agentic.stage = "tool_dispatch", agentic.op = "invoke_tool", agentic.backend = "arvm.dispatch", agentic.direction = "request"} : memref<11xvector<8xi64>, "cxl">
    %rsp15 = arith.constant 15 : index
    %r15 = memref.load %rsp[%rsp15] {agentic.stage = "tool_dispatch", agentic.op = "invoke_tool", agentic.backend = "arvm.dispatch", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r15, %host_shadow[%rsp15] : memref<20xvector<8xi64>>
    %req9 = arith.constant 9 : index
    memref.store %zero, %cmd[%req9] {agentic.stage = "tool_result_ingest", agentic.op = "ingest_tool_result", agentic.backend = "arvm.result_adapter", agentic.direction = "request"} : memref<11xvector<8xi64>, "cxl">
    %rsp16 = arith.constant 16 : index
    %r16 = memref.load %rsp[%rsp16] {agentic.stage = "tool_result_ingest", agentic.op = "ingest_tool_result", agentic.backend = "arvm.result_adapter", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r16, %host_shadow[%rsp16] : memref<20xvector<8xi64>>
    %rsp17 = arith.constant 17 : index
    %r17 = memref.load %rsp[%rsp17] {agentic.stage = "tool_result_ingest", agentic.op = "ingest_tool_result", agentic.backend = "arvm.result_adapter", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r17, %host_shadow[%rsp17] : memref<20xvector<8xi64>>
    %req10 = arith.constant 10 : index
    memref.store %zero, %cmd[%req10] {agentic.stage = "answer_synthesis", agentic.op = "synthesize_answer", agentic.backend = "concordia_row_dataflow_qwen35", agentic.direction = "request"} : memref<11xvector<8xi64>, "cxl">
    %rsp18 = arith.constant 18 : index
    %r18 = memref.load %rsp[%rsp18] {agentic.stage = "answer_synthesis", agentic.op = "synthesize_answer", agentic.backend = "concordia_row_dataflow_qwen35", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r18, %host_shadow[%rsp18] : memref<20xvector<8xi64>>
    %rsp19 = arith.constant 19 : index
    %r19 = memref.load %rsp[%rsp19] {agentic.stage = "answer_synthesis", agentic.op = "synthesize_answer", agentic.backend = "concordia_row_dataflow_qwen35", agentic.direction = "response"} : memref<20xvector<8xi64>, "cxl">
    memref.store %r19, %host_shadow[%rsp19] : memref<20xvector<8xi64>>
    return
  }
}
