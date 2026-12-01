#include "damer/bpftime_frontend.h"

SEC("damer/switchlet/qwen27b_kv_pack")
int qwen27b_kv_pack(struct damer_bpf_ctx *ctx) {
  struct damer_edge_event edge = {
      .source_node = DAMER_NODE_GPU_MEMORY,
      .destination_node = DAMER_NODE_CXL_MEMORY_DEVICE,
      .transformations = DAMER_TRANSFORM_QUANTIZE,
      .ordering = DAMER_ORDER_PROGRAM,
      .ownership = DAMER_OWNERSHIP_DESTINATION,
      .alias_set = 96294923u,
      .bytes = 1048576ull,
      .stride = 1ull,
      .reuse_distance = 1ull,
      .read_ratio = 1u,
      .write_ratio = 1u,
      .source_addr = 0,
      .destination_addr = 0,
  };

  long ret = damer_emit_edge(ctx, &edge);
  if (ret < 0)
    return ret;

  struct damer_decision decision = {
      .placement_node = DAMER_NODE_SWITCH_COMPUTE_ENGINE,
      .action_mask = DAMER_TRANSFORM_QUANTIZE,
      .priority = 9u,
      .ttl = 4u,
  };
  return damer_submit_decision(ctx, &decision);
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
