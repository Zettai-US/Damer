#include "damer/bpftime_frontend.h"

SEC("damer/switchlet/qwen27b_prefill_activation_spill")
int qwen27b_prefill_activation_spill(struct damer_bpf_ctx *ctx) {
  struct damer_edge_event edge = {
      .source_node = DAMER_NODE_GPU_MEMORY,
      .destination_node = DAMER_NODE_CXL_MEMORY_DEVICE,
      .transformations = DAMER_TRANSFORM_COMPRESS,
      .ordering = DAMER_ORDER_PROGRAM,
      .ownership = DAMER_OWNERSHIP_DESTINATION,
      .alias_set = 2037595686u,
      .bytes = 33554432ull,
      .stride = 1ull,
      .reuse_distance = 128ull,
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
      .action_mask = DAMER_TRANSFORM_COMPRESS,
      .priority = 4u,
      .ttl = 6u,
  };
  return damer_submit_decision(ctx, &decision);
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
