#include "damer/bpftime_frontend.h"

SEC("damer/switchlet/qwen27b_tp_logits_reduce")
int qwen27b_tp_logits_reduce(struct damer_bpf_ctx *ctx) {
  struct damer_edge_event edge = {
      .source_node = DAMER_NODE_GPU_MEMORY,
      .destination_node = DAMER_NODE_GPU_MEMORY,
      .transformations = DAMER_TRANSFORM_REDUCE,
      .ordering = DAMER_ORDER_TOTAL,
      .ownership = DAMER_OWNERSHIP_SHARED,
      .alias_set = 2865823032u,
      .bytes = 16777216ull,
      .stride = 1ull,
      .reuse_distance = 4ull,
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
      .action_mask = DAMER_TRANSFORM_REDUCE,
      .priority = 7u,
      .ttl = 4u,
  };
  return damer_submit_decision(ctx, &decision);
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
