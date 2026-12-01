#include "damer/bpftime_frontend.h"

SEC("damer/switchlet/qwen27b_checkpoint_persist")
int qwen27b_checkpoint_persist(struct damer_bpf_ctx *ctx) {
  struct damer_edge_event edge = {
      .source_node = DAMER_NODE_GPU_MEMORY,
      .destination_node = DAMER_NODE_CXL_MEMORY_DEVICE,
      .transformations = DAMER_TRANSFORM_PERSIST,
      .ordering = DAMER_ORDER_PROGRAM,
      .ownership = DAMER_OWNERSHIP_DESTINATION,
      .alias_set = 440761608u,
      .bytes = 268435456ull,
      .stride = 1ull,
      .reuse_distance = 4096ull,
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
      .action_mask = DAMER_TRANSFORM_PERSIST,
      .priority = 1u,
      .ttl = 8u,
  };
  return damer_submit_decision(ctx, &decision);
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
