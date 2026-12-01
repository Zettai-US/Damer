#include "damer/bpftime_frontend.h"

SEC("damer/switchlet/qwen27b_tensor_shard_exchange")
int qwen27b_tensor_shard_exchange(struct damer_bpf_ctx *ctx) {
  struct damer_edge_event edge = {
      .source_node = DAMER_NODE_GPU_MEMORY,
      .destination_node = DAMER_NODE_GPU_MEMORY,
      .transformations = DAMER_TRANSFORM_SCATTER_GATHER,
      .ordering = DAMER_ORDER_ACQUIRE_RELEASE,
      .ownership = DAMER_OWNERSHIP_SHARED,
      .alias_set = 992644918u,
      .bytes = 67108864ull,
      .stride = 1ull,
      .reuse_distance = 16ull,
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
      .action_mask = DAMER_TRANSFORM_SCATTER_GATHER,
      .priority = 6u,
      .ttl = 4u,
  };
  return damer_submit_decision(ctx, &decision);
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
