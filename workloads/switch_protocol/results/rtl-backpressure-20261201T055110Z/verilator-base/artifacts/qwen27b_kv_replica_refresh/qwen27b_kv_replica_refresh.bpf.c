#include "damer/bpftime_frontend.h"

SEC("damer/switchlet/qwen27b_kv_replica_refresh")
int qwen27b_kv_replica_refresh(struct damer_bpf_ctx *ctx) {
  struct damer_edge_event edge = {
      .source_node = DAMER_NODE_CXL_MEMORY_DEVICE,
      .destination_node = DAMER_NODE_GPU_MEMORY,
      .transformations = DAMER_TRANSFORM_REPLICATE,
      .ordering = DAMER_ORDER_ACQUIRE_RELEASE,
      .ownership = DAMER_OWNERSHIP_SHARED,
      .alias_set = 1224222952u,
      .bytes = 2097152ull,
      .stride = 1ull,
      .reuse_distance = 8ull,
      .read_ratio = 1u,
      .write_ratio = 2u,
      .source_addr = 0,
      .destination_addr = 0,
  };

  long ret = damer_emit_edge(ctx, &edge);
  if (ret < 0)
    return ret;

  struct damer_decision decision = {
      .placement_node = DAMER_NODE_SWITCH_COMPUTE_ENGINE,
      .action_mask = DAMER_TRANSFORM_REPLICATE,
      .priority = 7u,
      .ttl = 4u,
  };
  return damer_submit_decision(ctx, &decision);
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
