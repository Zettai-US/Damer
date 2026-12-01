#include "damer/bpftime_frontend.h"

SEC("damer/switchlet/qwen27b_decode_kv_fetch")
int qwen27b_decode_kv_fetch(struct damer_bpf_ctx *ctx) {
  struct damer_edge_event edge = {
      .source_node = DAMER_NODE_CXL_MEMORY_DEVICE,
      .destination_node = DAMER_NODE_GPU_MEMORY,
      .transformations = DAMER_TRANSFORM_CHECKSUM,
      .ordering = DAMER_ORDER_ACQUIRE_RELEASE,
      .ownership = DAMER_OWNERSHIP_BORROWED,
      .alias_set = 96294923u,
      .bytes = 524288ull,
      .stride = 1ull,
      .reuse_distance = 1ull,
      .read_ratio = 4u,
      .write_ratio = 1u,
      .source_addr = 0,
      .destination_addr = 0,
  };

  long ret = damer_emit_edge(ctx, &edge);
  if (ret < 0)
    return ret;

  struct damer_decision decision = {
      .placement_node = DAMER_NODE_SWITCH_COMPUTE_ENGINE,
      .action_mask = DAMER_TRANSFORM_CHECKSUM,
      .priority = 10u,
      .ttl = 3u,
  };
  return damer_submit_decision(ctx, &decision);
}

char LICENSE[] SEC("license") = "Dual BSD/GPL";
