#pragma once
#include "dsv41_common.hpp"
#include <memory>
#include <vector>

namespace dsv {

struct AttentionConfig {
  int hidden, heads, dim, rope, q_rank, groups, o_rank;
  int index_heads, index_dim, topk, window;
  int capacity, max_prefill;
  int candidate_source = -1, candidate_block_size = 8, candidate_topk_blocks = 2048;
  float eps = 1e-20f, theta = 10000.f, compress_theta = 160000.f;
  float factor = 16.f, beta_fast = 32.f, beta_slow = 1.f;
  int original_ctx = 65536;
};

struct AttentionWeights {
  // Projection scales are non-null for FP8, null for BF16.
  Weight wq_a{}, wq_b{}, wkv{}, wo_a{}, wo_b{};
  const uint16_t *q_norm = nullptr, *kv_norm = nullptr;
  const float *sink = nullptr;
  // Only on a KV source. wgate is absent when the compression ratio is 1.
  Weight comp_wkv{}, comp_wgate{}, index_wk{};
  const uint16_t *comp_norm = nullptr, *index_k_norm = nullptr;
  // Only on an index source.
  Weight index_wq_b{}, index_weights_proj{};
};

// One in-order queue, one sequence. Call in layer order for each chunk;
// a new sequence starts at position zero and can reuse the same buffers.
class AttentionState {
  struct Impl;
  std::unique_ptr<Impl> impl_;

public:
  AttentionState(sycl::queue &, AttentionConfig, const std::vector<int> &ratios,
                 const std::vector<int> &kv_sources, const std::vector<int> &index_sources);
  ~AttentionState();
  size_t bytes() const;
  // BF16 row-major activations [rows,hidden]. out may alias x.
  void run(int layer, int start, int rows, const AttentionWeights &weights, const uint16_t *x,
           uint16_t *out);
};

} // namespace dsv
