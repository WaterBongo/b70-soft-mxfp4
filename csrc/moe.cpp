#include "moe.h"
#include "dpas.hpp"

namespace {

// One SIMD16 lane owns one output column. The two DPAS steps consume the
// same activation panel for both projections of the gated MLP.
template<bool BF, int Rows>
inline void accumulate(Vec<float, Rows> &sum, Vec<uint16_t, 2 * Rows> a,
                       Words raw, uint32_t exponent) {
  constexpr int R = Rows > 8 ? 8 : Rows;
  // Leave room for 32 products with maximum magnitude 6 * max_bf16.
  const unsigned shift = BF && exponent <= 246 ? 8 : 0;
  const float scale = e8m0(exponent + shift);
  const uint32_t bias = shift ? 0x3b003b00u : 0x3f003f00u;
  Pairs b[2];
#pragma unroll
  for (int t = 0; t < 2; ++t) {
    unpack<BF>(b[t], 0, raw[t * 2], bias);
    unpack<BF>(b[t], 4, raw[t * 2 + 1], bias);
  }
#pragma unroll
  for (int p = 0; p < Rows / R; ++p) {
    Vec<float, R> dot = {};
#pragma unroll
    for (int t = 0; t < 2; ++t) {
      Vec<uint16_t, R> av;
#pragma unroll
      for (int r = 0; r < R; ++r) av[r] = a[t * Rows + p * R + r];
      dot = dpas<BF, R>(dot, av, b[t]);
    }
    if constexpr (!BF) dot *= 16384.0f;
#pragma unroll
    for (int r = 0; r < R; ++r) sum[p * R + r] += dot[r] * scale;
  }
}

template<bool BF, bool Fused>
inline void store(void *y, int index, float gate, float up) {
  if constexpr (Fused) {
    using T = std::conditional_t<BF, BF16, sycl::half>;
    const float silu = gate / (1.0f + sycl::exp(-gate));
    static_cast<uint16_t *>(y)[index] = sycl::bit_cast<uint16_t>(T(silu * up));
  } else {
    static_cast<float *>(y)[index] = gate;
  }
}

template<bool BF, bool Fused, int Rows>
class DirectKernel;

// Once a projection exposes enough independent work, keep adjacent
// columns of the same expert together to share the activation cache.
// Each subgroup runs all of K and writes directly, without any SLM.
template<bool BF, bool Fused, int Rows>
void direct(sycl::queue &q, const uint16_t *x, const Words *w, const uint8_t *s,
            void *y, const int *meta, int n, int k, int tiles) {
  const int width = Fused ? n / 2 : n;
  const int panels = width / 16;
  const int blocks = k / 32;
  const int peers = panels % 4 == 0 ? 4 : 1;
  q.parallel_for<DirectKernel<BF, Fused, Rows>>(
      sycl::nd_range<1>(size_t(tiles) * width, 16 * peers),
      SmallGRF{[=](sycl::nd_item<1> item) {
        const int lane = item.get_sub_group().get_local_linear_id();
        const int job = item.get_global_linear_id() / 16;
        const int *desc = meta + size_t(job / panels) * 3;
        const int expert = desc[0], first = desc[1], live = desc[2];
        const int col = job % panels * 16 + lane;
        const uint16_t *a = x + size_t(first) * k;
        const size_t base = (size_t(expert) * n + col - lane) * blocks + lane;
        const size_t stride = size_t(width) * blocks;
        Vec<float, Rows> gate = {}, up = {};
        for (int b = 0; b < blocks; ++b) {
          const size_t i = base + size_t(b) * 16;
          const auto av = load_a<Rows>(a, live, k, 0, b, lane);
          accumulate<BF, Rows>(gate, av, w[i], s[i]);
          if constexpr (Fused) accumulate<BF, Rows>(up, av, w[i + stride], s[i + stride]);
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
          if (r < live) store<BF, Fused>(y, (first + r) * width + col, gate[r], up[r]);
        }
      }});
}

template<bool BF, bool Fused, int Rows>
class GroupedKernel;

template<bool BF, bool Fused, int Rows>
void launch(sycl::queue &q, const uint16_t *x, const Words *w, const uint8_t *s,
            void *y, const int *meta, int n, int k, int tiles) {
  const int width = Fused ? n / 2 : n;
  const int panels = width / 16;
  const int blocks = k / 32;
  const int jobs = tiles * panels;
  // A small number of active experts otherwise leaves most Xe2 threads
  // idle. Split K locally only, never replicating weights across stripes.
  // A fused job covers twice the bytes of a linear job. On long K
  // projections amortize a partial final wave across four waves of
  // 2048 resident subgroups, subject to at least eight blocks per stripe.
  const int target = Fused && blocks >= 128 ? 8192 :
                     Fused && blocks >= 64 && jobs >= 512 ? 4096 : 2048;
  const int limit = Fused && blocks >= 128 ? blocks / 8 : blocks;
  int groups = 1;
  while (groups < 16 && 2 * groups <= limit && size_t(jobs) * groups < target)
    groups *= 2;
  if (groups == 1) {
    direct<BF, Fused, Rows>(q, x, w, s, y, meta, n, k, tiles);
    return;
  }
  const int threads = groups * 16;
  constexpr int outputs = Fused ? 2 : 1;
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> sums(outputs * Rows * threads, h);
    h.parallel_for<GroupedKernel<BF, Fused, Rows>>(
        sycl::nd_range<1>(size_t(jobs) * threads, threads),
        SmallGRF{[=](sycl::nd_item<1> item) {
          const auto sg = item.get_sub_group();
          const int lane = sg.get_local_linear_id();
          const int group = sg.get_group_linear_id();
          const int job = item.get_group_linear_id();
          const int *desc = meta + size_t(job / panels) * 3;
          const int expert = desc[0], first = desc[1], live = desc[2];
          const int col = job % panels * 16 + lane;
          // Each live tile has its own 64-byte aligned base and height.
          // Block loads zero-fill edge rows without reading another expert.
          const uint16_t *a = x + size_t(first) * k;
          const size_t base = (size_t(expert) * n + col - lane) * blocks + lane;
          const size_t stride = size_t(width) * blocks;
          Vec<float, Rows> gate = {}, up = {};
          for (int b = group; b < blocks; b += groups) {
            const size_t i = base + size_t(b) * 16;
            const auto av = load_a<Rows>(a, live, k, 0, b, lane);
            accumulate<BF, Rows>(gate, av, w[i], s[i]);
            if constexpr (Fused) accumulate<BF, Rows>(up, av, w[i + stride], s[i + stride]);
          }

          // A single barrier publishes both FP32 projections. Stripe the
          // epilogue across subgroups, leaving no global intermediate.
#pragma unroll
          for (int r = 0; r < Rows; ++r) {
            const int i = r * threads + group * 16 + lane;
            sums[i] = gate[r];
            if constexpr (Fused) sums[i + Rows * threads] = up[r];
          }
          sycl::group_barrier(item.get_group());
          for (int r = group; r < live; r += groups) {
            float g = 0, u = 0;
            for (int j = 0; j < groups; ++j) {
              const int i = r * threads + j * 16 + lane;
              g += sums[i];
              if constexpr (Fused) u += sums[i + Rows * threads];
            }
            store<BF, Fused>(y, (first + r) * width + col, g, u);
          }
        }});
  });
}

template<bool BF, bool Fused>
void dispatch(sycl::queue &q, const uint16_t *x, const Words *w, const uint8_t *s,
              void *y, int *meta, int n, int k, int tiles, int mode) {
  if (mode == 1) launch<BF, Fused, 1>(q, x, w, s, y, meta, n, k, tiles);
  else if (mode == 4) launch<BF, Fused, 4>(q, x, w, s, y, meta, n, k, tiles);
  else if (mode == 8) launch<BF, Fused, 8>(q, x, w, s, y, meta, n, k, tiles);
  else launch<BF, Fused, 16>(q, x, w, s, y, meta, n, k, tiles);
}

}  // namespace

void grouped(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *s,
             void *y, int *meta, int *, int, int n, int k, int tiles,
             int mode, bool bf, bool fused) {
  const auto *packed = reinterpret_cast<const Words *>(w);
  if (fused) {
    if (bf) dispatch<true, true>(q, x, packed, s, y, meta, n, k, tiles, mode);
    else dispatch<false, true>(q, x, packed, s, y, meta, n, k, tiles, mode);
  } else {
    if (bf) dispatch<true, false>(q, x, packed, s, y, meta, n, k, tiles, mode);
    else dispatch<false, false>(q, x, packed, s, y, meta, n, k, tiles, mode);
  }
}
