#include "moe.h"
#include "dpas.hpp"
#include <stdexcept>

namespace {
using Panel = Vec<int, 4>;
using Local = sycl::local_accessor<float, 1>;

// All offsets passed here are relative to one row panel of one expert.
// In particular load_a<1> reads row zero of this panel, not row zero of X.
template<bool BF, int Rows, int Stripes>
inline void project(sycl::nd_item<1> it, const uint16_t *x, const Words *w,
                    const uint8_t *s, float *out, int valid, int n, int k,
                    int col, const Local &partial) {
  constexpr int R = Rows > 8 ? 8 : Rows;
  constexpr int Height = Rows > 16 ? 16 : Rows;
  constexpr int Fragments = Rows / R;
  const auto sg = it.get_sub_group();
  const int lane = sg.get_local_linear_id();
  const int stripe = Stripes == 1 ? 0 : sg.get_group_linear_id();
  const int blocks = k / 32;
  Vec<float, R> sum[Fragments] = {};
  for (int block = stripe; block < blocks; block += Stripes) {
    const int idx = block * 16 + lane;
    const Words raw = w[idx];
    const uint32_t e = s[idx];
    // Keep large finite BF16 activations in range during the K=32 dot.
    const uint32_t rebias = BF && e <= 246 ? 8u : 0u;
    const float scale = e8m0(e + rebias);
    const uint32_t bias = rebias ? 0x3b003b00u : 0x3f003f00u;
    Pairs b[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
#pragma unroll
      for (int j = 0; j < 2; ++j)
        unpack<BF>(b[t], j * 4, raw[t * 2 + j], bias);
    }

    // Hot experts reuse each weight block across 16-row panels.
    // Setting the actual panel height masks any rows of the next expert.
#pragma unroll
    for (int r0 = 0; r0 < Rows; r0 += Height) {
      const auto av = load_a<Height>(x, valid, k, r0, block, lane);
#pragma unroll
      for (int r = 0; r < Height; r += R) {
        Vec<float, R> dot = {};
#pragma unroll
        for (int t = 0; t < 2; ++t) {
          Vec<uint16_t, R> a;
#pragma unroll
          for (int j = 0; j < R; ++j)
            a[j] = av[t * Height + r + j];
          dot = dpas<BF, R>(dot, a, b[t]);
        }
        if constexpr (!BF) dot *= 16384.0f;
        sum[(r0 + r) / R] += dot * scale;
      }
    }
  }

  if constexpr (Stripes == 1) {
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      if (r < valid) out[r * n + col + lane] = sum[r / R][r % R];
  } else {
#pragma unroll
    for (int r = 0; r < Rows; ++r)
      partial[(r * Stripes + stripe) * 16 + lane] = sum[r / R][r % R];
    sycl::group_barrier(it.get_group());
    for (int r = stripe; r < valid; r += Stripes) {
      float value = 0;
#pragma unroll
      for (int g = 0; g < Stripes; ++g)
        value += partial[(r * Stripes + g) * 16 + lane];
      out[r * n + col + lane] = value;
    }
  }
}

template<bool BF, int Stripes>
class BucketedMoE;

template<bool BF, int Stripes>
void launch(sycl::queue &q, const uint16_t *x, const Words *w, const uint8_t *s,
            float *y, const Panel *panels, int n, int k, int tiles) {
  constexpr int Threads = 64;
  const int columns = n / 16;
  const size_t count = size_t(tiles) * columns;
  const size_t global = (count * Stripes * 16 + Threads - 1) / Threads * Threads;
  q.submit([&](sycl::handler &h) {
    Local partial(Stripes == 1 ? 1 : 16 * Threads, h);
    h.parallel_for<BucketedMoE<BF, Stripes>>(
        sycl::nd_range<1>(global, Threads),
        SmallGRF{[=](sycl::nd_item<1> it) {
          // Striped workgroups are either all active or all inactive. The
          // independent-subgroup mode never uses a workgroup barrier.
          const size_t id = Stripes == 1
              ? it.get_group_linear_id() * (Threads / 16) + it.get_sub_group().get_group_linear_id()
              : it.get_group_linear_id();
          if (id >= count) return;
          const int panel = int(id) / columns;
          const int col = (int(id) - panel * columns) * 16;
          const Panel p = panels[panel];
          const int valid = p[2];
          const size_t offset = (size_t(p[0]) * n + col) * (k / 32);
          const uint16_t *a = x + size_t(p[1]) * k;
          float *dst = y + size_t(p[1]) * n;
          const auto run = [&]<int Rows>() {
            project<BF, Rows, Stripes>(it, a, w + offset, s + offset, dst,
                                        valid, n, k, col, partial);
          };
          switch (p[3]) {
            case 1: run.template operator()<1>(); break;
            case 4: run.template operator()<4>(); break;
            case 8: run.template operator()<8>(); break;
            case 16: run.template operator()<16>(); break;
            case 32:
              if constexpr (Stripes == 1) run.template operator()<32>();
              break;
            case 64:
              if constexpr (Stripes == 1) run.template operator()<64>();
              break;
          }
        }});
  });
}
}  // namespace

void grouped_bucketed(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *s,
             void *y, int *meta, int *, int, int n, int k, int tiles,
             int mode, bool bf, bool fused) {
  if (fused) throw std::invalid_argument("bucketed schedule provides grouped linear only");
  const auto dispatch = [&]<bool BF, int Stripes>() {
    launch<BF, Stripes>(q, x, reinterpret_cast<const Words *>(w), s,
                        static_cast<float *>(y), reinterpret_cast<const Panel *>(meta),
                        n, k, tiles);
  };
  // A 128-GRF B70 admits 2048 subgroups at once. Keep four stripes
  // for sparse schedules and for longer dots with fewer than four waves.
  // Shorter K already has little work to amortize the SLM reduction.
  const size_t jobs = size_t(tiles) * (n / 16);
  constexpr int resident = 2048;
  const bool stripe = jobs < resident ||
                      (jobs < 4 * resident && k / 32 >= 4 * 8);
  if (mode == 4 && stripe) {
    if (bf) dispatch.template operator()<true, 4>();
    else dispatch.template operator()<false, 4>();
  } else {
    if (bf) dispatch.template operator()<true, 1>();
    else dispatch.template operator()<false, 1>();
  }
}
