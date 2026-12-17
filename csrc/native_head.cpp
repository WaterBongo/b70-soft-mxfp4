// The BF16 vocabulary projection has 9,496 column tiles, enough independent
// work even at one row. Stream weights in DPAS order without any split-K.
#include "dpas.hpp"
#include <sycl/ext/intel/experimental/cache_control_properties.hpp>
#include <sycl/ext/oneapi/experimental/annotated_ptr/annotated_ptr.hpp>

namespace {
constexpr int vocab = 151936;
constexpr int hidden = 2048;

template<int R> class VocabProjection;

template<int R>
void project(sycl::queue &q, const uint16_t *x, const Pairs *weights,
             BF16 *out, int rows) {
  constexpr int step = R == 16 ? 8 : R;
  int tiles = (rows + R - 1) / R;
  q.parallel_for<VocabProjection<R>>(
      sycl::nd_range<1>(size_t(tiles) * vocab, 64),
      SmallGRF{[=](sycl::nd_item<1> item) {
        const int index = item.get_global_linear_id();
        int row = index / vocab * R;
        int col = index % vocab;
        int lane = item.get_sub_group().get_local_linear_id();
        // Each decode tile streams its weights once. Leave activations cached.
        const Pairs *base = weights + (col - lane) * (hidden / 16) + lane;
#ifdef __SYCL_DEVICE_ONLY__
        using namespace sycl::ext::intel::experimental;
        sycl::ext::oneapi::experimental::annotated_ptr w(
            base,
            read_hint<cache_control<cache_mode::streaming, cache_level::L1>,
                      cache_control<cache_mode::uncached, cache_level::L2>>);
#else
        const Pairs *w = base;
#endif
        Vec<float, step> accum[R / step] = {};
        // The 16-row tile needs extra activation and accumulator GRFs.
        constexpr int blocks = R == 16 ? 2 : 4;
#pragma unroll blocks
        for (int b = 0; b < hidden / 32; ++b) {
          auto v = load_a<R>(x + row * hidden, rows - row, hidden, 0, b, lane);
#pragma unroll
          for (int t = 0; t < 2; ++t) {
            Pairs pairs = w[(2 * b + t) * 16];
#pragma unroll
            for (int p = 0; p < R / step; ++p) {
              Vec<uint16_t, step> a;
#pragma unroll
              for (int i = 0; i < step; ++i) a[i] = v[t * R + p * step + i];
              accum[p] = dpas<true, step>(accum[p], a, pairs);
            }
          }
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
          if (row + i < rows)
            out[(row + i) * vocab + col] = BF16(accum[i / step][i % step]);
      }});
}
}  // namespace

void native_head(sycl::queue &q, uintptr_t input, uintptr_t packed,
                 uintptr_t result, int rows) {
  auto x = reinterpret_cast<const uint16_t *>(input);
  auto w = reinterpret_cast<const Pairs *>(packed);
  auto y = reinterpret_cast<BF16 *>(result);
  if (rows == 1) project<1>(q, x, w, y, rows);
  else if (rows <= 8) project<8>(q, x, w, y, rows);
  else project<16>(q, x, w, y, rows);
}
