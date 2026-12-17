#include "mxfp8.h"
#include "dpas.hpp"

namespace {
// Each little-endian dword stores k0,k2,k1,k3, so the two bytes in the
// low (or high) position of its two halfwords form a DPAS VNNI pair.
// Adding (scale - 7) to the E4 exponent applies both E8M0 and the BF16
// bias exactly. Validated scales keep both adds inside their halfwords.
inline uint32_t normal_pair(uint32_t u, uint32_t bias) {
  return ((u & 0x007f007fu) << 4) + ((u & 0x00800080u) << 8) + bias;
}

inline uint32_t scalar(uint32_t u, uint32_t scale) {
  const uint32_t sign = (u & 128) << 8;
  const uint32_t mag = u & 127;
  if (mag >= 8) return sign + (mag << 4) + ((scale - 7) << 7);
  // Subnormals equal mag * 2^-9 before the block scale. The integer
  // conversion supplies the normalized exponent and mantissa for 1..7.
  const uint32_t bf = sycl::bit_cast<uint32_t>(float(mag)) >> 16;
  return sign + (mag ? bf + (scale << 7) - (136 << 7) : 0);
}

inline Pairs expand(const Words raw, uint32_t scale, sycl::sub_group sg) {
  uint32_t all = ~0u;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    all &= (raw[i] & 0x7f7f7f7fu) + 0x78787878u;

  Pairs packed;
  const uint32_t bias = (scale - 7) * 0x00800080u;
  if (sycl::all_of_group(sg, (all & 0x80808080u) == 0x80808080u)) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      packed[2*i] = normal_pair(raw[i], bias);
      packed[2*i+1] = normal_pair(raw[i] >> 8, bias);
    }
  } else {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      packed[2*i] = scalar(raw[i], scale) | (scalar(raw[i] >> 16, scale) << 16);
      packed[2*i+1] = scalar(raw[i] >> 8, scale) | (scalar(raw[i] >> 24, scale) << 16);
    }
  }
  return packed;
}

template<int Rows, int Groups>
class Mxfp8Projection;

template<int Rows, int Groups>
void project(sycl::queue &q, const uint16_t *x, const Pairs *w,
             const uint8_t *scales, uint16_t *out, int m, int n, int k) {
  constexpr int R = Rows > 8 ? 8 : Rows;
  constexpr int panels = Rows / R;
  constexpr int threads = 16 * Groups;
  const int blocks = k / 32;
  const size_t jobs = size_t(n / 16) * ((m + Rows - 1) / Rows);
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> partial(Groups > 1 ? Rows * threads : 1, h);
    h.parallel_for<Mxfp8Projection<Rows, Groups>>(
        sycl::nd_range<1>(jobs * threads, threads),
        SmallGRF{[=](sycl::nd_item<1> item) {
          const auto sg = item.get_sub_group();
          const int lane = sg.get_local_linear_id();
          const int part = sg.get_group_linear_id();
          const int tile = item.get_group_linear_id();
          const int first = tile / (n / 16) * Rows;
          const int col = tile % (n / 16) * 16 + lane;
          Vec<float, R> sum[panels] = {};
          for (int block = part; block < blocks; block += Groups) {
            const int idx = (col - lane) * blocks + block * 16 + lane;
            const Pairs raw = w[idx];
            const uint32_t scale = scales[idx];
            const auto a = load_a<Rows>(x, m, k, first, block, lane);
#pragma unroll
            for (int t = 0; t < 2; ++t) {
              const Pairs b = expand(t ? raw.hi : raw.lo, scale, sg);
#pragma unroll
              for (int p = 0; p < panels; ++p) {
                Vec<uint16_t, R> v;
#pragma unroll
                for (int r = 0; r < R; ++r)
                  v[r] = a[t * Rows + p * R + r];
                sum[p] = dpas<true, R>(sum[p], v, b);
              }
            }
          }
          if constexpr (Groups == 1) {
#pragma unroll
            for (int r = 0; r < Rows; ++r)
              if (first + r < m)
                out[(first + r)*n + col] =
                    sycl::bit_cast<uint16_t>(BF16(sum[r / R][r % R]));
          } else {
#pragma unroll
            for (int r = 0; r < Rows; ++r)
              partial[r * threads + part * 16 + lane] = sum[r / R][r % R];
            sycl::group_barrier(item.get_group());
            for (int r = part; r < Rows && first + r < m; r += Groups) {
              float value = 0;
#pragma unroll
              for (int g = 0; g < Groups; ++g)
                value += partial[r * threads + g * 16 + lane];
              out[(first + r)*n + col] = sycl::bit_cast<uint16_t>(BF16(value));
            }
          }
        }});
  });
}
}  // namespace

void mxfp8(sycl::queue &q, const uint16_t *x, const uint8_t *w,
           const uint8_t *scales, uint16_t *out, int m, int n, int k) {
  const auto *weights = reinterpret_cast<const Pairs *>(w);
  // Identical split-K ordering for every target width, including rejected
  // draft rows. Prefill needs no extra K parallelism on large matrices.
  if (m == 1) project<1, 16>(q, x, weights, scales, out, m, n, k);
  else if (m <= 4) project<4, 16>(q, x, weights, scales, out, m, n, k);
  else if (m <= 8) project<8, 16>(q, x, weights, scales, out, m, n, k);
  else if (m <= 16) project<16, 16>(q, x, weights, scales, out, m, n, k);
  else project<16, 1>(q, x, weights, scales, out, m, n, k);
}
