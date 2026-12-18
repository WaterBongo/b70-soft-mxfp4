// Consume unmodified checkpoint bytes in every tier. No packed mirror on disk.
#include "dsv41_ops.hpp"
#include "dpas.hpp"
#include "dsv41_math.hpp"
namespace dsv {
namespace {
inline float value(U16 u) { return sycl::bit_cast<float>(uint32_t(u) << 16); }
inline uint32_t interleave(uint32_t x) {
  // [0,1,2,3,4,5,6,7] -> [0,2,1,3,4,6,5,7] -> [0,2,4,6,1,3,5,7].
  uint32_t t = ((x >> 4) ^ x) & 0x00f000f0u;
  x ^= t ^ (t << 4);
  t = ((x >> 8) ^ x) & 0x0000ff00u;
  return x ^ t ^ (t << 8);
}
template <int R> inline Vec<float, R> dot32(Words raw, Vec<U16, R> a, Vec<U16, R> b) {
  Vec<float, R> z = {};
  Pairs panel;
#pragma unroll
  for (int j = 0; j < 2; ++j) {
    unpack<true>(panel, 0, interleave(raw[j * 2]), 0x3f003f00u);
    unpack<true>(panel, 4, interleave(raw[j * 2 + 1]), 0x3f003f00u);
    z = dpas<true, R>(z, j ? b : a, panel);
  }
  return z;
}
// At a BF16 rounding boundary, replay the affected dot using the
// reference panel order. Narrow trailing rows use four interleaved sums.
inline float refine_expert(float previous, const U16 *x, const Words *w, const uint8_t *scales,
                           int blocks, bool tail) {
  unsigned bits = sycl::bit_cast<unsigned>(previous) & 0xffff;
  // Use a 64-ULP radius for the routed dot products.
  if (bits < 32768 - 64 || bits > 32768 + 64)
    return previous;
  float total = 0.f;
  Vec<float, 4> sum{};
  // Split a final 256-element panel into two 128-element halves.
  int stop = blocks == 8 ? 4 : 6;
  for (int block = 0; block < blocks; ++block) {
    Words word = w[block];
    float scale = e8m0(scales[block]);
#pragma unroll 1
    for (int j = 0; j < 4; ++j) {
      Pairs pairs;
      unpack<true>(pairs, 0, interleave(word[j]), 0x3f003f00u);
      auto v = reinterpret_cast<const Vec<U16, 8> *>(x)[4 * block + j];
#pragma unroll
      for (int k = 0; k < 8; ++k) {
        float y = value(U16(pairs[k >> 1] >> (16 * (k & 1)))) * scale;
        sum[tail ? k & 3 : 0] += value(v[k]) * y;
      }
    }
    if (!tail && block + 1 == stop) {
      total += sum[0];
      sum[0] = 0.f;
      stop += (blocks - stop == 8 ? 4 : 6);
    }
  }
  return tail ? (sum[0] + sum[2]) + (sum[1] + sum[3]) : total + sum[0];
}

template <bool Gate, int R, int S> class DsvExpert;
template <bool Gate, int R, int S>
void dispatch(sycl::queue &q, const U16 *x, const uint8_t *bank, const Route *routes,
              const Tile *tiles, const int *ids, U16 *out, int nt, int h, int inter) {
  constexpr int W = 16 * S, P = Gate ? 2 : 1;
  const int n = Gate ? inter : h, k = Gate ? h : inter, blocks = k / 32, plane = h * inter / 32;
  const size_t slot_bytes = size_t(plane) * 51;
  q.submit([&](sycl::handler &cgh) {
    sycl::local_accessor<float> tmp(S == 1 ? 1 : P * W, cgh);
    cgh.parallel_for<DsvExpert<Gate, R, S>>(
        sycl::nd_range<1>(size_t(nt) * (n / 16) * W, W), SmallGRF{[=](sycl::nd_item<1> it) {
          int job = it.get_group_linear_id();
          int part = it.get_sub_group().get_group_linear_id(),
              l = it.get_sub_group().get_local_linear_id();
          int col = (job % (n / 16)) * 16 + l;
          Tile t = tiles[job / (n / 16)];
          const auto ptr = bank + size_t(t.slot) * slot_bytes;
          const auto w = stream_weights(reinterpret_cast<const Words *>(ptr));
          const auto scale = ptr + 48 * plane;
          Vec<float, R> acc[P] = {};
          int row[R];
#pragma unroll
          for (int r = 0; r < R; ++r) {
            int pos = t.first + (r < t.count ? r : 0);
            row[r] = Gate ? ids[pos] / 6 : pos;
          }
          Vec<float, R> panel[P] = {};
          int stop = blocks == 8 ? 4 : 6;
          for (int b = part; b < blocks; b += S) {
            Vec<U16, R> a0, a1;
#pragma unroll
            for (int r = 0; r < R; ++r) {
              int off = row[r] * k + b * 32 + l;
              a0[r] = x[off];
              a1[r] = x[off + 16];
            }
#pragma unroll
            for (int p = 0; p < P; ++p) {
              int index = (Gate ? 2 * p : 1) * plane + col * blocks + b;
              auto z = dot32<R>(w[index], a0, a1);
              if constexpr (S == 1)
                panel[p] += z * e8m0(scale[index]);
              else
                acc[p] += z * e8m0(scale[index]);
            }
            if constexpr (S == 1) {
              if (b + 1 == stop || b + 1 == blocks) {
#pragma unroll
                for (int p = 0; p < P; ++p) {
                  acc[p] += panel[p];
                  panel[p] = {};
                }
                stop += (blocks - stop == 8 ? 4 : 6);
              }
            }
          }
          if constexpr (S > 1) {
#pragma unroll
            for (int p = 0; p < P; ++p)
              tmp[p * W + part * 16 + l] = acc[p][0];
            sycl::group_barrier(it.get_group());
            if (part)
              return;
#pragma unroll
            for (int p = 0; p < P; ++p) {
              float v = 0;
#pragma unroll
              for (int s = 0; s < S; ++s)
                v += tmp[p * W + s * 16 + l];
              acc[p][0] = v;
            }
          }
#pragma unroll 1
          for (int r = 0; r < R; ++r)
            if (r < t.count) {
              int pos = t.first + r, id = ids[pos];
              if constexpr (S == 1) {
#pragma unroll
                for (int p = 0; p < P; ++p) {
                  int index = (Gate ? 2 * p : 1) * plane + col * blocks;
                  acc[p][r] = refine_expert(acc[p][r], x + uint16_t(row[r]) * uint16_t(k),
                                            reinterpret_cast<const Words *>(ptr) + index,
                                            scale + index, blocks, r >= t.panel_rows);
                }
              }
              if constexpr (Gate) {
                float g = sycl::fmin(float(BF16(acc[0][r])), 10.f);
                float u = sycl::clamp(float(BF16(acc[1][r])), -10.f, 10.f);
                out[uint16_t(pos) * uint16_t(n) + col] =
                    sycl::bit_cast<U16>(BF16((g / (1.f + exp32(-g))) * u * routes[id].coeff));
              } else
                out[uint16_t(id) * uint16_t(n) + col] = sycl::bit_cast<U16>(BF16(acc[0][r]));
            }
        }});
  });
}
class DsvCombine;
} // namespace
void routed(sycl::queue &q, const U16 *x, const uint8_t *bank, const Route *routes,
            const Tile *tiles, const int *ids, U16 *gate, U16 *down, int nt, int pairs, int h,
            int inter, bool decode) {
  if (!nt)
    return;
  if (decode)
    dispatch<true, 1, 8>(q, x, bank, routes, tiles, ids, gate, nt, h, inter);
  else
    dispatch<true, 8, 1>(q, x, bank, routes, tiles, ids, gate, nt, h, inter);
  a8(q, gate, gate, pairs * inter);
  if (decode)
    dispatch<false, 1, 4>(q, gate, bank, routes, tiles, ids, down, nt, h, inter);
  else
    dispatch<false, 8, 1>(q, gate, bank, routes, tiles, ids, down, nt, h, inter);
}
void combine(sycl::queue &q, const U16 *down, const U16 *shared, const Route *routes, U16 *out,
             int rows, int h) {
  q.parallel_for<DsvCombine>(sycl::nd_range<1>(size_t(rows) * h, 128),
                             SmallGRF{[=](sycl::nd_item<1> it) {
                               int idx = it.get_global_linear_id(), t = idx / h, c = idx % h;
                               float sum = 0;
                               // Always add in ascending expert order, independent of residency.
                               int last = -1;
#pragma unroll
                               for (int i = 0; i < 6; ++i) {
                                 int next = 384, id = 0;
#pragma unroll
                                 for (int j = 0; j < 6; ++j) {
                                   int e = routes[6 * t + j].expert;
                                   if (e > last && e < next) {
                                     next = e;
                                     id = j;
                                   }
                                 }
                                 last = next;
                                 sum += value(down[(6 * t + id) * h + c]);
                               }
                               out[idx] = sycl::bit_cast<U16>(BF16(sum + value(shared[idx])));
                             }});
}
} // namespace dsv
