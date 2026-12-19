// Block-scaled E4M3FN and BF16 with a common SIMD16 B-panel format.
#include "dsv41_ops.hpp"
#include "dpas.hpp"
#include <stdexcept>

namespace dsv {
namespace {
inline float bf(U16 x) { return sycl::bit_cast<float>(uint32_t(x) << 16); }
inline U16 round8(U16 bits, int scale) {
  // BF16 -> E4M3FN -> BF16, all finite. Normal values lose four
  // fraction bits. For subnormals, use the E4M3 grid spacing 2^(scale-9).
  uint32_t mag = bits & 32767;
  float unit = sycl::bit_cast<float>(uint32_t(scale - 9 + 127) << 23);
  float inv = sycl::bit_cast<float>(uint32_t(9 - scale + 127) << 23);
  float v = bf(mag);
  float grid = sycl::rint(v * inv) * unit;
  uint32_t sub = sycl::bit_cast<uint32_t>(grid) >> 16;
  uint32_t normal = (mag + 7 + ((mag >> 4) & 1)) & ~15u;
  return (bits & 0x8000) | (int(mag >> 7) < scale + 121 ? sub : normal);
}
class DsvAct;
template <bool E> class DsvPack;

template <bool E> void tile(sycl::queue &q, const void *raw, void *dst, int n, int k) {
  // Store the pairs needed by the VNNI B operands, once during load.
  const int count = n * (k / 32);
  q.parallel_for<DsvPack<E>>(
      sycl::nd_range<1>(count, 16), SmallGRF{[=](sycl::nd_item<1> it) {
        int t = it.get_global_linear_id(), l = t & 15;
        int row = t / (k / 2) * 16 + l;
        int block = (t >> 4) % (k / 32);
        if constexpr (E) {
          Pairs v = static_cast<const Pairs *>(raw)[row * (k / 32) + block];
#pragma unroll
          for (int j = 0; j < 8; ++j)
            v[j] = (v[j] & 0xff0000ffu) | ((v[j] & 0xff00u) << 8) | ((v[j] & 0xff0000u) >> 8);
          static_cast<Pairs *>(dst)[t] = v;
        } else {
          auto p = static_cast<Pairs *>(dst);
#pragma unroll
          for (int j = 0; j < 2; ++j)
            p[(t - l) * 2 + l + j * 16] =
                static_cast<const Pairs *>(raw)[row * (k / 16) + block * 2 + j];
        }
      }});
}

inline uint32_t pair8(uint32_t u, float s) {
  auto v = sycl::bit_cast<Vec<_Float16, 2>>(u);
  uint32_t a = sycl::bit_cast<uint32_t>(float(v[0]) * s);
  uint32_t b = sycl::bit_cast<uint32_t>(float(v[1]) * s);
  return (a >> 16) | (b & 0xffff0000u);
}
inline Pairs expansion(Words x, float s) {
  Pairs b;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    b[2 * j] = pair8(((x[j] & 0x007f007fu) << 7) | ((x[j] & 0x00800080u) << 8), s);
    b[2 * j + 1] = pair8(((x[j] & 0x7f007f00u) >> 1) | (x[j] & 0x80008000u), s);
  }
  return b;
}

enum class Type { FP8, Plain, Logit, Router };
template <Type T, int R, int S> class DsvLinear;
template <Type T, int R, int S>
void matrix(sycl::queue &q, const U16 *x, const Weight &w, void *out, int rows, int groups) {
  constexpr int W = 16 * S;
  const int n = w.n, k = w.k, stride = k * groups;
  // Every supported matrix has K <= 8192. Keep panel strides in 16 bits.
  const uint16_t blocks = k / 32;
  const auto weights = static_cast<const Pairs *>(w.data);
  auto scale = w.scale;
  int width = n / groups;
  size_t jobs = size_t((rows + R - 1) / R) * (n / 16);
  q.submit([&](sycl::handler &h) {
    sycl::local_accessor<float> tmp(S == 1 ? 1 : R * W, h);
    h.parallel_for<DsvLinear<T, R, S>>(
        sycl::nd_range<1>(jobs * W, W), SmallGRF{[=](sycl::nd_item<1> it) {
          int tile = it.get_group_linear_id();
          int part = it.get_sub_group().get_group_linear_id(),
              lane = it.get_sub_group().get_local_linear_id();
          int first = tile / (n / 16) * R, col = (tile % (n / 16)) * 16 + lane;
          const U16 *base = x + first * stride + (col / width) * k;
          Vec<float, R> sum = {};
          uint16_t stripe = (col - lane) / 16;
          unsigned panel_begin = unsigned(stripe) * unsigned(blocks);
          const Pairs *panel = weights + panel_begin * (T == Type::FP8 ? 16 : 32) + lane;
          const auto plain = weights + unsigned(uint16_t(col)) * unsigned(uint16_t(blocks * 2));
          unsigned scale_begin = unsigned(uint16_t(col / 32)) * unsigned(blocks);
          // Keep the reference K-panel boundaries when prefill consumes
          // consecutive 32-value blocks. Long K uses full 192-element panels
          // followed by the remainder, including 192 + 64 for K=4096.
          Vec<float, R> total{};
          int stop = (blocks == 8 ? 4 : 6);
          for (int block = part; block < blocks; block += S) {
            Pairs lo, hi;
            if constexpr (T == Type::FP8) {
              Pairs raw = stream_weights(panel)[block * 16];
              uint32_t e = scale[scale_begin + block];
              float s = sycl::bit_cast<float>((e + 8u) << 23);
              lo = expansion(raw.lo, s);
              hi = expansion(raw.hi, s);
            } else if constexpr (T == Type::Plain) {
              auto v = plain + block * 2;
              lo = v[0];
              hi = v[1];
            } else {
              auto streamed = stream_weights(panel);
              lo = streamed[block * 32];
              hi = streamed[block * 32 + 16];
            }
            if constexpr (T == Type::FP8 && S == 1) {
              // Accumulate each prefill dot in increasing K order. Reuse
              // each expanded weight across the rows of this tile.
#pragma unroll
              for (int half = 0; half < 2; ++half) {
                const auto b = sycl::bit_cast<Vec<U16, 16>>(half ? hi : lo);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                  const int offset = sycl::min(r, rows - first - 1) * stride;
                  const auto a =
                      reinterpret_cast<const Vec<U16, 16> *>(base + offset)[2 * block + half];
#pragma unroll
                  for (int j = 0; j < 16; ++j)
                    sum[r] = sycl::fma(bf(a[j]), bf(b[j]), sum[r]);
                }
              }
              if (block + 1 == stop) {
                total += sum;
                sum = {};
                stop += 6;
              }
            } else {
              const auto a = load_a<R>(base, rows - first, stride, 0, block, lane);
              Vec<U16, R> v0, v1;
#pragma unroll
              for (int r = 0; r < R; ++r) {
                v0[r] = a[r];
                v1[r] = a[R + r];
              }
              sum = dpas<true, R>(sum, v0, lo);
              sum = dpas<true, R>(sum, v1, hi);
            }
          }
          if constexpr (T == Type::FP8 && S == 1)
            sum += total;
          if constexpr (S > 1) {
#pragma unroll
            for (int i = 0; i < R; ++i)
              tmp[i * W + part * 16 + lane] = sum[i];
            sycl::group_barrier(it.get_group());
            if (part)
              return;
#pragma unroll
            for (int i = 0; i < R; ++i) {
              sum[i] = 0;
#pragma unroll
              for (int j = 0; j < S; ++j)
                sum[i] += tmp[i * W + j * 16 + lane];
            }
          }
#pragma unroll 1
          for (int i = 0; i < R; ++i)
            if (first + i < rows) {
              const int offset = (first + i) * n + col;
              if constexpr (T == Type::Logit || T == Type::Router)
                static_cast<float *>(out)[offset] = sum[i];
              else
                static_cast<BF16 *>(out)[offset] = BF16(sum[i]);
            }
        }});
  });
}
} // namespace

void a8(sycl::queue &q, const U16 *x, U16 *y, int count) {
  q.parallel_for<DsvAct>(sycl::nd_range<1>(count / 2, 16), SmallGRF{[=](sycl::nd_item<1> it) {
                           int j = it.get_group_linear_id() * 32 + it.get_local_linear_id();
                           U16 u = x[j], v = x[j + 16];
                           int peak = sycl::reduce_over_group(
                               it.get_sub_group(), sycl::max(int(u & 32767), int(v & 32767)),
                               sycl::maximum<int>());
                           peak = sycl::max(peak, 0x38d2);
                           int exp = (peak >> 7) - 135 + ((peak & 127) > 96);
                           y[j] = round8(u, exp);
                           y[j + 16] = round8(v, exp);
                         }});
}
void pack(sycl::queue &q, const void *x, void *dst, int n, int k, bool fp8) {
  if (fp8)
    tile<true>(q, x, dst, n, k);
  else
    tile<false>(q, x, dst, n, k);
}
void fp8_linear(sycl::queue &q, const U16 *xq, const Weight &w, U16 *y, int m, int groups) {
  if (m == 1)
    matrix<Type::FP8, 1, 8>(q, xq, w, y, m, groups);
  else
    matrix<Type::FP8, 4, 1>(q, xq, w, y, m, groups);
}
void linear(sycl::queue &q, const U16 *x, const Weight &w, U16 *y, int m, int groups) {
  if (!m)
    return;
  if (w.scale) {
    if (!w.scratch)
      throw std::invalid_argument("missing projection scratch");
    a8(q, x, w.scratch, m * w.k * groups);
    fp8_linear(q, w.scratch, w, y, m, groups);
  } else {
    if (m == 1)
      matrix<Type::Plain, 1, 8>(q, x, w, y, m, groups);
    else
      matrix<Type::Plain, 8, 1>(q, x, w, y, m, groups);
  }
}
void head(sycl::queue &q, const U16 *x, const Weight &w, float *y, int rows) {
  if (rows == 1)
    matrix<Type::Logit, 1, 1>(q, x, w, y, rows, 1);
  else
    matrix<Type::Logit, 8, 1>(q, x, w, y, rows, 1);
}
// Each group returns the first index attaining its maximum. A second
// reduction compares those candidates directly in the original logits.
// The caller reuses the token input buffer once embedding is complete.
template <bool Final> class DsvTop1;
template <bool Final>
void top1(sycl::queue &q, const float *logits, int count, int *work, int groups) {
  constexpr int width = 256;
  q.parallel_for<DsvTop1<Final>>(
      sycl::nd_range<1>(groups * width, width), SmallGRF{[=](sycl::nd_item<1> it) {
        int id = 0x7fffffff;
        float best = -__builtin_inff();
        for (int t = it.get_global_linear_id(); t < count; t += groups * width) {
          int i = Final ? work[t] : t;
          float v = logits[i];
          if (sycl::isnan(v)) v = __builtin_inff();
          if (v > best || (v == best && i < id)) {
            best = v;
            id = i;
          }
        }
        auto group = it.get_group();
        float peak = sycl::reduce_over_group(group, best, sycl::maximum<float>());
        int winner = sycl::reduce_over_group(group, best == peak ? id : 0x7fffffff,
                                             sycl::minimum<int>());
        if (it.get_local_linear_id() == 0)
          work[it.get_group_linear_id()] = winner;
      }});
}
void greedy_token(sycl::queue &q, const float *logits, int vocab, int *work) {
  int groups = (vocab + 1023) / 1024;
  top1<false>(q, logits, vocab, work, groups);
  top1<true>(q, logits, groups, work, 1);
}
// A one-ulp shift at the router can move a SwiGLU input across two
// quantization boundaries. Use ordered FP32 products for prefill, sharing
// the packed sixteen-channel panel across four rows.
class DsvGateRows;
void project_gate(sycl::queue &q, const U16 *x, const Weight &w, float *y, int rows) {
  if (rows == 1) {
    matrix<Type::Router, 1, 16>(q, x, w, y, rows, 1);
    return;
  }
  constexpr int R = 4;
  int n = w.n, k = w.k;
  const auto packed = static_cast<const Pairs *>(w.data);
  q.parallel_for<DsvGateRows>(
      sycl::nd_range<1>(size_t((rows + R - 1) / R) * n, 16), SmallGRF{[=](sycl::nd_item<1> it) {
        int tid = it.get_global_linear_id(), col = tid % n, first = tid / n * R;
        int lane = it.get_local_linear_id();
        auto base = packed + (col - lane) * (k / 16) + lane;
        Vec<float, R> total{};
        for (int lo = 0; lo < k;) {
          const int hi = lo + ((k - lo == 256) ? 128 : sycl::min(k - lo, 192));
          Vec<float, R> part{};
          for (int j = lo; j < hi; j += 16) {
            auto v = sycl::bit_cast<Vec<U16, 16>>(base[j]);
#pragma unroll
            for (int r = 0; r < R; ++r) {
              auto a = reinterpret_cast<const Vec<U16, 16> *>(
                  x + sycl::min(first + r, rows - 1) * k + j)[0];
#pragma unroll
              for (int z = 0; z < 16; ++z)
                part[r] = sycl::fma(bf(v[z]), bf(a[z]), part[r]);
            }
          }
          total += part;
          lo = hi;
        }
#pragma unroll
        for (int r = 0; r < R; ++r)
          if (first + r < rows)
            y[(first + r) * n + col] = total[r];
      }});
}
} // namespace dsv
