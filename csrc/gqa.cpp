#include "gqa.hpp"
#include "dpas.hpp"
#include <cfloat>

namespace {
using HeadSlice = Vec<float, 8>;

// One contiguous 16-byte vector per lane covers a whole 128-wide BF16 head.
inline HeadSlice read_head(const BF16 *src, int lane) {
  const auto bits = reinterpret_cast<const Vec<uint16_t, 8> *>(src)[lane];
  HeadSlice f;
#pragma unroll
  for (int j = 0; j < 8; ++j)
    f[j] = float(sycl::bit_cast<BF16>(bits[j]));
  return f;
}

// Merge numerator vectors in FP32 using the same max shift as the denominator.
// Each subgroup merges 16 output channels independently. An empty partition
// has maximum -FLT_MAX and zero numerator and denominator.
template<int Parts, class Ptr>
inline float merge(sycl::sub_group sg, Ptr src, int channel, float &m, float &d) {
  const int lane = sg.get_local_linear_id();
  float local_max = lane < Parts ? src[lane] : -FLT_MAX;
  m = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
  float weight = sycl::native::exp2(local_max - m);
  float denom = lane < Parts ? src[Parts + lane] : 0.f;
  d = sycl::reduce_over_group(sg, weight * denom, sycl::plus<float>());
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < Parts; ++i) {
    float term = src[2 * Parts + i * 128 + channel];
    sum = sycl::fma(term, sycl::group_broadcast(sg, weight, i), sum);
  }
  return sum;
}

template<int Heads, int Splits> class GqaPartial;
template<int Splits> class GqaFinalize;

template<int Heads, int Splits>
void launch(sycl::queue &queue, const BF16 *q, const BF16 *k, const BF16 *v,
            BF16 *out, float *scratch, int batch, int seq, int pos, int capacity) {
  constexpr int groups = 8, threads = groups * 16;
  static_assert(8 % Heads == 0 && Splits <= 16);
  const size_t rows = size_t(batch) * seq * 32;
  queue.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> partials(Heads * groups * 130, h);
    h.parallel_for<GqaPartial<Heads, Splits>>(
        sycl::nd_range<1>(rows / Heads * Splits * threads, threads),
        SmallGRF{[=](sycl::nd_item<1> it) {
          auto sg = it.get_sub_group();
          const int tile = it.get_group_linear_id(), split = tile % Splits;
          const int row = (tile / Splits) * Heads;
          const int head = row % 32, token = row / 32;
          const int b = token / seq, t = token % seq;
          const int group = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
          const size_t kv = size_t(b * 4 + head / 8) * capacity;
          HeadSlice query[Heads], sums[Heads] = {};
          float maximum[Heads], denominator[Heads] = {};
#pragma unroll
          for (int a = 0; a < Heads; ++a) {
            query[a] = read_head(q + ((b * 32 + head + a) * seq + t) * 128, lane);
            maximum[a] = -FLT_MAX;
          }

          // The partition and reduction order for each live prefix are
          // independent of draft length, including a rollback across a tile.
          for (int i = split * groups + group; i <= pos + t; i += Splits * groups) {
            auto key = read_head(k + (kv + i) * 128, lane);
            auto value = read_head(v + (kv + i) * 128, lane);
#pragma unroll
            for (int a = 0; a < Heads; ++a) {
              float dot = 0.f;
#pragma unroll
              for (int j = 0; j < 8; ++j)
                dot = sycl::fma(query[a][j], key[j], dot);
              dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
              // log2(e)/sqrt(128). One exponential rescales the smaller logit.
              float score = dot * 0.12751743082459868f;
              float factor = sycl::native::exp2(-sycl::fabs(score - maximum[a]));
              float old = score > maximum[a] ? factor : 1.f;
              float add = score > maximum[a] ? 1.f : factor;
              maximum[a] = sycl::fmax(maximum[a], score);
              denominator[a] = sycl::fma(denominator[a], old, add);
#pragma unroll
              for (int j = 0; j < 8; ++j)
                sums[a][j] = sycl::fma(value[j], add, sums[a][j] * old);
            }
          }
          auto slm = partials.template get_multi_ptr<sycl::access::decorated::no>().get();
#pragma unroll
          for (int a = 0; a < Heads; ++a) {
            auto dst = slm + a * groups * 130;
            if (!lane) {
              dst[group] = maximum[a];
              dst[groups + group] = denominator[a];
            }
            reinterpret_cast<HeadSlice *>(dst + 2 * groups + group * 128)[lane] = sums[a];
          }
          sycl::group_barrier(it.get_group());
          const int channel = it.get_local_linear_id();
#pragma unroll
          for (int a = 0; a < Heads; ++a) {
            float m, d;
            float sum = merge<groups>(sg, slm + a * groups * 130, channel, m, d);
            float *dst = scratch + (row + a) * Splits * 130;
            if (!channel) {
              dst[split] = m;
              dst[Splits + split] = d;
            }
            dst[2 * Splits + split * 128 + channel] = sum;
          }
        }});
  });
  queue.parallel_for<GqaFinalize<Splits>>(
      sycl::nd_range<1>(rows * threads, threads),
      SmallGRF{[=](sycl::nd_item<1> it) {
        int row = it.get_group_linear_id(), channel = it.get_local_linear_id();
        float m, d;
        float sum = merge<Splits>(it.get_sub_group(), scratch + row * Splits * 130,
                                  channel, m, d);
        out[row * 128 + channel] = BF16(sum / d);
      }});
}

#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL extern "C" Pairs __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
    intptr_t, int, int, int, Vec<int, 2>);
SYCL_EXTERNAL extern "C" Pairs __builtin_IB_subgroup_block_read_flat_transform_u16_k16(
    intptr_t, int, int, int, Vec<int, 2>);
#endif

// Row pitches are 256 bytes. Transpose pairs of BF16 keys into DPAS B
// order. Transform adjacent V rows into VNNI pairs instead. Using pos as
// height minus one makes the hardware zero-fill a partial final block.
template<bool Key>
inline Pairs read_tile(intptr_t base, int pos, int j, int i) {
#ifdef __SYCL_DEVICE_ONLY__
  if constexpr (Key)
    return __builtin_IB_subgroup_block_read_flat_transpose_u32_k8(
        base, 255, pos, 255, Vec<int, 2>{j * 8, i});
  else
    return __builtin_IB_subgroup_block_read_flat_transform_u16_k16(
        base, 255, pos, 255, Vec<int, 2>{j * 16, i});
#else
  return {};
#endif
}

// Eight subgroups cover disjoint 16-key blocks, then combine in SLM.
// Each KV block serves four query heads. This removes the global
// workspace round trip at large batch sizes.
template<int Heads, int Splits> class GqaDpas;

template<int Heads, int Splits, int Prefetch>
void matrix(sycl::queue &queue, const BF16 *q, const BF16 *k, const BF16 *v,
            BF16 *out, float *, int batch, int, int pos, int capacity) {
  static_assert(8 % Heads == 0 && 8 % Prefetch == 0 && Splits == 8);
  const size_t rows = size_t(batch) * 32;
  queue.submit([&](sycl::handler &h) {
    sycl::local_accessor<float, 1> partials(Heads * Splits * 130, h);
    h.parallel_for<GqaDpas<Heads, Splits>>(
        sycl::nd_range<1>(rows / Heads * Splits * 16, Splits * 16),
        SmallGRF{[=](sycl::nd_item<1> it) {
          auto sg = it.get_sub_group();
          const int lane = sg.get_local_linear_id();
          const int tile = it.get_global_linear_id() / 16;
          const int split = tile % Splits, row = (tile / Splits) * Heads;
          const size_t kv = size_t(row / 8) * capacity * 128;
          const intptr_t kb = reinterpret_cast<intptr_t>(k + kv);
          const intptr_t vb = reinterpret_cast<intptr_t>(v + kv);
          Vec<float, Heads> maximum = {}, denominator = {}, sums[8] = {};
          Vec<uint16_t, Heads> query[8];
          maximum -= FLT_MAX;
#pragma unroll
          for (int j = 0; j < 8; ++j)
#pragma unroll
            for (int a = 0; a < Heads; ++a)
              query[j][a] = sycl::bit_cast<uint16_t>(q[(row + a) * 128 + j * 16 + lane]);
          for (int i = split * 16; i <= pos; i += Splits * 16) {
            Vec<float, Heads> dot = {};
#pragma unroll
            for (int f = 0; f < 8; f += Prefetch) {
              Pairs keys[Prefetch];
#pragma unroll
              for (int j = 0; j < Prefetch; ++j)
                keys[j] = read_tile<true>(kb, pos, f + j, i);
#pragma unroll
              for (int j = 0; j < Prefetch; ++j)
                dot = dpas<true, Heads>(dot, query[f + j], keys[j]);
            }
            Vec<uint16_t, Heads> high, low;
            Vec<float, Heads> old;
#pragma unroll
            for (int a = 0; a < Heads; ++a) {
              float score = lane + i <= pos ? dot[a] * 0.12751743082459868f : -FLT_MAX;
              float local = sycl::reduce_over_group(sg, score, sycl::maximum<float>());
              float top = sycl::fmax(maximum[a], local);
              old[a] = sycl::native::exp2(maximum[a] - top);
              maximum[a] = top;
              float p = sycl::native::exp2(score - top);
              float sum = sycl::reduce_over_group(sg, p, sycl::plus<float>());
              denominator[a] = sycl::fma(denominator[a], old[a], sum);
              // Carry the probability rounding residual in a second BF16
              // DPAS pass. Denominator and both accumulations stay FP32.
              BF16 hi = BF16(p);
              high[a] = sycl::bit_cast<uint16_t>(hi);
              low[a] = sycl::bit_cast<uint16_t>(BF16(p - float(hi)));
            }
#pragma unroll
            for (int f = 0; f < 8; f += Prefetch) {
              Pairs values[Prefetch];
#pragma unroll
              for (int j = 0; j < Prefetch; ++j)
                values[j] = read_tile<false>(vb, pos, f + j, i);
#pragma unroll
              for (int j = 0; j < Prefetch; ++j) {
                auto acc = dpas<true, Heads>(sums[f + j] * old, high, values[j]);
                sums[f + j] = dpas<true, Heads>(acc, low, values[j]);
              }
            }
          }
          auto slm = partials.template get_multi_ptr<sycl::access::decorated::no>().get();
#pragma unroll
          for (int a = 0; a < Heads; ++a) {
            auto dst = slm + a * Splits * 130;
            if (!lane) {
              dst[split] = maximum[a];
              dst[Splits + split] = denominator[a];
            }
#pragma unroll
            for (int j = 0; j < 8; ++j)
              dst[2 * Splits + split * 128 + j * 16 + lane] = sums[j][a];
          }
          sycl::group_barrier(it.get_group());
          const int channel = it.get_local_linear_id();
#pragma unroll
          for (int a = 0; a < Heads; ++a) {
            float m, d;
            float sum = merge<Splits>(sg, slm + a * Splits * 130, channel, m, d);
            out[(row + a) * 128 + channel] = BF16(sum / d);
          }
        }});
  });
}
}  // namespace

void m5_gqa(uintptr_t queue, uintptr_t queries, uintptr_t keys, uintptr_t values,
            uintptr_t output, uintptr_t scratch, int batch, int seq, int pos,
            int capacity) {
  auto &stream = *reinterpret_cast<sycl::queue *>(queue);
  if (!stream.is_in_order() || batch < 1 || batch > 16 || seq < 1 || seq > 9 ||
      pos < 0 || capacity < seq || pos > capacity - seq)
    throw std::invalid_argument("invalid GQA decode queue or shape");
  // These DPAS loads require a 64-byte aligned base. The general path
  // also handles B=1 verification, preserving exact greedy reductions.
  auto run = batch == 1 ? launch<2, 16> : launch<2, 4>;
  if (batch >= 8 && seq == 1 && !((keys | values) & 63))
    run = matrix<4, 8, 4>;
  run(stream, reinterpret_cast<const BF16 *>(queries),
      reinterpret_cast<const BF16 *>(keys), reinterpret_cast<const BF16 *>(values),
      reinterpret_cast<BF16 *>(output), reinterpret_cast<float *>(scratch),
      batch, seq, pos, capacity);
}
