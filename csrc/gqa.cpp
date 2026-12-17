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
  // The entire tile is initialized before merging. With eight parts,
  // extra lanes read the adjacent denominators / numerator entries, then
  // mask them out. Two uniform loads avoid divergent SLM branches.
  float local_max = src[lane];
  if (lane >= Parts) local_max = -FLT_MAX;
  m = sycl::reduce_over_group(sg, local_max, sycl::maximum<float>());
  float weight = sycl::native::exp2(local_max - m);
  float denom = src[Parts + lane];
  if (lane >= Parts) denom = 0.f;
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
          const int b = seq == 1 ? token : token / seq;
          const int t = seq == 1 ? 0 : token % seq;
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
            // One lane prefetches the next live pair. Draft rows already
            // share the same prefix and do not benefit from prefetches.
            int next = i + Splits * groups;
            if (seq == 1 && next <= pos + t && lane == 0) {
              sycl::ext::oneapi::experimental::prefetch(k + (kv + next) * 128, 128);
              sycl::ext::oneapi::experimental::prefetch(v + (kv + next) * 128, 128);
            }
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
}  // namespace

void m5_gqa(uintptr_t queue, uintptr_t queries, uintptr_t keys, uintptr_t values,
            uintptr_t output, uintptr_t scratch, int batch, int seq, int pos,
            int capacity) {
  auto &stream = *reinterpret_cast<sycl::queue *>(queue);
  if (!stream.is_in_order() || batch < 1 || batch > 16 || seq < 1 || seq > 9 ||
      pos < 0 || capacity < seq || pos > capacity - seq)
    throw std::invalid_argument("invalid GQA decode queue or shape");
  // A common reduction tree keeps probabilities and logits invariant
  // when independent windows move between B1, B8 and B16.
  // Share each K/V load across four query heads. The 8-by-16 FP32
  // reduction for every individual head is unchanged.
  launch<4, 16>(stream, reinterpret_cast<const BF16 *>(queries),
      reinterpret_cast<const BF16 *>(keys), reinterpret_cast<const BF16 *>(values),
      reinterpret_cast<BF16 *>(output), reinterpret_cast<float *>(scratch),
      batch, seq, pos, capacity);
}
