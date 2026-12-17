// One in-order submission loop. All matrices, live routes, scratch and
// outputs stay on XPU. native.py retains and validates their storage.
#ifndef __SYCL_DEVICE_ONLY__
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#endif
#define M5_EMBED_FUSED
#include "../mxfp4_infer/fused.cpp"
#include "mxfp8.h"
#include "gqa.hpp"
#include <array>
#include <vector>

using Words = uint32_t __attribute__((ext_vector_type(4)));
void dynamic_route(sycl::queue &, const uint16_t *, const int64_t *, const float *,
                   const Words *, const uint8_t *, const Words *, const uint8_t *,
                   int *, uint16_t *, uint16_t *, float *, float *,
                   int, int, int, int, int, int, bool, bool);
void native_head(sycl::queue &, uintptr_t, uintptr_t, uintptr_t, int);

namespace {
constexpr int layers = 48, vocab = 151936, hidden = 2048, experts = 128;
constexpr int chunks = 128;

template<class T>
T *ptr(uintptr_t p) { return reinterpret_cast<T *>(p); }

class Embedding;
template<int R> class Router;
class Select;
class AddMoE;
class Convert;
template<bool Final> class MaxReduce;

void embed(sycl::queue &q, const int64_t *ids, const BF *table, BF *x, int rows) {
  q.parallel_for<Embedding>(sycl::nd_range<1>(size_t(rows) * hidden, 128),
      SmallGRF{[=](sycl::nd_item<1> item) {
        int i = item.get_global_linear_id();
        auto id = uint64_t(ids[i / hidden]);
        x[i] = id < vocab ? table[id * hidden + i % hidden] :
                            sycl::bit_cast<BF>(uint16_t(0x7fc0));
      }});
}

// Batch 8 and 16 share each BF16 router load across four rows. Keep the
// 128-thread reduction order and BF16 rounding identical to one-row routing.
template<int R>
void router_dots(sycl::queue &q, const BF *x, const BF *w, BF *scores, int rows) {
  constexpr int threads = 128;
  q.parallel_for<Router<R>>(
      sycl::nd_range<1>(size_t(rows / R) * experts * threads, threads),
      SmallGRF{[=](sycl::nd_item<1> item) {
        int job = item.get_group_linear_id();
        int lane = item.get_local_linear_id();
        int row = job / experts * R;
        int expert = job % experts;
        float sums[R] = {};
#pragma unroll
        for (int k = lane; k < hidden; k += threads) {
          float value = float(w[expert * hidden + k]);
#pragma unroll
          for (int r = 0; r < R; ++r)
            sums[r] += float(x[(row + r) * hidden + k]) * value;
        }
#pragma unroll
        for (int r = 0; r < R; ++r) {
          float dot = sycl::reduce_over_group(item.get_group(), sums[r], sycl::plus<float>());
          if (!lane) scores[(row + r) * experts + expert] = BF(dot);
        }
      }});
}

void route(sycl::queue &q, const BF *x, const BF *w, BF *scores,
           int64_t *ids, float *coeff, int rows, int batch) {
  if (batch == 8 || batch == 16) router_dots<4>(q, x, w, scores, rows);
  else router_dots<1>(q, x, w, scores, rows);

  // A subgroup owns all 128 experts. A sortable BF16 key makes ties stable
  // by lower expert ID. Normalizing just the selected eight cancels the
  // common denominator of the full softmax and its subsequent renormalization.
  q.parallel_for<Select>(sycl::nd_range<1>(size_t(rows) * 16, 16),
      SmallGRF{[=](sycl::nd_item<1> item) {
        auto sg = item.get_sub_group();
        int row = item.get_group_linear_id();
        int lane = item.get_local_linear_id();
        uint32_t keys[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          int id = i * 16 + lane;
          uint32_t bits = sycl::bit_cast<uint16_t>(scores[row * experts + id]);
          if (bits == 0x8000) bits = 0;
          uint32_t order = bits ^ (bits & 0x8000 ? 0xffff : 0x8000);
          keys[i] = (order << 8) | (255 - id);
        }
        int chosen = 0;
        float selected = 0, first = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          uint32_t local = 0;
#pragma unroll
          for (int i = 0; i < 8; ++i) local = sycl::max(local, keys[i]);
          uint32_t best = sycl::reduce_over_group(sg, local, sycl::maximum<uint32_t>());
#pragma unroll
          for (int i = 0; i < 8; ++i)
            if (keys[i] == best) keys[i] = 0;
          uint32_t order = best >> 8;
          uint16_t bits = order ^ (order & 0x8000 ? 0x8000 : 0xffff);
          float score = float(sycl::bit_cast<BF>(bits));
          if (j == 0) first = score;
          if (j == lane) {
            chosen = 255 - (best & 255);
            selected = score;
          }
        }
        float p = lane < 8 ? sycl::exp(selected - first) : 0.f;
        float total = sycl::reduce_over_group(sg, p, sycl::plus<float>());
        if (lane < 8) {
          ids[row * 8 + lane] = chosen;
          coeff[row * 8 + lane] = float(BF(p / total));
        }
      }});
}

// Fuse the FP32 MoE conversion, BF16 residual and next RMSNorm, including
// the model's final RMSNorm after block 48. Preserve both BF16 roundings.
void add_moe(sycl::queue &q, const BF *residual, const float *moe, const BF *w,
             BF *x, BF *z, int rows, float eps) {
  constexpr int threads = 256;
  q.parallel_for<AddMoE>(sycl::nd_range<1>(size_t(rows) * threads, threads),
      SmallGRF{[=](sycl::nd_item<1> item) {
        int lane = item.get_local_linear_id();
        int start = item.get_group_linear_id() * hidden + lane;
        float v[8], sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          int i = start + j * threads;
          BF a = BF(float(residual[i]) + float(BF(moe[i])));
          x[i] = a;
          v[j] = float(a);
          sum += v[j] * v[j];
        }
        sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
        float inv = sycl::rsqrt(sum * (1.f / hidden) + eps);
#pragma unroll
        for (int j = 0; j < 8; ++j)
          z[start + j * threads] = BF(float(BF(v[j] * inv)) * float(w[lane + j * threads]));
      }});
}

// Each stage carries the original vocabulary index. Match torch.argmax by
// selecting the lowest index among equal BF16 scores, including chunk ties.
template<bool Final>
void reduce_max(sycl::queue &q, const BF *logits, int *temp, int64_t *ids, int rows) {
  constexpr int threads = Final ? chunks : 256, groups = Final ? 1 : chunks;
  q.parallel_for<MaxReduce<Final>>(
      sycl::nd_range<1>(size_t(rows) * groups * threads, threads),
      SmallGRF{[=](sycl::nd_item<1> item) {
        int lane = item.get_local_linear_id();
        int group = item.get_group_linear_id();
        int row = group / groups;
        int first = Final ? temp[row * chunks + lane] : group % groups * threads + lane;
        int index = first;
        float best = float(logits[row * vocab + first]);
        if constexpr (!Final) {
          for (int j = first + threads * groups; j < vocab; j += threads * groups) {
            float candidate = float(logits[row * vocab + j]);
            if (candidate > best) {
              best = candidate;
              index = j;
            }
          }
        }
        auto wg = item.get_group();
        float top = sycl::reduce_over_group(wg, best, sycl::maximum<float>());
        int id = sycl::reduce_over_group(wg, best == top ? index : vocab, sycl::minimum<int>());
        if (!lane) {
          if constexpr (Final) ids[row] = id == vocab ? -1 : id;
          else temp[group] = id == vocab ? 0 : id;
        }
      }});
}

template<int N> using AddressList = std::array<uintptr_t, N>;
struct Plan {
  AddressList<5> model;
  std::vector<AddressList<15>> weights;
  AddressList<17> scratch;
  int batch, capacity;
  float eps;

  int step(uintptr_t queue, uintptr_t tokens, uintptr_t output, int seq,
            int pos, bool all, bool greedy) const {
    if (weights.size() != layers || batch < 1 || batch > 16 ||
        seq < 1 || seq > (batch == 1 ? 9 : 1) || pos < 0 || pos > capacity - seq)
      throw std::runtime_error("invalid Qwen3 decode geometry");
    auto &q = stream(queue);
    const auto &[table, head, final, cosine, sine] = model;
    const auto &[x, z, packed, queries, attn, partial, y, scores, routes, coeff,
                 meta, a, mid, down, mix, logits, maxima] = scratch;
    int rows = batch * seq;
    // Real top-eight routing gives far fewer live rows than the whole
    // batch. Cap the tile at eight and use the serial K partition for
    // both grouped verification and batched greedy decoding.
    int tile = rows == 1 ? 1 : 8;
    int cap = rows * 8;  // at most 128 assignments
    embed(q, ptr<int64_t>(tokens), ptr<BF>(table), ptr<BF>(x), rows);
    norm<false>(queue, x, weights[0][0], z, 0, rows, eps);
    for (int j = 0; j < layers; ++j) {
      const auto &[pre, post, qw, kw, router, qkv_w, qkv_s, o_w, o_s,
                   w1, s1, w2, s2, keys, values] = weights[j];
      mxfp8(q, ptr<uint16_t>(z), ptr<uint8_t>(qkv_w), ptr<uint8_t>(qkv_s),
            ptr<uint16_t>(packed), rows, 5120, hidden);
      qkv(queue, packed, qw, kw, cosine + pos * 256, sine + pos * 256, queries,
          keys, values, batch, seq, pos, capacity, eps);
      m5_gqa(queue, queries, keys, values, attn, partial, batch, seq, pos, capacity);
      mxfp8(q, ptr<uint16_t>(attn), ptr<uint8_t>(o_w), ptr<uint8_t>(o_s),
            ptr<uint16_t>(y), rows, hidden, 4096);
      norm<true>(queue, x, post, z, y, rows, eps);
      auto ids = ptr<int64_t>(routes) + j * cap;
      route(q, ptr<BF>(z), ptr<BF>(router), ptr<BF>(scores), ids, ptr<float>(coeff), rows, batch);
      dynamic_route(q, ptr<uint16_t>(z), ids, ptr<float>(coeff),
                    ptr<Words>(w1), ptr<uint8_t>(s1), ptr<Words>(w2), ptr<uint8_t>(s2),
                    ptr<int>(meta), ptr<uint16_t>(rows == 1 ? z : a), ptr<uint16_t>(mid),
                    ptr<float>(down), ptr<float>(mix), rows, experts, hidden, 768,
                    cap, tile, true, rows > 1);
      uintptr_t scale = j + 1 < layers ? weights[j+1][0] : final;
      add_moe(q, ptr<BF>(y), ptr<float>(mix), ptr<BF>(scale), ptr<BF>(x), ptr<BF>(z), rows, eps);
    }
    // Non-all output selects only the final row of a single-sequence chunk.
    int count = all || greedy ? rows : batch;
    native_head(q, z + (rows - count) * hidden * sizeof(BF), head, logits, count);
    if (greedy) {
      reduce_max<false>(q, ptr<BF>(logits), ptr<int>(maxima), ptr<int64_t>(output), rows);
      reduce_max<true>(q, ptr<BF>(logits), ptr<int>(maxima), ptr<int64_t>(output), rows);
    } else {
      auto src = ptr<BF>(logits);
      auto dst = ptr<float>(output);
      q.parallel_for<Convert>(sycl::nd_range<1>(size_t(count) * vocab, 128),
          SmallGRF{[=](sycl::nd_item<1> item) {
            int i = item.get_global_linear_id();
            dst[i] = float(src[i]);
          }});
    }
    return tile;
  }
};
}  // namespace

#ifndef __SYCL_DEVICE_ONLY__
PYBIND11_MODULE(_native, m) {
  namespace py = pybind11;
  py::class_<Plan>(m, "Plan")
    .def(py::init<AddressList<5>, std::vector<AddressList<15>>, AddressList<17>, int, int, float>())
    .def("step", &Plan::step);
  m.def("head", [](uintptr_t queue, uintptr_t x, uintptr_t w, uintptr_t out, int rows) {
    native_head(stream(queue), x, w, out, rows);
  });
  m.def("_gqa", &m5_gqa);
  m.def("_route", [](uintptr_t queue, uintptr_t x, uintptr_t w, uintptr_t scores,
                    uintptr_t ids, uintptr_t coeff, int rows) {
    route(stream(queue), ptr<BF>(x), ptr<BF>(w), ptr<BF>(scores), ptr<int64_t>(ids),
          ptr<float>(coeff), rows, rows);
  });
}
#endif
