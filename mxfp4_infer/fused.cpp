#if !defined(__SYCL_DEVICE_ONLY__) && !defined(M5_EMBED_FUSED)
#include <pybind11/pybind11.h>
#endif
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <cstdint>

namespace {
using BF = sycl::ext::oneapi::bfloat16;
template<class F>
struct SmallGRF {
  F body;
  auto get(sycl::ext::oneapi::experimental::properties_tag) const {
    return sycl::ext::oneapi::experimental::properties{
        sycl::ext::intel::experimental::grf_size<128>,
        sycl::ext::oneapi::experimental::sub_group_size<16>};
  }
  void operator()(sycl::nd_item<1> item) const { body(item); }
};

sycl::queue &stream(uintptr_t ptr) {
  auto &q = *reinterpret_cast<sycl::queue *>(ptr);
  if (!q.is_in_order()) throw std::runtime_error("expected in-order XPU queue");
  return q;
}

template<bool Add> class Norm;

// Preserve both BF16 roundings, before normalization of the residual
// and before multiplying by the learned RMSNorm weight.
template<bool Add>
void norm(uintptr_t queue, uintptr_t input, uintptr_t scale, uintptr_t output,
          uintptr_t residual, size_t rows, float eps) {
  auto x = reinterpret_cast<const BF *>(input);
  auto w = reinterpret_cast<const BF *>(scale);
  auto y = reinterpret_cast<BF *>(output);
  auto r = reinterpret_cast<BF *>(residual);
  constexpr int threads = 256;
  stream(queue).parallel_for<Norm<Add>>(
      sycl::nd_range<1>(rows * threads, threads),
      SmallGRF{[=](sycl::nd_item<1> it) {
        int lane = it.get_local_linear_id();
        size_t start = it.get_group_linear_id() * 2048 + lane;
        float v[8], total = 0.f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          size_t i = start + j * threads;
          float a = float(x[i]);
          if constexpr (Add) {
            BF sum = BF(a + float(r[i]));
            r[i] = sum;
            a = float(sum);
          }
          v[j] = a;
          total += a * a;
        }
        total = sycl::reduce_over_group(it.get_group(), total, sycl::plus<float>());
        float inv = sycl::rsqrt(total * (1.f / 2048.f) + eps);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          float normalized = float(BF(v[j] * inv));
          y[start + j * threads] = BF(normalized * float(w[lane + j * threads]));
        }
      }});
}

// Instantiate both variants for device compilation as well as the host shim.
template void norm<false>(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, size_t, float);
template void norm<true>(uintptr_t, uintptr_t, uintptr_t, uintptr_t, uintptr_t, size_t, float);

class Qkv;

// Each workgroup rotates one head. The two halves of a RoPE pair are
// owned by one lane. K and V go straight into [B,4,capacity,128] storage.
void qkv(uintptr_t queue, uintptr_t packed, uintptr_t qw, uintptr_t kw,
         uintptr_t cosine, uintptr_t sine, uintptr_t queries, uintptr_t keys,
         uintptr_t values, size_t batch, size_t seq, size_t pos, size_t capacity,
         float eps) {
  auto x = reinterpret_cast<const BF *>(packed);
  auto wq = reinterpret_cast<const BF *>(qw);
  auto wk = reinterpret_cast<const BF *>(kw);
  auto cos = reinterpret_cast<const BF *>(cosine);
  auto sin = reinterpret_cast<const BF *>(sine);
  auto q = reinterpret_cast<BF *>(queries);
  auto k = reinterpret_cast<BF *>(keys);
  auto v = reinterpret_cast<BF *>(values);
  stream(queue).parallel_for<Qkv>(
      sycl::nd_range<1>(batch * seq * 36 * 64, 64),
      SmallGRF{[=](sycl::nd_item<1> it) {
        size_t job = it.get_group_linear_id(), token = job / 36;
        int head = job % 36, j = it.get_local_linear_id();
        size_t i = (token * 40 + head) * 128 + j;
        float a = float(x[i]), b = float(x[i + 64]);
        float sum = sycl::reduce_over_group(it.get_group(), a*a + b*b,
                                            sycl::plus<float>());
        float inv = sycl::rsqrt(sum * (1.f / 128.f) + eps);
        auto w = head < 32 ? wq : wk;
        float lo = float(BF(float(BF(a * inv)) * float(w[j])));
        float hi = float(BF(float(BF(b * inv)) * float(w[j + 64])));
        size_t t = token % seq, row = token / seq;
        size_t angle = t * 128 + j;
        BF left = BF(float(BF(lo * float(cos[angle]))) +
                     float(BF(-hi * float(sin[angle]))));
        BF right = BF(float(BF(hi * float(cos[angle + 64]))) +
                      float(BF(lo * float(sin[angle + 64]))));
        if (head < 32) {
          size_t dst = ((row * 32 + head) * seq + t) * 128 + j;
          q[dst] = left;
          q[dst + 64] = right;
        } else {
          size_t dst = ((row * 4 + head - 32) * capacity + pos + t) * 128 + j;
          k[dst] = left;
          k[dst + 64] = right;
          v[dst] = x[i + 512];
          v[dst + 64] = x[i + 512 + 64];
        }
      }});
}
} // namespace

#if !defined(__SYCL_DEVICE_ONLY__) && !defined(M5_EMBED_FUSED)
PYBIND11_MODULE(_fused, m) {
  m.def("norm", &norm<false>);
  m.def("add_norm", &norm<true>);
  m.def("qkv", &qkv);
}
#endif
