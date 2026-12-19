#pragma once
#include <sycl/sycl.hpp>

namespace dsv {

// Single-rounded reciprocal root. Requires precise FP32 division and sqrt,
// contraction off except at the explicit FMAs (see scripts/build_m6.sh).
inline float inv_sqrt(float x) {
  const auto bits = sycl::bit_cast<unsigned>(x);
  if (!bits || bits >= 0x7f800000u)
    return 1.f / sycl::sqrt(x); // signed zeros, negatives, infinities and NaNs

  // Normalize subnormals by 2^126 without relying on gradual underflow.
  const bool tiny = bits < 0x00800000u;
  if (tiny)
    x = sycl::bit_cast<float>(bits | 0x3f800000u) - 1.f;

  const float y = 1.f / sycl::sqrt(x);
  const float p = x * y;
  const float e = sycl::fma(-x, y, p);
  // p - e = x*y exactly. Recover d = 1 - x*y*y without cancellation,
  // then include the quadratic term of (1-d)^(-1/2) before rounding.
  const float d = sycl::fma(e, y, sycl::fma(-p, y, 1.f));
  const float z = sycl::fma(0.5f * y, sycl::fma(0.75f * d, d, d), y);
  return tiny ? 0x1p63f * z : z;
}

// One SIMD16 subgroup per contiguous FP32 row. The reference CPU build
// accumulates four 8-wide vectors, cascading every 16 iterations. In the
// supported model widths (multiples of 32 up to 20480), two cascade
// boundaries suffice. The final additions are ordered, including the
// four partials per column and the horizontal sum of eight columns.
template <class At> inline float row_sum(sycl::sub_group sg, int n, At at) {
  const int lane = sg.get_local_linear_id();
  float total0 = 0.f, total1 = 0.f;
  for (int outer = 0; outer < n; outer += 8192) {
    const int end = sycl::min(outer + 8192, n);
    float mid0 = 0.f, mid1 = 0.f;
    for (int block = outer; block < end; block += 512) {
      const int stop = sycl::min(block + 512, end);
      float a = 0.f, b = 0.f;
      for (int i = block; i < stop; i += 32) {
        a += at(i + lane);
        b += at(i + lane + 16);
      }
      mid0 += a;
      mid1 += b;
    }
    total0 += mid0;
    total1 += mid1;
  }
  float part = total0 + sycl::permute_group_by_xor(sg, total0, 8);
  part += total1;
  part += sycl::permute_group_by_xor(sg, total1, 8);
  float sum = 0.f;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    sum += sycl::group_broadcast(sg, part, i);
  return sum;
}

template <class At> inline float row_inv_rms(sycl::sub_group sg, int n, At at) {
  const float sum = row_sum(sg, n, [=](int i) {
    const float x = at(i);
    return x * x;
  });
  return inv_sqrt(sum / float(n) + 1.e-20f);
}

} // namespace dsv
