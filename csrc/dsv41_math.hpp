#pragma once
#include <sycl/sycl.hpp>

namespace dsv {
// Match the FP32 vector exponential used by the CPU softmax. Reduce
// x = n*ln(2) + r with a split constant to preserve low bits of r.
// The degree-seven approximation uses the SLEEF expf_u10 coefficients.
inline float exp32(float x) {
  float v = sycl::clamp(x, -104.f, 89.f);
  float n = sycl::rint(v * 0x1.715476p+0f);
  float r = sycl::fma(n, -0.693145751953125f, v);
  r = sycl::fma(n, -1.42860676533e-6f, r);
  float h = 0.00019852761761f;
  h = sycl::fma(r, h, 0.00139304355253f);
  h = sycl::fma(r, h, 0.0083333607763f);
  h = sycl::fma(r, h, 0.0416664853692f);
  h = sycl::fma(r, h, 0.166666671634f);
  h = sycl::fma(r, h, 0.5f);
  float p = 1.f + sycl::fma(r * r, h, r);
  int k = int(n);
  int upper = k >> 1;
  auto pow2 = [](int e) { return sycl::bit_cast<float>(unsigned(e + 127) << 23); };
  return (p * pow2(upper)) * pow2(k - upper);
}

// Match the vectorized CPU sqrt at the two nonlinearities that use
// it. RMS instead uses a separately rounded reciprocal square root.
inline float host_sqrt(float x, const uint8_t *adjust) {
  unsigned bits = sycl::bit_cast<unsigned>(x);
  unsigned index = (bits - (127u << 23)) & 0xffffff;
  unsigned pair = (adjust[index >> 2] >> (2 * (index & 3))) & 3;
  unsigned delta = (pair ^ 2u) - 2u;
  unsigned result = sycl::bit_cast<unsigned>(sycl::sqrt(x));
  return sycl::bit_cast<float>(result + (bits < (1u << 23) ? 0u : delta));
}

// log1p(t) for nonnegative t <= exp(20). Keep the low part of 1+t
// through range reduction, and sum 2*atanh((m-1)/(m+1)) on a short
// interval. Avoid a device-library table and its program-scope globals.
inline float log1p_pos(float t) {
  float u = 1.f + t;
  float err = t >= 1.f ? (1.f - (u - t)) : (t - (u - 1.f));
  // Change binade at 4/3 so 2/3 <= u*2^-k <= 4/3 and |z| <= 1/5.
  int k = int((sycl::bit_cast<unsigned>(u) + 0x00555555u) >> 23) - 127;
  float inv = sycl::bit_cast<float>(unsigned(127 - k) << 23);
  float a = u * inv - 1.f;
  float den = 2.f + a;
  float z = a / den;
  float corr = (sycl::fma(-z, den, a) - z * (a - (den - 2.f))) / den;
  float v = z * z;
  float h = 1.f / 13.f;
  h = sycl::fma(h, v, 1.f / 11.f);
  h = sycl::fma(h, v, 1.f / 9.f);
  h = sycl::fma(h, v, 1.f / 7.f);
  h = sycl::fma(h, v, 1.f / 5.f);
  h = sycl::fma(h, v, 1.f / 3.f);
  float high = float(k) * 0.693145751953125f;
  float low = float(k) * 1.42860676533e-6f + err / u;
  float s = high + 2.f * z;
  low += (high - s) + 2.f * z;
  return s + sycl::fma(2.f * z * v, h, low + 2.f * corr);
}
} // namespace dsv
