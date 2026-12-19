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

// Positive log1p for router softplus. Use the same degree-seven atanh
// approximation as SLEEF 3.8 log1pf_u10, the FP32 vector function used
// by the reference. The input is bounded by exp(20).
inline float log1p_pos(float t) {
  // Reduce 1+t to [3/4, 3/2). Form the offset from one without losing
  // small t to the rounding of 1+t.
  const float scaled = (1.f + t) * (4.f / 3.f);
  const int k = int(sycl::bit_cast<unsigned>(scaled) >> 23) - 127;
  const float scale = sycl::bit_cast<float>(unsigned(127 - k) << 23);
  const float a = sycl::fma(t, scale, scale - 1.f);

  // Carry the low part of z = a/(2+a) through the linear term.
  const float den = 2.f + a;
  const float inv = 1.f / den;
  const float z = a * inv;
  const float res = sycl::fma(-inv, (2.f - den) + a, sycl::fma(-inv, den, 1.f));
  const float dz = sycl::fma(z, res, sycl::fma(a, inv, -z));
  const float zz = z * z;
  float h = sycl::fma(0x1.35feb8p-2f, zz, 0x1.993394p-2f);
  h = sycl::fma(h, zz, 0x1.5555b4p-1f);
  const float tail = (zz * z) * h;

  // Add k*ln(2), 2*z and the odd polynomial with compensated FP32 sums.
  const float high = float(k) * 0x1.62e43p-1f;
  const float low = sycl::fma(float(k), -0x1.05c61p-29f,
                              sycl::fma(float(k), 0x1.62e43p-1f, -high));
  const float linear = high + 2.f * z;
  const float result = linear + tail;
  const float error = ((high - linear) + 2.f * z) + low + 2.f * dz;
  return result + (error + ((linear - result) + tail));
}
} // namespace dsv
