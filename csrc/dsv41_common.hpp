#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>

namespace dsv {
struct Weight {
  const void *data = nullptr;
  const uint8_t *scale = nullptr;
  int n = 0, k = 0;
  uint16_t *scratch = nullptr; // transient quantized activations
};
// Input to an FP8 projection already rounded to block-scaled E4M3.
// Consecutive projections can consume the same activation.
void fp8_linear(sycl::queue &, const uint16_t *xq, const Weight &, uint16_t *out, int rows,
                int groups = 1);
void linear(sycl::queue &, const uint16_t *x, const Weight &w, uint16_t *out, int rows,
            int groups = 1);
void rms(sycl::queue &, const uint16_t *x, const uint16_t *w, uint16_t *out, int rows, int dim);
} // namespace dsv
