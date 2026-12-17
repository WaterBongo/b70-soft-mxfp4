#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>

// N is the total output width before optional SwiGLU. X is expert-major.
// W, S use the M1 layout with the expert and N/16 dimensions flattened.
void grouped(sycl::queue &q, const uint16_t *x, const uint8_t *w, const uint8_t *s,
             void *y, int *meta, int *scratch, int m, int n, int k, int tiles,
             int mode, bool bf, bool fused);
