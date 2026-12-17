#pragma once
#include <cstdint>
#include <sycl/sycl.hpp>

// BF16 X[m,k] -> BF16 out[m,n]. Raw E4M3FN tiles [n/16,k/32,16,32]
// and E8M0 scales [n/16,k/32,16], validated by repack_mxfp8.
// X is aligned to 64 bytes. Weights are aligned to 32 bytes.
void mxfp8(sycl::queue &q, const uint16_t *x, const uint8_t *w,
           const uint8_t *scales, uint16_t *out, int m, int n, int k);
